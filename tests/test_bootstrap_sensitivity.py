"""Use synchronized synthetic paths to check block sensitivity and stationary draws."""

import json

import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner

from screener.backtester import bootstrap
from screener.backtester.optimization import monte_carlo as mc
from screener.cli import cli
from tests.test_monte_carlo_backtest import _equity, _stub_fetcher


def _path(returns):
    return pd.Series(100 * np.cumprod(1 + np.r_[0.0, returns]))


def test_alternating_returns_keep_the_primary_estimate_fixed():
    equity = _path(np.tile([0.01, -0.0105], 100))
    kwargs = dict(iterations=5000, seed=42, block=20)
    primary = mc.simulate_equity_monte_carlo(equity, **kwargs)
    result = mc.simulate_equity_monte_carlo(
        equity, **kwargs, sensitivity_blocks=(1, 5, 20, 40, 200)
    )
    assert result.model_dump(
        exclude={"sensitivity", "requested_sensitivity_blocks"}
    ) == primary.model_dump(exclude={"sensitivity", "requested_sensitivity_blocks"})
    assert result.bootstrap_method == "circular" and result.bars == 200
    assert primary.return_p05 == pytest.approx(primary.return_p95, abs=1e-12)
    rows = result.sensitivity
    assert [row.probability_of_profit for row in rows[:4]] == [0.3662, 0.212, 0.0, 0.0]
    assert rows[2].return_p05 == result.return_p05
    oversized = result.report_payload()["sensitivity"][-1]
    assert oversized["status"] == "skipped" and oversized["completed_iterations"] == 0
    assert oversized["risk_of_ruin"] is None and "200 returns" in oversized["reason"]
    stationary = mc.simulate_equity_monte_carlo(equity, **kwargs, method="stationary")
    assert (
        stationary.return_p95 > stationary.return_p05
        and stationary.probability_of_profit > 0
    )


@pytest.mark.parametrize("method", ["circular", "stationary"])
def test_chunking_retention_and_summary_match_for_independent_returns(
    monkeypatch, method
):
    eq = _equity(n=83)
    kwargs = dict(
        block=7,
        seed=13,
        iterations=113,
        method=method,
        sensitivity_blocks=(5, 7, 20, 60),
    )
    result, paths = mc.simulate_equity_monte_carlo_paths(eq, **kwargs, keep_paths=19)
    monkeypatch.setattr(mc, "_CHUNK_CELLS", 3)
    summary = mc.simulate_equity_monte_carlo(eq, **kwargs)
    again, second = mc.simulate_equity_monte_carlo_paths(eq, **kwargs, keep_paths=0)
    assert result == again == summary
    assert np.array_equal(paths.terminal_returns, second.terminal_returns)
    assert np.array_equal(paths.drawdowns, second.drawdowns)
    assert np.array_equal(paths.bands, second.bands)
    assert all(r.completed_iterations == 113 for r in summary.sensitivity)


def test_stationary_indices_match_scalar_geometric_restart_reference():
    block, n, rows = 5, 17, 7
    seed = 31
    expected = []
    rng = np.random.default_rng(seed)
    for _ in range(rows):
        trajectory = []
        for i in range(n):
            restart, start = rng.random(2)
            if i == 0 or restart < 1 / block:
                trajectory.append(int(start * n))
            else:
                trajectory.append((trajectory[-1] + 1) % n)
        expected.append(trajectory)
    indices = bootstrap.sample_return_indices(
        np.random.default_rng(seed), n=n, rows=rows, block=block, method="stationary"
    )
    assert np.array_equal(indices, expected)


@pytest.mark.parametrize("method", ["circular", "stationary"])
def test_clustered_losses_show_more_tail_risk_than_independent_draws(method):
    series = _path(np.tile(np.r_[np.full(12, -0.02), np.full(36, 0.008)], 4))
    runs = mc.simulate_equity_monte_carlo(
        series, iterations=1000, block=8, method=method, sensitivity_blocks=(1, 8)
    )
    iid, blocked = runs.sensitivity
    assert blocked.drawdown_p05 < iid.drawdown_p05
    assert blocked.return_p05 < iid.return_p05
    assert blocked.risk_of_ruin >= iid.risk_of_ruin


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"method": "ema"}, "method"),
        ({"sensitivity_blocks": (3, 3)}, "unique"),
        ({"sensitivity_blocks": (1, -5)}, "positive"),
        ({"sensitivity_blocks": (1, True)}, "positive"),
        ({"method": "stationary", "block": 24}, "mean block"),
    ],
)
def test_invalid_method_and_lengths_are_rejected(kwargs, match):
    with pytest.raises(ValueError, match=match):
        mc.simulate_equity_monte_carlo(_equity(25), iterations=10, **kwargs)


def test_ineligible_primary_cannot_be_replaced_by_shorter_comparisons():
    r = mc.simulate_equity_monte_carlo(
        _equity(2), iterations=4, method="stationary", sensitivity_blocks=(1, 2)
    )
    assert r.skip_reason and not r.sensitivity and r.bootstrap_method == "stationary"
    assert r.skip_reason in r.report_payload()["sensitivity_reason"]


def test_cli_writes_method_context_and_skipped_length(tmp_path):
    args = [
        "backtest-monte-carlo",
        "-m",
        "us",
        "--tickers",
        "AAA,BBB",
        "--entry",
        "close > 0",
        "--hold",
        "5",
        "--start",
        "2024-01-02",
        "--end",
        "2024-03-01",
        "--iterations",
        "80",
        "--block",
        "5",
        "--bootstrap-method",
        "stationary",
        "--sensitivity-blocks",
        "1,5,60",
        "--json",
        str(tmp_path / "risk.json"),
        "--report",
        str(tmp_path / "risk.html"),
    ]
    output = CliRunner().invoke(cli, args, obj=_stub_fetcher())
    assert output.exit_code == 0, output.output
    assert "Block sensitivity" in output.output and "Skipped block 60" in output.output
    data = json.loads((tmp_path / "risk.json").read_text())
    assert data["source"] == "rolling_equity" and data["interval"] == "1d"
    assert data["bootstrap_method"] == "stationary" and data["block"] == 5
    assert data["return_count"] == data["bars"]
    assert data["sensitivity"][1]["return_p05"] == data["return_p05"]
    assert data["sensitivity"][2]["status"] == "skipped"
    html = (tmp_path / "risk.html").read_text()
    assert "stationary block-bootstrap" in html and "Block sensitivity" in html
    assert "Block 60" in html and "Skipped." in html


@pytest.mark.parametrize("arg", ["0", "abc", "2,2", "2,,3", "-5,7"])
def test_cli_invalid_lengths_rejected_before_fetch(arg):
    output = CliRunner().invoke(
        cli, ["backtest-monte-carlo", "--sensitivity-blocks", arg]
    )
    assert output.exit_code == 2 and "--sensitivity-blocks" in output.output


def test_circular_primary_matches_pre_sensitivity_revision_af195a0():
    # Captured directly from af195a0 with the same fixed input and RNG seed.
    primary = mc.simulate_equity_monte_carlo(
        _equity(88, drift=0.0007, seed=11),
        iterations=347,
        block=7,
        seed=17,
        ruin_threshold=0.93,
    )
    assert primary.return_p05 == pytest.approx(-0.08263667002252516, abs=1e-14)
    assert primary.drawdown_p05 == pytest.approx(-0.14700065424704564, abs=1e-14)
    assert primary.probability_of_profit == pytest.approx(0.729106628242075, abs=1e-14)
    assert primary.risk_of_ruin == pytest.approx(0.2334293948126801, abs=1e-14)


@pytest.mark.parametrize("block", [5, 20])
def test_stationary_runs_have_the_requested_mean_and_uniform_starts(block):
    n, rows = 250, 4000
    indices = bootstrap.sample_return_indices(
        np.random.default_rng(207), n=n, rows=rows, block=block, method="stationary"
    )
    breaks = np.count_nonzero(np.diff(indices, axis=1) % n != 1)
    # Boundary truncation slightly reduces the average length of complete and final runs.
    assert indices.size / (rows + breaks) == pytest.approx(block, rel=0.1)
    bins = np.bincount(indices[:, 0] // 25, minlength=10)
    assert np.all(np.abs(bins - rows / 10) < rows / 10 * 0.2)


def test_disable_comparisons_skips_extra_rows_and_tables(tmp_path):
    report = tmp_path / "no-comparison.html"
    payload = tmp_path / "no-comparison.json"
    output = CliRunner().invoke(
        cli,
        [
            "backtest-monte-carlo",
            "--tickers",
            "AAA,BBB",
            "--entry",
            "close > 0",
            "--start",
            "2024-01-02",
            "--end",
            "2024-03-01",
            "--iterations",
            "11",
            "--sensitivity-blocks",
            "none",
            "--json",
            str(payload),
            "--report",
            str(report),
        ],
        obj=_stub_fetcher(),
    )
    assert output.exit_code == 0, output.output
    data = json.loads(payload.read_text())
    assert data["sensitivity"] == data["requested_sensitivity_blocks"] == []
    assert data["sensitivity_reason"] is None
    assert "Block sensitivity" not in output.output + report.read_text()


@pytest.mark.parametrize(
    "flag,invalid", [("--mc-method", "gaussian"), ("--mc-sensitivity-blocks", "5,5")]
)
def test_research_rejects_invalid_options_before_fetch(flag, invalid, tmp_path):
    run = CliRunner().invoke(
        cli,
        [
            "optimize",
            "research-report",
            flag,
            invalid,
            "--out",
            str(tmp_path / "invalid"),
        ],
    )
    assert run.exit_code == 2 and flag in run.output
