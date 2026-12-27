from __future__ import annotations

import json
import re
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import click
import pandas as pd
import pytest
from click.testing import CliRunner

from screener.backtester.models import BacktestConfig, BacktestResult, Trade
from screener.backtester.optimization.grid import GridSearchResult
from screener.backtester.optimization.monte_carlo import simulate_equity_monte_carlo
from screener.backtester.optimization.research_report import (
    EVIDENCE_INTEGRITY_NOTE,
    INSUFFICIENT_DATA_VERDICT,
    PASS_VERDICT,
    compute_parameter_stability,
    run_research_report,
)
from screener.backtester.optimization.walk_forward import (
    WalkForwardSummary,
    generate_walk_forward_windows,
    holding_period_fold_warnings,
    require_daily_walk_forward_scope,
    train_result_eligible,
    walk_forward_optimize,
)
from screener.cli import cli
from tests.conftest import StubPriceFetcher, make_bars

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def _plain(text: str) -> str:
    return _ANSI_RE.sub("", text)


def _trade(pnl: float, return_pct: float) -> Trade:
    return Trade(
        ticker="AAA",
        rank=1,
        signal_date=date(2024, 1, 1),
        entry_date=date(2024, 1, 2),
        entry_price=100.0,
        exit_date=date(2024, 1, 3),
        exit_price=100.0 * (1.0 + return_pct),
        exit_reason="time",
        shares=1.0,
        entry_cost=100.0,
        exit_value=100.0 + pnl,
        pnl=pnl,
        return_pct=return_pct,
    )


def _config(**overrides) -> BacktestConfig:
    values = {
        "market": "us",
        "as_of": date(2024, 6, 1),
        "hold": 5,
        "top": 1,
        "entry_expr": "close > sma(close, 3)",
        "exit_expr": None,
        "stop_loss": None,
        "take_profit": None,
        "trailing_stop": None,
        "slippage_bps": 0.0,
        "commission_bps": 0.0,
        "initial_capital": 100_000.0,
        "benchmark": "SPY",
        "tickers": ("AAA", "BBB"),
    }
    values.update(overrides)
    return BacktestConfig(**values)


def test_parameter_stability_plateau_vs_spike():
    results = [
        GridSearchResult(
            params={"hold": 5, "top": 1},
            score=2.0,
            metrics={"sharpe": 2.0},
            trade_count=10,
        ),
        GridSearchResult(
            params={"hold": 5, "top": 2},
            score=1.95,
            metrics={"sharpe": 1.95},
            trade_count=10,
        ),
        GridSearchResult(
            params={"hold": 20, "top": 1},
            score=0.4,
            metrics={"sharpe": 0.4},
            trade_count=10,
        ),
        GridSearchResult(
            params={"hold": 20, "top": 2},
            score=0.35,
            metrics={"sharpe": 0.35},
            trade_count=10,
        ),
    ]
    stability = compute_parameter_stability(
        results,
        {"hold": [5, 20], "top": [1, 2]},
        metric="sharpe",
    )
    by_name = {row["parameter"]: row for row in stability}
    assert by_name["hold"]["shape"] == "spike"
    assert by_name["hold"]["best_value"] == 5
    assert by_name["hold"]["score_range"] == pytest.approx(1.6, abs=0.05)
    assert by_name["top"]["shape"] == "plateau"
    assert by_name["top"]["values_evaluated"] == 2


def test_parameter_stability_empty_and_errors_ignored():
    results = [
        GridSearchResult(
            params={"hold": 5},
            score=float("-inf"),
            metrics={},
            trade_count=0,
            error="boom",
        )
    ]
    stability = compute_parameter_stability(results, {"hold": [5, 10]})
    assert len(stability) == 1
    assert stability[0]["shape"] == "empty"
    assert stability[0]["values_evaluated"] == 0


def test_run_research_report_end_to_end_stub(tmp_path, monkeypatch):
    bars_a = make_bars(n=120, seed=11, open_base=100.0, drift=0.05)
    bars_b = make_bars(n=120, seed=12, open_base=50.0, drift=0.03)
    spy = make_bars(n=120, seed=99, open_base=400.0, drift=0.02)
    fetcher = StubPriceFetcher({"AAA": bars_a, "BBB": bars_b, "SPY": spy})

    start = bars_a.index[10].date()
    end = bars_a.index[110].date()
    cfg = _config(as_of=end)
    out = tmp_path / "reports" / "rs_report"

    import screener.backtester.optimization.grid as grid_mod
    import screener.backtester.optimization.monte_carlo as mc_mod
    import screener.backtester.optimization.research_report as rr
    import screener.backtester.optimization.walk_forward as wf_mod

    calls = {"grid": 0, "wf": 0, "mc": 0}
    real_grid = grid_mod.grid_search
    real_wf = wf_mod.walk_forward_optimize
    real_mc = mc_mod.simulate_equity_monte_carlo

    def wrapped_grid(*args, **kwargs):
        calls["grid"] += 1
        return real_grid(*args, **kwargs)

    def wrapped_wf(*args, **kwargs):
        calls["wf"] += 1
        return real_wf(*args, **kwargs)

    def wrapped_mc(*args, **kwargs):
        calls["mc"] += 1
        return real_mc(*args, **kwargs)

    monkeypatch.setattr(rr, "grid_search", wrapped_grid)
    monkeypatch.setattr(rr, "walk_forward_optimize", wrapped_wf)
    monkeypatch.setattr(rr, "simulate_equity_monte_carlo", wrapped_mc)

    payload = run_research_report(
        cfg,
        fetcher,
        {"hold": [5, 10]},
        start_date=start,
        end_date=end,
        train_days=40,
        test_days=15,
        step_days=15,
        metric="total_return",
        min_trades=1,
        max_workers=1,
        mc_iterations=50,
        mc_seed=7,
        top_n=2,
        out_path=out,
    )

    assert calls["grid"] == 1
    assert calls["wf"] == 1
    assert calls["mc"] == 1

    json_path = Path(str(out) + ".json")
    html_path = Path(str(out) + ".html")
    assert json_path.exists()
    assert html_path.exists()

    loaded = json.loads(json_path.read_text())
    for key in ("config", "grid", "walk_forward", "monte_carlo", "summary", "timings"):
        assert key in loaded
        assert key in payload

    assert "stability" in loaded["grid"]
    assert "results" in loaded["grid"]
    assert "best_params" in loaded["grid"]
    assert "warning" in loaded["grid"]
    assert "verdict" in loaded["summary"]
    assert "best_params" in loaded["summary"]
    assert "degradation" in loaded["summary"]
    assert "mc_return_p05" in loaded["summary"]
    assert "return_p05" in loaded["monte_carlo"]
    assert loaded["monte_carlo"]["method"] == "equity_block_bootstrap"
    assert loaded["grid"]["role"] == "descriptive_full_period_only"
    assert "oos_trades" not in loaded["walk_forward"]
    assert "oos_equity" not in loaded["walk_forward"]

    html = html_path.read_text().lower()
    assert "research report" in html
    assert "parameter stability" in html
    assert "walk-forward" in html
    assert "monte carlo" in html
    assert "descriptive" in html


def test_cli_research_report_offline(tmp_path):
    bars_a = make_bars(n=100, seed=21, open_base=100.0, drift=0.04)
    bars_b = make_bars(n=100, seed=22, open_base=50.0, drift=0.02)
    spy = make_bars(n=100, seed=99, open_base=400.0)
    fetcher = StubPriceFetcher({"AAA": bars_a, "BBB": bars_b, "SPY": spy})
    out = tmp_path / "cli_report"
    res = CliRunner().invoke(
        cli,
        [
            "optimize",
            "research-report",
            "--tickers",
            "AAA,BBB",
            "--start",
            bars_a.index[8].date().isoformat(),
            "--end",
            bars_a.index[90].date().isoformat(),
            "--entry",
            "close > sma(close, 3)",
            "--param",
            "hold=5,10",
            "--train-days",
            "30",
            "--test-days",
            "12",
            "--step-days",
            "12",
            "--mc-iterations",
            "40",
            "--mc-method",
            "stationary",
            "--mc-sensitivity-blocks",
            "5,20,70",
            "--workers",
            "1",
            "--metric",
            "total_return",
            "--out",
            str(out),
            "--json",
            str(tmp_path / "other.json"),
            "--html",
            str(tmp_path / "other.html"),
        ],
        obj=fetcher,
    )
    assert res.exit_code == 0, res.output
    plain = _plain(res.output)
    assert "research-report ignores --json and --html" in plain
    assert not (tmp_path / "other.json").exists()
    assert not (tmp_path / "other.html").exists()
    assert "Stage 1/3" in plain
    assert "Stage 2/3" in plain
    assert "Stage 3/3" in plain
    assert "Research Report Summary" in plain
    assert Path(str(out) + ".json").exists()
    html = Path(str(out) + ".html").read_text()
    assert "Block sensitivity" in html
    data = json.loads(Path(str(out) + ".json").read_text())
    mc = data["monte_carlo"]
    assert mc["interval"] == "1d" and mc["bootstrap_method"] == "stationary"
    assert mc["method"] == "equity_stationary_bootstrap"
    assert [r["block"] for r in mc["sensitivity"]] == [5, 20, 70]
    assert mc["sensitivity"][-1]["reason"]
    assert (
        data["summary"]["mc_return_p05"]
        == mc["return_p05"]
        == mc["sensitivity"][1]["return_p05"]
    )


def test_cli_optimize_research_report_alias(tmp_path):
    bars_a = make_bars(n=80, seed=3, open_base=100.0)
    spy = make_bars(n=80, seed=9, open_base=400.0)
    fetcher = StubPriceFetcher({"AAA": bars_a, "SPY": spy})
    out = tmp_path / "alias_report"
    res = CliRunner().invoke(
        cli,
        [
            "optimize",
            "research-report",
            "--tickers",
            "AAA",
            "--start",
            bars_a.index[5].date().isoformat(),
            "--end",
            bars_a.index[70].date().isoformat(),
            "--entry",
            "close > sma(close, 3)",
            "--stop-loss",
            "none",
            "--take-profit",
            "none",
            "--trailing-stop",
            "none",
            "--hold",
            "5,8",
            "--train-days",
            "25",
            "--test-days",
            "10",
            "--step-days",
            "10",
            "--mc-iterations",
            "20",
            "--workers",
            "1",
            "--out",
            str(out),
        ],
        obj=fetcher,
    )
    assert res.exit_code == 0, res.output
    assert Path(str(out) + ".json").exists()


def test_cli_help_lists_research_report():
    res = CliRunner().invoke(cli, ["optimize", "--help"])
    assert res.exit_code == 0
    assert "research-report" in res.output


def test_research_report_helper_edge_cases():
    import screener.backtester.optimization.research_report as rr
    from screener.backtester.metrics import format_result_value

    assert not rr._param_equal(None, 1)
    assert not rr._param_equal("not-a-number", 1.0)
    assert rr._value_key(1.25) == "1.25"
    assert rr._parse_value_key("1.25") == 1.25
    assert rr._parse_value_key("2") == 2
    assert rr._parse_value_key("value") == "value"
    assert rr._degradation_ratio(0.0, 0.0) == 0.0
    assert rr._degradation_ratio(0.0, -1.0) == 1.0
    assert rr._degradation_ratio(float("-inf"), 0.0) == 1.0
    assert (
        rr._verdict(
            insufficient_data=True,
            overfit_flag=False,
            degradation=0.0,
            mc_return_p05=1.0,
            oos_metric=1.0,
        )
        == INSUFFICIENT_DATA_VERDICT
    )
    assert rr._verdict(
        insufficient_data=False,
        overfit_flag=True,
        degradation=0.0,
        mc_return_p05=1.0,
        oos_metric=1.0,
    ).startswith("FAIL: severe")
    assert rr._verdict(
        insufficient_data=False,
        overfit_flag=False,
        degradation=0.0,
        mc_return_p05=-1.0,
        oos_metric=0.0,
    ).startswith("FAIL: weak")
    assert rr._verdict(
        insufficient_data=False,
        overfit_flag=False,
        degradation=0.5,
        mc_return_p05=1.0,
        oos_metric=1.0,
    ).startswith("CAUTION")
    assert (
        rr._verdict(
            insufficient_data=False,
            overfit_flag=False,
            degradation=0.0,
            mc_return_p05=1.0,
            oos_metric=1.0,
        )
        == PASS_VERDICT
    )
    assert "descriptive checks passed" in PASS_VERDICT
    assert "not validated alpha" in PASS_VERDICT.lower()
    assert format_result_value(float("nan"), "ratio") == "-"
    assert "data-integrity" in EVIDENCE_INTEGRITY_NOTE


def test_run_research_report_empty_oos_is_insufficient_not_full_period(
    tmp_path, monkeypatch
):
    import screener.backtester.optimization.research_report as rr

    cfg = _config()
    best = GridSearchResult(
        params={"hold": 8},
        score=1.5,
        metrics={"sharpe": 1.5},
        trade_count=1,
    )
    empty_wf = WalkForwardSummary(
        windows=[],
        stability_score=1.0,
        aggregate_metrics={},
        overfit_flag=False,
        train_test_score_ratio=0.0,
        insufficient_data=True,
        evidence={"adequate": False, "generated_folds": 0},
    )
    wf_calls = []

    monkeypatch.setattr(rr, "grid_search", lambda *args, **kwargs: [best])

    def fake_wf(*args, **kwargs):
        wf_calls.append((args, kwargs))
        return empty_wf

    monkeypatch.setattr(rr, "walk_forward_optimize", fake_wf)
    monkeypatch.setattr(
        rr,
        "simulate_equity_monte_carlo",
        lambda *args, **kwargs: pytest.fail(
            "equity MC must not run without adequate OOS equity"
        ),
    )
    progress = []
    payload = run_research_report(
        cfg,
        StubPriceFetcher({}),
        {"hold": [5, 8]},
        start_date=date(2024, 1, 1),
        end_date=date(2024, 3, 1),
        cache_path=tmp_path / "grid.json",
        mc_iterations=2,
        out_path=tmp_path / "fallback.json",
        progress=progress.append,
    )

    assert progress == ["grid", "walk_forward", "monte_carlo"]
    assert wf_calls[0][1]["cache_path"].name == "grid_research_wf.json"
    assert wf_calls[0][0][2] == {"hold": [5, 8]}
    assert payload["summary"]["verdict"] == INSUFFICIENT_DATA_VERDICT
    assert payload["summary"]["insufficient_data"] is True
    assert payload["summary"]["is_metric"] is None
    assert payload["monte_carlo"]["source"] == "none"
    assert payload["monte_carlo"]["method"] == "equity_block_bootstrap"
    assert payload["monte_carlo"]["trade_source"] == "none"

    monkeypatch.setattr(rr, "grid_search", lambda *args, **kwargs: [])
    empty = run_research_report(
        cfg,
        StubPriceFetcher({}),
        {"hold": [8]},
        start_date=date(2024, 1, 1),
        end_date=date(2024, 3, 1),
        mc_iterations=2,
        out_path=tmp_path / "empty.html",
    )
    assert empty["grid"]["best_params"] == {}
    assert empty["summary"]["verdict"] == INSUFFICIENT_DATA_VERDICT
    assert empty["monte_carlo"]["source"] == "none"


def test_research_report_uses_oos_equity_block_bootstrap(tmp_path, monkeypatch):
    import screener.backtester.optimization.research_report as rr

    cfg = _config()
    best = GridSearchResult(
        params={"hold": 8},
        score=1.5,
        metrics={"sharpe": 1.5},
        trade_count=1,
    )
    oos_trade = _trade(10.0, 0.1)
    idx = pd.bdate_range("2024-02-01", periods=40)
    oos_equity = pd.Series(
        [100_000.0 * ((1.001) ** i) for i in range(len(idx))],
        index=idx,
        dtype=float,
    )
    walk_forward = WalkForwardSummary(
        windows=[
            {
                "window": {
                    "train_start": date(2024, 1, 1),
                    "train_end": date(2024, 1, 31),
                    "test_start": date(2024, 2, 1),
                    "test_end": date(2024, 2, 15),
                },
                "best_train": best,
                "test_metrics": {"sharpe": 0.5},
                "test_trade_count": 1,
            }
        ],
        stability_score=1.0,
        aggregate_metrics={"sharpe": 0.5},
        overfit_flag=False,
        train_test_score_ratio=3.0,
        oos_trades=(oos_trade,),
        oos_equity=oos_equity,
        insufficient_data=False,
        evidence={"adequate": True},
    )
    captured: dict[str, object] = {}

    monkeypatch.setattr(rr, "grid_search", lambda *args, **kwargs: [best])
    monkeypatch.setattr(
        rr, "walk_forward_optimize", lambda *args, **kwargs: walk_forward
    )

    def fake_equity_mc(equity, **kwargs):
        captured["equity"] = equity
        captured["kwargs"] = kwargs
        return simulate_equity_monte_carlo(equity, **kwargs)

    monkeypatch.setattr(rr, "simulate_equity_monte_carlo", fake_equity_mc)
    payload = run_research_report(
        cfg,
        StubPriceFetcher({}),
        {"hold": [8]},
        start_date=date(2024, 1, 1),
        end_date=date(2024, 3, 1),
        mc_iterations=2,
        mc_block=5,
        out_path=tmp_path / "reuse",
    )

    assert isinstance(captured["equity"], pd.Series)
    assert list(captured["equity"].values) == list(oos_equity.values)
    assert captured["kwargs"]["block"] == 5
    assert payload["monte_carlo"]["trade_count"] == 1
    assert payload["monte_carlo"]["completed_iterations"] == 2
    assert payload["monte_carlo"]["status"] == "completed"
    assert payload["monte_carlo"]["source"] == "walk_forward_oos_equity"
    assert payload["monte_carlo"]["method"] == "equity_block_bootstrap"
    assert "oos_trades" not in payload["walk_forward"]
    assert "oos_equity" not in payload["walk_forward"]
    assert payload["walk_forward"]["oos_equity_meta"]["bars"] == len(oos_equity)


def test_cli_zero_trade_research_report_is_insufficient(tmp_path):
    bars_a = make_bars(n=100, seed=21, open_base=100.0, drift=0.04)
    bars_b = make_bars(n=100, seed=22, open_base=50.0, drift=0.02)
    spy = make_bars(n=100, seed=99, open_base=400.0)
    fetcher = StubPriceFetcher({"AAA": bars_a, "BBB": bars_b, "SPY": spy})
    out = tmp_path / "zero_trade_report"
    res = CliRunner().invoke(
        cli,
        [
            "optimize",
            "research-report",
            "--tickers",
            "AAA,BBB",
            "--start",
            bars_a.index[8].date().isoformat(),
            "--end",
            bars_a.index[90].date().isoformat(),
            "--entry",
            "close < 0",
            "--param",
            "hold=5,10",
            "--train-days",
            "30",
            "--test-days",
            "12",
            "--step-days",
            "12",
            "--mc-iterations",
            "10",
            "--workers",
            "1",
            "--metric",
            "total_return",
            "--out",
            str(out),
        ],
        obj=fetcher,
    )
    assert res.exit_code == 0, res.output
    payload = json.loads(Path(str(out) + ".json").read_text())
    assert payload["summary"]["insufficient_data"] is True
    assert payload["summary"]["verdict"].startswith("INSUFFICIENT DATA")
    assert payload["monte_carlo"]["method"] == "equity_block_bootstrap"
    assert payload["monte_carlo"]["source"] == "none"
    assert payload["monte_carlo"]["sensitivity"] == []
    assert "Primary estimate skipped" in payload["monte_carlo"]["sensitivity_reason"]
    assert (
        payload["monte_carlo"]["return_count"]
        == payload["monte_carlo"]["oos_return_count"]
    )
    assert "PASS" not in payload["summary"]["verdict"]
    plain = _plain(res.output)
    assert "INSUFFICIENT DATA" in plain


def test_full_grid_reaches_each_train_fold(monkeypatch):
    import screener.backtester.optimization.walk_forward as wf_mod

    cfg = _config()
    seen_grids: list[dict[str, list[object]]] = []

    def fake_grid(cfg_arg, fetcher, parameter_grid, **kwargs):
        seen_grids.append(dict(parameter_grid))
        return [
            GridSearchResult(
                params={"hold": 5},
                score=1.0,
                metrics={"sharpe": 1.0},
                trade_count=3,
            )
        ]

    def fake_roll(cfg_arg, fetcher, *, start_date, end_date):
        idx = pd.bdate_range(start_date, end_date)
        if len(idx) < 3:
            idx = pd.bdate_range(start_date, periods=5)
        equity = pd.Series(
            [
                float(cfg_arg.initial_capital) * (1.0 + 0.001 * i)
                for i in range(len(idx))
            ],
            index=idx,
            dtype=float,
        )
        trade = _trade(1.0, 0.01)
        return BacktestResult(
            config=cfg_arg,
            trades=[trade],
            equity_curve=equity,
            benchmark_curve=equity,
            metrics={"sharpe": 1.0, "total_return": 0.01, "max_drawdown": -0.01},
        )

    monkeypatch.setattr(wf_mod, "grid_search", fake_grid)
    monkeypatch.setattr(wf_mod, "run_rolling_backtest", fake_roll)
    monkeypatch.setattr(
        wf_mod,
        "fetch_benchmark",
        lambda symbol, start, end, fetcher: pd.Series(
            400.0, index=pd.bdate_range(start, end), dtype=float
        ),
    )

    original_grid = {"hold": [5, 10, 20], "top": [1, 2]}
    summary = walk_forward_optimize(
        cfg,
        StubPriceFetcher({}),
        original_grid,
        start_date=date(2024, 1, 1),
        end_date=date(2024, 6, 30),
        train_days=40,
        test_days=20,
        step_days=20,
        metric="sharpe",
        min_trades=1,
    )
    assert len(seen_grids) == summary.evidence["generated_folds"]
    assert seen_grids
    assert all(g == original_grid for g in seen_grids)
    assert summary.insufficient_data is False
    assert summary.oos_equity is not None
    assert len(summary.oos_equity) >= 3


def test_walk_forward_forwards_trial_identity_to_grid_search(monkeypatch, tmp_path):
    import screener.backtester.optimization.walk_forward as wf_mod

    cfg = _config()
    captured: list[dict[str, object]] = []

    def fake_grid(cfg_arg, fetcher, parameter_grid, **kwargs):
        captured.append(kwargs)
        return []

    monkeypatch.setattr(wf_mod, "grid_search", fake_grid)
    monkeypatch.setattr(
        wf_mod,
        "fetch_benchmark",
        lambda symbol, start, end, fetcher: pd.Series(
            400.0, index=pd.bdate_range(start, end), dtype=float
        ),
    )
    db = tmp_path / "trials.db"
    walk_forward_optimize(
        cfg,
        StubPriceFetcher({}),
        {"hold": [5, 10]},
        start_date=date(2024, 1, 1),
        end_date=date(2024, 6, 30),
        train_days=40,
        test_days=20,
        step_days=20,
        metric="sharpe",
        min_trades=1,
        experiment_id="fam",
        trial_db_path=db,
        n_trials_effective=2,
    )
    assert captured
    for kwargs in captured:
        assert str(kwargs["experiment_id"]).startswith("fam::train:")
        assert kwargs["trial_db_path"] == db
        assert kwargs["n_trials_effective"] == 2


def test_holding_period_warning_converts_sessions_to_calendar_days():
    assert holding_period_fold_warnings({"hold": [10, 45]}, test_days=63)
    assert holding_period_fold_warnings({"hold": [10, 44]}, test_days=63) == []
    assert holding_period_fold_warnings({"hold": [10]}, test_days=63) == []


def test_n_trials_effective_above_grid_fails_before_any_run():
    fetcher = StubPriceFetcher({})
    res = CliRunner().invoke(
        cli,
        [
            "optimize",
            "grid",
            "--tickers",
            "AAA",
            "--entry",
            "close > sma(close, 3)",
            "--hold",
            "5",
            "--stop-loss",
            "none",
            "--take-profit",
            "none",
            "--trailing-stop",
            "none",
            "--n-trials-effective",
            "5",
        ],
        obj=fetcher,
    )
    assert res.exit_code == 2, res.output
    assert "--n-trials-effective" in res.output


def test_nan_inf_train_scores_rejected(monkeypatch):
    import screener.backtester.optimization.walk_forward as wf_mod

    cfg = _config()

    def fake_grid(*args, **kwargs):
        return [
            GridSearchResult(
                params={"hold": 5},
                score=float("-inf"),
                metrics={},
                trade_count=0,
            )
        ]

    monkeypatch.setattr(wf_mod, "grid_search", fake_grid)
    monkeypatch.setattr(
        wf_mod,
        "run_rolling_backtest",
        lambda *args, **kwargs: pytest.fail("ineligible train must not run OOS test"),
    )
    monkeypatch.setattr(
        wf_mod,
        "fetch_benchmark",
        lambda symbol, start, end, fetcher: pd.Series(
            400.0, index=pd.bdate_range(start, end), dtype=float
        ),
    )

    summary = walk_forward_optimize(
        cfg,
        StubPriceFetcher({}),
        {"hold": [5]},
        start_date=date(2024, 1, 1),
        end_date=date(2024, 4, 30),
        train_days=30,
        test_days=10,
        step_days=10,
        min_trades=1,
    )
    assert summary.windows == []
    assert summary.insufficient_data is True
    assert summary.evidence["missing_eligible_folds"] > 0
    assert summary.oos_trades == ()
    assert not train_result_eligible(
        GridSearchResult(
            params={"hold": 5},
            score=float("nan"),
            metrics={},
            trade_count=0,
        )
    )
    assert not train_result_eligible(
        GridSearchResult(
            params={"hold": 5},
            score=1.0,
            metrics={},
            trade_count=0,
            error="boom",
        )
    )
    assert not train_result_eligible(
        GridSearchResult(
            params={"hold": 5},
            score=1.5,
            metrics={"sharpe": 1.5},
            trade_count=0,
        )
    )
    assert not train_result_eligible(
        GridSearchResult(
            params={"hold": 5},
            score=1.5,
            metrics={"sharpe": 1.5},
            trade_count=0,
        ),
        min_trades=0,
    )
    assert train_result_eligible(
        GridSearchResult(
            params={"hold": 5},
            score=1.2,
            metrics={"sharpe": 1.2},
            trade_count=3,
        )
    )


def test_walk_forward_rejects_overlap_and_zero_step():
    with pytest.raises(ValueError, match="step_days must be positive"):
        generate_walk_forward_windows(
            date(2024, 1, 1),
            date(2024, 6, 1),
            train_days=30,
            test_days=20,
            step_days=0,
        )
    with pytest.raises(ValueError, match="overlapping walk-forward test windows"):
        generate_walk_forward_windows(
            date(2024, 1, 1),
            date(2024, 6, 1),
            train_days=30,
            test_days=60,
            step_days=30,
        )


def test_walk_forward_combined_compounding_and_exposure(monkeypatch):
    import screener.backtester.optimization.walk_forward as wf_mod

    cfg = _config(top=2, initial_capital=100_000.0)
    capitals_seen: list[float] = []

    def fake_grid(*args, **kwargs):
        return [
            GridSearchResult(
                params={"hold": 5},
                score=2.0,
                metrics={"sharpe": 2.0},
                trade_count=5,
            )
        ]

    def fake_roll(cfg_arg, fetcher, *, start_date, end_date):
        capitals_seen.append(float(cfg_arg.initial_capital))
        idx = pd.bdate_range(start_date, end_date)
        start_cap = float(cfg_arg.initial_capital)
        if len(capitals_seen) == 1:
            end_cap = start_cap * 1.10
        else:
            end_cap = start_cap * 0.95
        equity = pd.Series(
            [
                start_cap + (end_cap - start_cap) * i / max(len(idx) - 1, 1)
                for i in range(len(idx))
            ],
            index=idx,
            dtype=float,
        )
        trades = [
            Trade(
                ticker="AAA",
                rank=1,
                signal_date=start_date,
                entry_date=start_date,
                entry_price=100.0,
                exit_date=end_date,
                exit_price=110.0,
                exit_reason="time",
                shares=10.0,
                entry_cost=1000.0,
                exit_value=1100.0,
                pnl=100.0,
                return_pct=0.10,
            ),
            Trade(
                ticker="BBB",
                rank=2,
                signal_date=start_date,
                entry_date=start_date,
                entry_price=50.0,
                exit_date=end_date,
                exit_price=55.0,
                exit_reason="time",
                shares=10.0,
                entry_cost=500.0,
                exit_value=550.0,
                pnl=50.0,
                return_pct=0.10,
            ),
        ]
        return BacktestResult(
            config=cfg_arg,
            trades=trades,
            equity_curve=equity,
            benchmark_curve=equity,
            metrics={
                "sharpe": 1.0,
                "total_return": (end_cap / start_cap) - 1.0,
                "max_drawdown": min(0.0, (end_cap / start_cap) - 1.0),
            },
        )

    monkeypatch.setattr(wf_mod, "grid_search", fake_grid)
    monkeypatch.setattr(wf_mod, "run_rolling_backtest", fake_roll)
    monkeypatch.setattr(
        wf_mod,
        "fetch_benchmark",
        lambda symbol, start, end, fetcher: pd.Series(
            400.0, index=pd.bdate_range(start, end), dtype=float
        ),
    )

    summary = walk_forward_optimize(
        cfg,
        StubPriceFetcher({}),
        {"hold": [5]},
        start_date=date(2024, 1, 1),
        end_date=date(2024, 4, 15),
        train_days=20,
        test_days=15,
        step_days=15,
        metric="total_return",
        min_trades=1,
    )
    assert len(summary.windows) >= 2
    assert capitals_seen[0] == pytest.approx(100_000.0)
    assert capitals_seen[1] == pytest.approx(110_000.0)
    expected_end = 100_000.0
    for i, start_cap in enumerate(capitals_seen):
        assert start_cap == pytest.approx(expected_end)
        expected_end = start_cap * (1.10 if i == 0 else 0.95)
    assert summary.oos_equity is not None
    assert float(summary.oos_equity.iloc[0]) == pytest.approx(100_000.0)
    assert float(summary.oos_equity.iloc[-1]) == pytest.approx(expected_end, rel=1e-6)
    assert summary.aggregate_metrics["total_return"] == pytest.approx(
        expected_end / 100_000.0 - 1.0, abs=1e-6
    )
    assert "max_drawdown" in summary.aggregate_metrics
    assert "exposure" in summary.aggregate_metrics
    assert summary.aggregate_metrics["exposure"] > 0.0
    assert summary.fold_boundary_policy.startswith("close_flat")
    assert summary.capital_policy.startswith("carry_ending")


def test_resolve_universe_tickers_branches(monkeypatch):
    import screener.backtester.optimization.cli as optimization_cli
    from screener import universes

    assert optimization_cli._resolve_universe_tickers(
        market="us",
        tickers=None,
        universe_file=None,
        universe=None,
        end_date=date(2024, 1, 1),
        max_universe=0,
    ) == (None, None)

    monkeypatch.setattr(
        universes,
        "load_current_universe",
        lambda *args, **kwargs: SimpleNamespace(symbols=("AAA", "BBB")),
    )
    assert optimization_cli._resolve_universe_tickers(
        market="us",
        tickers=None,
        universe_file=None,
        universe="sp500",
        end_date=date(2024, 1, 1),
        max_universe=1,
    ) == ("AAA", None)

    monkeypatch.setattr(
        universes,
        "load_current_universe",
        lambda *args, **kwargs: SimpleNamespace(symbols=()),
    )
    with pytest.raises(click.UsageError, match="zero symbols"):
        optimization_cli._resolve_universe_tickers(
            market="us",
            tickers=None,
            universe_file=None,
            universe="sp500",
            end_date=date(2024, 1, 1),
            max_universe=0,
        )


def test_backtest_config_rejects_unknown_interval():
    with pytest.raises(ValueError, match="unsupported interval"):
        _config(interval="2h")


def test_oos_equity_excludes_training_period(monkeypatch):
    import screener.backtester.optimization.walk_forward as wf_mod

    cfg = _config(initial_capital=100_000.0)
    first_test_start = date(2024, 1, 21)

    def fake_grid(*args, **kwargs):
        return [
            GridSearchResult(
                params={"hold": 5},
                score=1.0,
                metrics={"sharpe": 1.0},
                trade_count=2,
            )
        ]

    def fake_roll(cfg_arg, fetcher, *, start_date, end_date):
        idx = pd.bdate_range(start_date, end_date)
        equity = pd.Series(
            [
                float(cfg_arg.initial_capital) * (1.0 + 0.001 * i)
                for i in range(len(idx))
            ],
            index=idx,
            dtype=float,
        )
        return BacktestResult(
            config=cfg_arg,
            trades=[_trade(1.0, 0.01)],
            equity_curve=equity,
            benchmark_curve=equity,
            metrics={"sharpe": 1.0, "total_return": 0.01},
        )

    monkeypatch.setattr(wf_mod, "grid_search", fake_grid)
    monkeypatch.setattr(wf_mod, "run_rolling_backtest", fake_roll)
    monkeypatch.setattr(
        wf_mod,
        "fetch_benchmark",
        lambda symbol, start, end, fetcher: pd.Series(
            400.0, index=pd.bdate_range(start, end), dtype=float
        ),
    )

    summary = walk_forward_optimize(
        cfg,
        StubPriceFetcher({}),
        {"hold": [5]},
        start_date=date(2024, 1, 1),
        end_date=date(2024, 3, 31),
        train_days=20,
        test_days=15,
        step_days=15,
        min_trades=1,
    )
    assert summary.oos_equity is not None
    assert summary.evidence["oos_anchor"] is not None
    assert pd.Timestamp(summary.oos_equity.index[0]).date() < first_test_start
    assert pd.Timestamp(summary.oos_equity.index[0]).date() >= date(2024, 1, 19)
    assert all(ts.date() >= date(2024, 1, 19) for ts in summary.oos_equity.index)
    assert all(ts.date() <= date(2024, 3, 31) for ts in summary.oos_equity.index)
    assert float(summary.oos_equity.iloc[0]) == pytest.approx(100_000.0)


def test_no_rescale_preserves_fee_drop_and_carries_terminal(monkeypatch):
    import screener.backtester.optimization.walk_forward as wf_mod

    cfg = _config(initial_capital=100_000.0)
    capitals_seen: list[float] = []

    def fake_grid(*args, **kwargs):
        return [
            GridSearchResult(
                params={"hold": 5},
                score=2.0,
                metrics={"sharpe": 2.0},
                trade_count=4,
            )
        ]

    def fake_roll(cfg_arg, fetcher, *, start_date, end_date):
        capitals_seen.append(float(cfg_arg.initial_capital))
        idx = pd.bdate_range(start_date, end_date)
        start_cap = float(cfg_arg.initial_capital)
        if len(capitals_seen) == 1:
            values = [start_cap - 100.0]
            for _ in range(1, len(idx)):
                values.append(values[-1] * 1.01)
            dividend = 25.0
            trades = [
                Trade(
                    ticker="AAA",
                    rank=1,
                    signal_date=start_date,
                    entry_date=start_date,
                    entry_price=100.0,
                    exit_date=end_date,
                    exit_price=110.0,
                    exit_reason="time",
                    shares=10.0,
                    entry_cost=1000.0,
                    exit_value=1100.0,
                    pnl=float(values[-1] - start_cap - dividend),
                    return_pct=0.05,
                    dividend_income=dividend,
                )
            ]
            metrics = {
                "sharpe": 1.0,
                "total_return": values[-1] / start_cap - 1.0,
                "total_fees": 100.0,
                "fee_brokerage": 100.0,
            }
        else:
            values = [
                start_cap + (start_cap * 0.02) * i / max(len(idx) - 1, 1)
                for i in range(len(idx))
            ]
            trades = [
                Trade(
                    ticker="AAA",
                    rank=1,
                    signal_date=start_date,
                    entry_date=start_date,
                    entry_price=100.0,
                    exit_date=end_date,
                    exit_price=102.0,
                    exit_reason="time",
                    shares=1.0,
                    entry_cost=100.0,
                    exit_value=102.0,
                    pnl=float(values[-1] - start_cap),
                    return_pct=0.02,
                    dividend_income=0.0,
                )
            ]
            metrics = {
                "sharpe": 0.8,
                "total_return": 0.02,
                "total_fees": 40.0,
                "fee_brokerage": 40.0,
            }
        equity = pd.Series(values, index=idx, dtype=float)
        return BacktestResult(
            config=cfg_arg,
            trades=trades,
            equity_curve=equity,
            benchmark_curve=equity,
            metrics=metrics,
        )

    monkeypatch.setattr(wf_mod, "grid_search", fake_grid)
    monkeypatch.setattr(wf_mod, "run_rolling_backtest", fake_roll)
    monkeypatch.setattr(
        wf_mod,
        "fetch_benchmark",
        lambda symbol, start, end, fetcher: pd.Series(
            400.0, index=pd.bdate_range(start, end), dtype=float
        ),
    )

    summary = walk_forward_optimize(
        cfg,
        StubPriceFetcher({}),
        {"hold": [5]},
        start_date=date(2024, 1, 1),
        end_date=date(2024, 4, 15),
        train_days=20,
        test_days=15,
        step_days=15,
        metric="total_return",
        min_trades=1,
    )
    assert len(capitals_seen) >= 2
    assert capitals_seen[0] == pytest.approx(100_000.0)
    assert summary.oos_equity is not None
    fee_opens = [
        float(v) for v in summary.oos_equity.values if abs(float(v) - 99_900.0) < 1e-6
    ]
    assert fee_opens, "fee-adjusted first bar must be preserved (no rescaling)"
    idx0 = pd.bdate_range(
        summary.windows[0].window.test_start, summary.windows[0].window.test_end
    )
    expected_fold1_terminal = 99_900.0
    for _ in range(1, len(idx0)):
        expected_fold1_terminal *= 1.01
    assert capitals_seen[1] == pytest.approx(expected_fold1_terminal)
    expected_fees = 100.0 + 40.0 * (len(summary.windows) - 1)
    assert summary.aggregate_metrics["total_fees"] == pytest.approx(expected_fees)
    assert summary.aggregate_metrics["fee_brokerage"] == pytest.approx(expected_fees)
    final_eq = float(summary.oos_equity.iloc[-1])
    ledger = (
        100_000.0
        + sum(float(t.pnl) for t in summary.oos_trades)
        + sum(float(t.dividend_income) for t in summary.oos_trades)
    )
    assert final_eq == pytest.approx(ledger, rel=1e-6)


def test_walk_forward_rejects_non_daily_interval():
    cfg = _config(interval="1h")
    with pytest.raises(ValueError, match="daily interval"):
        require_daily_walk_forward_scope(cfg, {"hold": [5]})
    with pytest.raises(ValueError, match="non-daily parameter_grid interval"):
        require_daily_walk_forward_scope(_config(), {"interval": ["1h", "1d"]})
    with pytest.raises(ValueError, match="daily interval"):
        walk_forward_optimize(
            cfg,
            StubPriceFetcher({}),
            {"hold": [5]},
            start_date=date(2024, 1, 1),
            end_date=date(2024, 6, 1),
            train_days=20,
            test_days=10,
            step_days=10,
        )


def test_min_trades_zero_never_passes_without_trades(monkeypatch):
    import screener.backtester.optimization.walk_forward as wf_mod

    cfg = _config()

    def fake_grid(*args, **kwargs):
        return [
            GridSearchResult(
                params={"hold": 5},
                score=1.25,
                metrics={"sharpe": 1.25},
                trade_count=0,
            )
        ]

    monkeypatch.setattr(wf_mod, "grid_search", fake_grid)
    monkeypatch.setattr(
        wf_mod,
        "run_rolling_backtest",
        lambda *args, **kwargs: pytest.fail("zero-trade train must not run OOS"),
    )
    monkeypatch.setattr(
        wf_mod,
        "fetch_benchmark",
        lambda symbol, start, end, fetcher: pd.Series(
            400.0, index=pd.bdate_range(start, end), dtype=float
        ),
    )
    summary = walk_forward_optimize(
        cfg,
        StubPriceFetcher({}),
        {"hold": [5]},
        start_date=date(2024, 1, 1),
        end_date=date(2024, 4, 30),
        train_days=30,
        test_days=10,
        step_days=10,
        min_trades=0,
    )
    assert summary.insufficient_data is True
    assert summary.windows == []
    assert summary.evidence["trade_floor"] == 1


def test_missing_oos_objective_is_insufficient(tmp_path, monkeypatch):
    import screener.backtester.optimization.research_report as rr

    cfg = _config()
    best = GridSearchResult(
        params={"hold": 8},
        score=1.5,
        metrics={"sharpe": 1.5},
        trade_count=2,
    )
    idx = pd.bdate_range("2024-02-01", periods=40)
    oos_equity = pd.Series(
        [100_000.0 * ((1.001) ** i) for i in range(len(idx))],
        index=idx,
        dtype=float,
    )
    walk_forward = WalkForwardSummary(
        windows=[
            {
                "window": {
                    "train_start": date(2024, 1, 1),
                    "train_end": date(2024, 1, 31),
                    "test_start": date(2024, 2, 1),
                    "test_end": date(2024, 2, 15),
                },
                "best_train": best,
                "test_metrics": {"sharpe": float("nan")},
                "test_trade_count": 2,
            }
        ],
        stability_score=1.0,
        aggregate_metrics={"sharpe": float("nan"), "dsr": float("nan")},
        overfit_flag=False,
        train_test_score_ratio=0.0,
        oos_trades=(_trade(10.0, 0.1), _trade(5.0, 0.05)),
        oos_equity=oos_equity,
        insufficient_data=False,
        evidence={"adequate": True},
    )
    monkeypatch.setattr(rr, "grid_search", lambda *args, **kwargs: [best])
    monkeypatch.setattr(
        rr, "walk_forward_optimize", lambda *args, **kwargs: walk_forward
    )
    monkeypatch.setattr(
        rr,
        "simulate_equity_monte_carlo",
        lambda *args, **kwargs: pytest.fail(
            "MC must not run without finite OOS objective"
        ),
    )
    payload = run_research_report(
        cfg,
        StubPriceFetcher({}),
        {"hold": [8]},
        start_date=date(2024, 1, 1),
        end_date=date(2024, 3, 1),
        mc_iterations=2,
        mc_block=5,
        out_path=tmp_path / "nan_obj",
    )
    assert payload["summary"]["insufficient_data"] is True
    assert payload["summary"]["oos_metric"] is None
    assert payload["summary"]["verdict"] == INSUFFICIENT_DATA_VERDICT
    assert payload["monte_carlo"]["source"] == "none"
    loaded = json.loads(Path(str(tmp_path / "nan_obj") + ".json").read_text())
    assert loaded["summary"]["oos_metric"] is None
    assert "data-integrity" in loaded["summary"]["evidence_integrity_note"]


def test_parameter_stability_filters_nan_and_inf():
    results = [
        GridSearchResult(
            params={"hold": 5},
            score=float("nan"),
            metrics={},
            trade_count=3,
        ),
        GridSearchResult(
            params={"hold": 5},
            score=float("inf"),
            metrics={},
            trade_count=3,
        ),
        GridSearchResult(
            params={"hold": 10},
            score=1.2,
            metrics={"sharpe": 1.2},
            trade_count=3,
        ),
    ]
    stability = compute_parameter_stability(results, {"hold": [5, 10]})
    by_name = {row["parameter"]: row for row in stability}
    assert by_name["hold"]["values_evaluated"] == 1
    assert by_name["hold"]["best_value"] == 10


@pytest.mark.parametrize(
    ("bar_count", "reason"),
    [(16, "mc_block"), (2, "two out-of-sample"), (0, "OOS equity unavailable")],
)
def test_mc_block_too_large_is_insufficient(
    tmp_path, monkeypatch, capsys, bar_count, reason
):
    import screener.backtester.optimization.research_report as rr

    cfg = _config()
    best = GridSearchResult(
        params={"hold": 8},
        score=1.5,
        metrics={"sharpe": 1.5},
        trade_count=2,
    )
    idx = pd.bdate_range("2024-02-01", periods=bar_count)
    oos_equity = pd.Series(
        [100_000.0 * ((1.001) ** i) for i in range(len(idx))],
        index=idx,
        dtype=float,
    )
    walk_forward = WalkForwardSummary(
        windows=[
            {
                "window": {
                    "train_start": date(2024, 1, 1),
                    "train_end": date(2024, 1, 31),
                    "test_start": date(2024, 2, 1),
                    "test_end": date(2024, 2, 15),
                },
                "best_train": best,
                "test_metrics": {"sharpe": 0.5},
                "test_trade_count": 2,
            }
        ],
        stability_score=1.0,
        aggregate_metrics={"sharpe": 0.5},
        overfit_flag=False,
        train_test_score_ratio=3.0,
        oos_trades=(_trade(10.0, 0.1), _trade(5.0, 0.05)),
        oos_equity=oos_equity,
        insufficient_data=False,
        evidence={"adequate": True},
    )
    monkeypatch.setattr(rr, "grid_search", lambda *args, **kwargs: [best])
    monkeypatch.setattr(
        rr, "walk_forward_optimize", lambda *args, **kwargs: walk_forward
    )
    monkeypatch.setattr(
        rr,
        "simulate_equity_monte_carlo",
        lambda *args, **kwargs: pytest.fail("must not bootstrap when block >= returns"),
    )
    payload = run_research_report(
        cfg,
        StubPriceFetcher({}),
        {"hold": [8]},
        start_date=date(2024, 1, 1),
        end_date=date(2024, 3, 1),
        metric="sharpe",
        mc_iterations=10,
        mc_block=20,
        out_path=tmp_path / "mc_block",
    )
    assert payload["summary"]["insufficient_data"] is True
    assert payload["monte_carlo"]["source"] == "none"
    assert reason in str(payload["monte_carlo"]["reason"])
    mc = json.loads((tmp_path / "mc_block.json").read_text())["monte_carlo"]
    assert mc["schema_version"] == 2 and mc["status"] == "skipped"
    assert mc["requested_iterations"] == 10 and mc["completed_iterations"] == 0
    assert mc["risk_of_ruin"] is None and mc["return_p05"] is None
    assert payload["summary"]["mc_probability_of_profit"] is None
    assert payload["summary"]["mc_return_p05"] is None
    html = (tmp_path / "mc_block.html").read_text()
    assert "Risk of ruin</td><td>N/A" in html
    assert reason in html
    console = _plain(capsys.readouterr().out)
    assert "Monte Carlo skipped" in console
    assert "risk_of_ruin: 0.00%" not in console
    assert payload["summary"]["verdict"].startswith("INSUFFICIENT DATA")


def test_varying_top_marks_exposure_unavailable(monkeypatch):
    import screener.backtester.optimization.walk_forward as wf_mod

    cfg = _config(top=2, initial_capital=100_000.0)
    calls = {"n": 0}

    def fake_grid(*args, **kwargs):
        calls["n"] += 1
        top = 1 if calls["n"] == 1 else 3
        return [
            GridSearchResult(
                params={"hold": 5, "top": top},
                score=1.0,
                metrics={"sharpe": 1.0},
                trade_count=2,
            )
        ]

    def fake_roll(cfg_arg, fetcher, *, start_date, end_date):
        idx = pd.bdate_range(start_date, end_date)
        equity = pd.Series(
            [
                float(cfg_arg.initial_capital) * (1.0 + 0.001 * i)
                for i in range(len(idx))
            ],
            index=idx,
            dtype=float,
        )
        return BacktestResult(
            config=cfg_arg,
            trades=[_trade(1.0, 0.01)],
            equity_curve=equity,
            benchmark_curve=equity,
            metrics={"sharpe": 1.0, "total_return": 0.01},
        )

    monkeypatch.setattr(wf_mod, "grid_search", fake_grid)
    monkeypatch.setattr(wf_mod, "run_rolling_backtest", fake_roll)
    monkeypatch.setattr(
        wf_mod,
        "fetch_benchmark",
        lambda symbol, start, end, fetcher: pd.Series(
            400.0, index=pd.bdate_range(start, end), dtype=float
        ),
    )
    summary = walk_forward_optimize(
        cfg,
        StubPriceFetcher({}),
        {"hold": [5], "top": [1, 3]},
        start_date=date(2024, 1, 1),
        end_date=date(2024, 4, 15),
        train_days=20,
        test_days=15,
        step_days=15,
        min_trades=1,
    )
    assert summary.evidence["exposure_unavailable_reason"]
    assert "top varies" in summary.evidence["exposure_unavailable_reason"]
    assert (
        summary.aggregate_metrics["exposure"] != summary.aggregate_metrics["exposure"]
    )


@pytest.mark.parametrize("growth", [0.10, -0.50])
def test_train_test_ratio_uses_aggregate_oos_metric(monkeypatch, growth):
    import screener.backtester.optimization.walk_forward as wf_mod

    cfg = _config(initial_capital=100_000.0)

    def fake_grid(*args, **kwargs):
        return [
            GridSearchResult(
                params={"hold": 5},
                score=2.0,
                metrics={"total_return": 2.0},
                trade_count=3,
            )
        ]

    def fake_roll(cfg_arg, fetcher, *, start_date, end_date):
        idx = pd.bdate_range(start_date, end_date)
        start_cap = float(cfg_arg.initial_capital)
        end_cap = start_cap * (1.0 + growth)
        equity = pd.Series(
            [
                start_cap + (end_cap - start_cap) * i / max(len(idx) - 1, 1)
                for i in range(len(idx))
            ],
            index=idx,
            dtype=float,
        )
        return BacktestResult(
            config=cfg_arg,
            trades=[_trade(1.0, 0.1)],
            equity_curve=equity,
            benchmark_curve=equity,
            metrics={"total_return": 0.10, "sharpe": 1.0},
        )

    monkeypatch.setattr(wf_mod, "grid_search", fake_grid)
    monkeypatch.setattr(wf_mod, "run_rolling_backtest", fake_roll)
    monkeypatch.setattr(
        wf_mod,
        "fetch_benchmark",
        lambda symbol, start, end, fetcher: pd.Series(
            400.0, index=pd.bdate_range(start, end), dtype=float
        ),
    )
    summary = walk_forward_optimize(
        cfg,
        StubPriceFetcher({}),
        {"hold": [5]},
        start_date=date(2024, 1, 1),
        end_date=date(2024, 4, 15),
        train_days=20,
        test_days=15,
        step_days=15,
        metric="total_return",
        min_trades=1,
    )
    train_cmp, oos_cmp = wf_mod.matched_horizon_scores(
        summary.windows,
        summary.aggregate_metrics,
        metric="total_return",
        oos_equity=summary.oos_equity,
    )
    assert oos_cmp is not None
    assert summary.train_test_score_ratio == pytest.approx(train_cmp / oos_cmp)
    assert summary.overfit_flag is True


def test_cli_rejects_bad_step_before_grid(tmp_path):
    bars_a = make_bars(n=80, seed=3, open_base=100.0)
    spy = make_bars(n=80, seed=9, open_base=400.0)
    fetcher = StubPriceFetcher({"AAA": bars_a, "SPY": spy})
    out = tmp_path / "bad_step"
    res = CliRunner().invoke(
        cli,
        [
            "optimize",
            "research-report",
            "--tickers",
            "AAA",
            "--start",
            bars_a.index[5].date().isoformat(),
            "--end",
            bars_a.index[70].date().isoformat(),
            "--entry",
            "close > sma(close, 3)",
            "--param",
            "hold=5,8",
            "--train-days",
            "25",
            "--test-days",
            "20",
            "--step-days",
            "0",
            "--mc-iterations",
            "10",
            "--workers",
            "1",
            "--out",
            str(out),
        ],
        obj=fetcher,
    )
    assert res.exit_code != 0
    assert "step_days" in res.output


def test_cli_help_lists_mc_block():
    res = CliRunner().invoke(cli, ["optimize", "research-report", "--help"])
    assert res.exit_code == 0
    assert "--mc-block" in res.output


def test_reject_duplicated_fold_equity(monkeypatch):
    import screener.backtester.optimization.walk_forward as wf_mod

    cfg = _config()

    def fake_grid(*args, **kwargs):
        return [
            GridSearchResult(
                params={"hold": 5},
                score=1.0,
                metrics={"sharpe": 1.0},
                trade_count=2,
            )
        ]

    def fake_roll(cfg_arg, fetcher, *, start_date, end_date):
        idx = pd.DatetimeIndex([pd.Timestamp(start_date), pd.Timestamp(start_date)])
        equity = pd.Series([100_000.0, 100_100.0], index=idx, dtype=float)
        return BacktestResult(
            config=cfg_arg,
            trades=[_trade(1.0, 0.01)],
            equity_curve=equity,
            benchmark_curve=equity,
            metrics={"sharpe": 1.0},
        )

    monkeypatch.setattr(wf_mod, "grid_search", fake_grid)
    monkeypatch.setattr(wf_mod, "run_rolling_backtest", fake_roll)
    monkeypatch.setattr(
        wf_mod,
        "fetch_benchmark",
        lambda symbol, start, end, fetcher: pd.Series(
            400.0, index=pd.bdate_range(start, end), dtype=float
        ),
    )
    with pytest.raises(ValueError, match="duplicated timestamps"):
        walk_forward_optimize(
            cfg,
            StubPriceFetcher({}),
            {"hold": [5]},
            start_date=date(2024, 1, 1),
            end_date=date(2024, 3, 31),
            train_days=20,
            test_days=15,
            step_days=15,
            min_trades=1,
        )


def test_walk_forward_selects_finite_runner_up(tmp_path, monkeypatch):
    monkeypatch.setenv("SCREENER_OPTIMIZER_TRIALS_DB", str(tmp_path / "trials.db"))
    bars = make_bars(n=60, seed=2, drift=0.1)
    summary = walk_forward_optimize(
        _config(tickers=("AAA",), min_price=None, min_avg_dollar_volume=None),
        StubPriceFetcher({"AAA": bars, "SPY": bars}),
        {"hold": [2, 5, 10, 15]},
        metric="profit_factor",
        start_date=date(2024, 1, 1),
        end_date=date(2024, 2, 19),
        train_days=30,
        test_days=20,
        max_workers=1,
    )
    assert summary.evidence["missing_eligible_folds"] == 0
    assert len(summary.windows) == 1
    assert summary.windows[0].best_train.params == {"hold": 2}
    assert summary.windows[0].best_train.score == pytest.approx(5.614561837546524)
    assert summary.windows[0].test_trade_count > 0


def test_research_report_records_calendar_windows_and_hold_warnings(
    tmp_path, monkeypatch
):
    import screener.backtester.optimization.research_report as rr

    cfg = _config()
    best = GridSearchResult(
        params={"hold": 126},
        score=1.2,
        metrics={"sharpe": 1.2},
        trade_count=5,
    )

    def fake_grid(*args, **kwargs):
        assert "experiment_id" in kwargs
        return [best]

    walk_forward = WalkForwardSummary(
        windows=[],
        stability_score=1.0,
        aggregate_metrics={},
        overfit_flag=False,
        train_test_score_ratio=0.0,
        insufficient_data=True,
        evidence={
            "adequate": False,
            "holding_period_warnings": [
                "holding period may not fit test fold: max hold=126 sessions "
                "vs test_days=63 calendar days"
            ],
            "window_length_unit": "calendar_days",
            "fold_boundary_policy": "close_flat_at_fold_boundary_with_configured_costs",
            "trial_register_scope": "train_folds_only",
        },
        fold_boundary_policy="close_flat_at_fold_boundary_with_configured_costs",
        capital_policy="carry_ending_capital_restart_flat",
    )

    seen: dict[str, object] = {}

    def capture_wf(*args, **kwargs):
        seen.update(kwargs)
        return walk_forward

    monkeypatch.setattr(rr, "grid_search", fake_grid)
    monkeypatch.setattr(rr, "walk_forward_optimize", capture_wf)

    out = tmp_path / "hold_warn"
    payload = run_research_report(
        cfg,
        object(),
        {"hold": [21, 126]},
        start_date=date(2024, 1, 1),
        end_date=date(2024, 12, 31),
        train_days=252,
        test_days=63,
        step_days=63,
        mc_iterations=10,
        mc_block=2,
        out_path=out,
        experiment_id="family-a",
        trial_db_path=tmp_path / "trials.db",
        n_trials_effective=1,
    )
    assert payload["config"]["window_length_unit"] == "calendar_days"
    assert "close_flat" in payload["config"]["fold_boundary_policy"]
    assert payload["config"]["experiment_id"] == "family-a"
    assert any("126" in w for w in payload["config"]["holding_period_warnings"])
    assert "not validated alpha" in payload["summary"]["verdict"].lower() or (
        "INSUFFICIENT" in payload["summary"]["verdict"]
    )
    assert seen.get("experiment_id") == "family-a"
    assert seen.get("n_trials_effective") is None

    html = (tmp_path / "hold_warn.html").read_text()
    assert "calendar days" in html.lower()
    assert "not validated alpha" in html.lower() or "minimum data check" in html.lower()


def test_research_html_report_formats_monte_carlo_metrics_as_percentages(tmp_path):
    from screener.backtester.optimization.reporting import write_research_html_report

    out = tmp_path / "mc_pct.html"
    write_research_html_report(
        {
            "config": {"metric": "sharpe"},
            "grid": {},
            "walk_forward": {},
            "monte_carlo": {
                "iterations": 500,
                "source": "walk_forward_oos_equity",
                "method": "equity_block_bootstrap",
                "equity_bars": 60,
                "block": 10,
                "trade_count": 12,
                "median_return": 0.25,
                "return_p05": -0.10,
                "return_p95": 0.55,
                "median_drawdown": -0.12,
                "drawdown_p05": -0.25,
                "worst_drawdown": -0.35,
                "probability_of_profit": 0.80,
                "risk_of_ruin": 0.05,
            },
            "summary": {
                "mc_return_p05": -0.10,
                "verdict": PASS_VERDICT,
            },
        },
        out,
    )
    html = out.read_text()
    for label, expected in (
        ("Median return", "+25.00%"),
        ("Return p05", "-10.00%"),
        ("Return p95", "+55.00%"),
        ("Median drawdown", "-12.00%"),
        ("Drawdown p05", "-25.00%"),
        ("Worst drawdown", "-35.00%"),
        ("P(profit)", "80.00%"),
        ("Risk of ruin", "5.00%"),
        ("MC 5th-pct return", "-10.00%"),
    ):
        assert f"<td>{label}</td><td>{expected}</td>" in html


def test_research_report_console_formats_mc_percentages_consistently():
    from rich.console import Console

    from screener.backtester.optimization.reporting import format_unsigned_pct
    from screener.backtester.optimization.research_report import _print_final_summary

    assert format_unsigned_pct(0.8) == "80.00%"
    assert format_unsigned_pct(0.0) == "0.00%"
    assert format_unsigned_pct(None) == "-"
    assert format_unsigned_pct(float("nan")) == "-"
    assert format_unsigned_pct(float("inf")) == "-"

    console = Console(record=True, width=120)
    _print_final_summary(
        console,
        {
            "best_params": {"hold": 10},
            "is_metric": 1.25,
            "oos_metric": 1.0,
            "degradation": 0.2,
            "mc_return_p05": -0.10,
            "mc_source": "walk_forward_oos_equity",
            "mc_method": "equity_block_bootstrap",
            "insufficient_data": False,
            "verdict": PASS_VERDICT,
        },
        metric="sharpe",
    )
    rendered = console.export_text()
    assert "-10.00%" in rendered
