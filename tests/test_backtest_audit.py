"""Daily audit and synchronized market-path fixtures. All providers are offline."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner

from screener.backtester import audit, run_rolling_backtest
from screener.backtester.audit import (
    AuditSettings,
    ledger_difference,
    run_backtest_audit,
)
from screener.backtester.audit_report import write_audit_html
from screener.backtester.market_replay import (
    FrozenPrices,
    MarketTape,
    freeze_daily_prices,
)
from screener.cli import cli
from tests.conftest import StubPriceFetcher, make_bars
from tests.correctness.test_equity_execution_sizing_pr2 import _bars, _cfg
from tests.correctness.test_execution_evidence import _evidence

START = date(2024, 1, 9)
END = date(2024, 4, 3)


class SingleFetch(StubPriceFetcher):
    calls = 0

    def fetch(self, tickers, start, end):
        self.calls += 1
        assert self.calls == 1
        # Deliberately over-return. The snapshot must enforce both date boundaries.
        return self._data


def _frames():
    return {
        symbol: make_bars(n=90, seed=i + 1, drift=0.01)
        for i, symbol in enumerate(("AAA", "BBB", "SPY"))
    }


def _config(**overrides):
    defaults = dict(
        tickers=("AAA", "BBB"),
        entry_expr="close > sma(close, 5)",
        hold=3,
        commission_bps=5,
        slippage_bps=2,
    )
    return _cfg(**(defaults | overrides))


def _settings(**overrides):
    return AuditSettings(
        **(
            dict(paths=5, block=5, train_days=35, test_days=14, embargo_days=1)
            | overrides
        )
    )


def _audit(frames=None, *, cfg=None, settings=None, end=END, **kwargs):
    return run_backtest_audit(
        cfg or _config(),
        SingleFetch(_frames() if frames is None else frames),
        start_date=START,
        end_date=end,
        settings=settings or _settings(),
        **kwargs,
    )


def _replay(tape, cfg, idx):
    return run_rolling_backtest(cfg, tape.draw(idx), start_date=START, end_date=END)


def test_identity_replay_rebuilds_prices_signals_orders_fees_and_ledger():
    frames = _frames()
    for bars in frames.values():
        bars["raw_close"] = bars.close * 1.01
        bars["dollar_volume"] = bars.raw_close * bars.volume
        bars["dividend"] = 0.0
        bars.loc[bars.index[15], "dividend"] = 0.05
    cfg, snapshot = freeze_daily_prices(_config(), SingleFetch(frames), START, END, [])
    original = run_rolling_backtest(cfg, snapshot, start_date=START, end_date=END)
    tape = MarketTape(snapshot, original.equity_curve.index)
    idx = np.arange(len(tape.dates) - 1)
    replay = _replay(tape, cfg, idx)
    assert replay.trades == original.trades and replay.trades
    assert replay.metrics["total_fees"] == original.metrics["total_fees"] > 0
    pd.testing.assert_series_equal(replay.equity_curve, original.equity_curve)
    pd.testing.assert_frame_equal(replay.selection, original.selection)
    for symbol, rebuilt in tape.draw(idx).frames.items():
        pd.testing.assert_frame_equal(
            rebuilt, snapshot.frames[symbol], check_freq=False
        )
    reverse = _replay(tape, cfg, idx[::-1])
    assert reverse.trades != original.trades
    assert not reverse.selection.equals(original.selection)
    assert ledger_difference(reverse) == pytest.approx(0, abs=1e-7)
    assert snapshot.frames["AAA"].index[-1].date() == END
    private = snapshot.fetch(["AAA"], START, END)["AAA"]
    private.iloc[1, 0] = 12345
    assert not (snapshot.frames["AAA"]["open"] == 12345).any()


def test_common_draws_preserve_opening_gaps_ranges_volume_and_cross_asset_shocks():
    frames = _frames()
    for i, bars in enumerate(frames.values()):
        # Each asset gaps by a different amount on the same source day.
        bars.iloc[8, :4] *= 1.1 + i * 0.05
        bars["adj_close"] = bars.close * 0.8
        bars["raw_close"] = bars.close * 1.25
        bars["dollar_volume"] = bars.raw_close * bars.volume
        bars["dividend"] = 0.0
        bars.loc[bars.index[8], "dividend"] = 1.0 + i
    dates = frames["AAA"].index[5:16]
    tape = MarketTape(FrozenPrices(frames), dates)
    idx = np.array([2, 2, 3, 1, 0, 6, 7, 8, 9, 2])
    drawn = tape.draw(idx)
    for symbol, frame in frames.items():
        rebuilt = drawn.frames[symbol]
        pd.testing.assert_frame_equal(
            rebuilt.iloc[:6], frame.iloc[:6], check_freq=False
        )
        assert rebuilt.index[-1] == dates[-1]
        base = frame.loc[dates]
        sample = rebuilt.loc[dates]
        for col in ["open", "high", "low", "close", "dividend"]:
            actual = sample[col].values[1:] / sample.close.values[:-1]
            expected = base[col].values[idx + 1] / base.close.values[idx]
            np.testing.assert_allclose(actual, expected)
        np.testing.assert_array_equal(
            sample.volume.values[1:], base.volume.values[idx + 1]
        )
        np.testing.assert_allclose(
            sample.raw_close * sample.volume, sample.dollar_volume
        )
        np.testing.assert_allclose(sample.adj_close, sample.close * 0.8)
    for bad in [idx[:-1], -idx, idx.astype(float), idx + 1]:
        with pytest.raises(ValueError, match="source index"):
            tape.draw(bad)


@pytest.mark.parametrize("method", ["circular", "stationary"])
def test_one_snapshot_reproducible_paths_and_isolated_trials(
    tmp_path, monkeypatch, method
):
    register = tmp_path / "user-trials.db"
    monkeypatch.setenv("SCREENER_OPTIMIZER_TRIALS_DB", str(register))
    settings = _settings(method=method, effective_trials=12)
    frames = _frames()
    provider = SingleFetch(frames)
    first = run_backtest_audit(
        _config(), provider, start_date=START, end_date=END, settings=settings
    )
    assert provider.calls == 1 and not register.exists()
    report = first.report
    assert report["status"] == "review"
    assert report["observed"]["ledger_difference"] == pytest.approx(0, abs=1e-7)
    checks = {r["name"]: r["status"] for r in report["checks"]}
    assert checks["Future prices"] == "pass" and checks["Universe"] == "unknown"
    assert (
        checks["Walk-forward integrity"] == "pass" and checks["Calendar"] == "unknown"
    )
    assert len(report["scenarios"]) == 4
    assert report["scenarios"][0]["return"] < report["observed"]["return"]
    assert report["scenarios"][1]["final_equity"] == pytest.approx(
        2 * report["observed"]["final_equity"]
    )
    assert report["walk_forward"]["declared_trials_dsr"] is not None
    assert report["walk_forward"]["evidence"]["aggregate_dsr_trials"] is None
    assert len(report["walk_forward"]["folds"]) == 3
    replay = report["market_replay"]
    assert replay["status"] == "completed" and replay["completed_iterations"] == 5
    assert replay["scope"] == "full_observed_window" and replay["method"] == method
    estimates = replay["estimates"]
    assert (
        estimates["return_p05"] <= estimates["median_return"] <= estimates["return_p95"]
    )
    assert estimates["worst_drawdown"] <= estimates["drawdown_p05"] <= 0
    assert 0 <= estimates["risk_of_ruin"] <= 1
    assert 0 <= estimates["probability_below_benchmark"] <= 1
    assert json.loads(json.dumps(report, allow_nan=False)) == report
    for bars in frames.values():
        bars.loc[bars.index > pd.Timestamp(END), "close"] *= 100
    assert _audit(frames, settings=settings).report == report
    changed = _audit(settings=_settings(method=method, seed=70)).report
    assert changed["market_replay"]["estimates"] != estimates
    assert changed["inputs"]["price_hash"] == report["inputs"]["price_hash"]


def test_no_trades_and_short_history_cannot_pass_the_evidence_gate(tmp_path):
    for run in [
        _audit(cfg=_config(entry_expr="close < 0")),
        _audit(end=date(2024, 1, 18)),
        _audit({}),
    ]:
        report = run.report
        assert report["status"] == "insufficient_data"
        assert not report["walk_forward"]["integrity_passed"]
        replay = report["market_replay"]
        assert not replay["completed_iterations"] and replay["estimates"] is None
        assert "walk-forward" in replay["reason"]
        json.dumps(report, allow_nan=False)
    file = tmp_path / "short.html"
    write_audit_html(run, file)
    assert "Risk estimates N/A" in file.read_text()


@pytest.mark.parametrize(
    "kind,reason",
    [
        ("gap", "missing symbol"),
        ("empty", "missing symbol"),
        ("benchmark", "missing symbol"),
        ("early", "weekday boundary"),
        ("split", "split inside"),
        ("missing_volume", "Zero-volume"),
        ("locked", "Dated sell restrictions"),
        ("oversized", "Block must be shorter"),
    ],
)
def test_missing_or_incompatible_inputs_do_not_silently_change_the_sample(kind, reason):
    frames = _frames()
    cfg = _config()
    s = _settings()
    if kind == "gap":
        frames["AAA"] = frames["AAA"].drop(frames["AAA"].index[10:12])
    elif kind == "empty":
        frames.pop("AAA")
    elif kind == "benchmark":
        frames["SPY"] = frames["SPY"].drop(frames["SPY"].index[34])
    elif kind == "early":
        frames = {k: f.iloc[:55] for k, f in frames.items()}
    elif kind == "split":
        frames["BBB"]["stock_splits"] = 0.0
        frames["BBB"].iloc[12, -1] = 2.0
    elif kind == "missing_volume":
        frames["AAA"].iloc[40, 4] = 0
    elif kind == "locked":
        cfg = _config(
            execution_evidence=_evidence(
                locks=[("2024-01-11", True, "2024-01-12T10:00:00Z")]
            )
        )
    elif kind == "oversized":
        s = _settings(block=61)
    report = _audit(frames, cfg=cfg, settings=s).report
    replay = report["market_replay"]
    unsupported = kind in ("split", "missing_volume", "locked")
    assert report["status"] == ("unsupported" if unsupported else "insufficient_data")
    assert replay["status"] == "skipped"
    assert reason in replay["reason"] and replay["estimates"] is None
    if kind == "gap":
        assert report["coverage"]["missing_quotes"] == 2
        assert "AAA" in report["coverage"]["missing"]


def test_unresolved_positions_stay_reconciled_and_block_market_estimates():
    frames = {"AAA": _bars(20), "SPY": _bars(90)}
    run = _audit(
        frames,
        cfg=_config(
            tickers=("AAA",),
            entry_expr="close > 0",
            hold=80,
            missing_quote_policy="freeze",
        ),
    )
    assert run.observed.unresolved_holdings
    assert abs(ledger_difference(run.observed)) < 1e-6
    assert run.report["observed"]["open_holdings"][0]["stale_sessions"] > 0
    assert run.report["market_replay"]["estimates"] is None
    assert "Unresolved" in run.report["market_replay"]["reason"]


@pytest.mark.parametrize("fault", ["prefix", "accounting", "failed_draw"])
def test_injected_violations_withhold_estimates_instead_of_selecting_good_paths(
    monkeypatch, fault
):
    if fault == "prefix":
        original = FrozenPrices.perturb_after

        def corrupt_prefix(self, cutoff):
            altered = original(self, cutoff)
            for bars in altered.frames.values():
                bars.iloc[6:20, :4] *= 2
            return altered

        monkeypatch.setattr(FrozenPrices, "perturb_after", corrupt_prefix)
    if fault == "accounting":
        monkeypatch.setattr(audit, "ledger_difference", lambda result: 10000.0)
    if fault == "failed_draw":
        original = MarketTape.draw
        count = 0

        def fail_second(self, indices):
            nonlocal count
            count += 1
            if count == 2:
                raise ValueError("synthetic quote gap")
            return original(self, indices)

        monkeypatch.setattr(MarketTape, "draw", fail_second)
    report = _audit().report
    replay = report["market_replay"]
    assert report["status"] == "failed" and replay["estimates"] is None
    if fault == "failed_draw":
        assert count == 2
        assert replay["status"] == "incomplete" and replay["completed_iterations"] == 1
        assert "Path 2 failed" in replay["reason"]
    else:
        assert replay["status"] == "skipped" and not replay["completed_iterations"]


def test_drawdown_recovery_is_measured_from_the_trough():
    assert audit._recovery_bars(np.array([100, 99, 98, 99, 99, 101, 100])) == 3
    assert audit._recovery_bars(np.array([100, 90, 97])) is None
    assert audit._recovery_bars(np.array([100, 103, 104])) == 0


def _command(tmp_path: Path) -> list[str]:
    return [
        "backtest-audit",
        "-m",
        "us",
        "--tickers",
        "AAA,BBB",
        "--entry",
        "close > sma(close, 5)",
        "--start",
        START.isoformat(),
        "--end",
        END.isoformat(),
        "--benchmark",
        "SPY",
        "--hold",
        "3",
        "--top",
        "1",
        "--commission-bps",
        "5",
        "--train-days",
        "35",
        "--test-days",
        "14",
        "--embargo-days",
        "1",
        "--effective-trials",
        "12",
        "--market-paths",
        "6",
        "--block",
        "5",
        "--bootstrap-method",
        "stationary",
        "--seed",
        "27",
        "--report",
        str(tmp_path / "audit.html"),
        "--json",
        str(tmp_path / "audit.json"),
    ]


def test_offline_cli_report_is_consistent_and_reproducible(tmp_path):
    provider = SingleFetch(_frames())
    args = _command(tmp_path)
    run = CliRunner().invoke(cli, args, obj=provider)
    assert run.exit_code == 0, run.output
    assert "Review assumptions" in run.output
    assert "Completed paths  6 / 6" in run.output and provider.calls == 1
    data = json.loads((tmp_path / "audit.json").read_text())
    assert data["inputs"]["config"]["top"] == 1
    assert data["settings"]["seed"] == 27
    assert data["market_replay"]["method"] == "stationary"
    assert data["market_replay"]["completed_iterations"] == 6
    html = (tmp_path / "audit.html").read_text()
    assert "6 / 6" in html and "Market replay" in html
    assert data["inputs"]["price_hash"] in html
    assert "Walk-forward evidence" in html and "Deflated Sharpe" in html
    csv = CliRunner().invoke(cli, [*args, "--csv"], obj=SingleFetch(_frames()))
    assert csv.exit_code == 0 and csv.output.startswith("ticker,rank,signal_date")
    assert "Review assumptions" not in csv.output
    assert data == json.loads((tmp_path / "audit.json").read_text())


def test_cli_no_trade_window_reports_reason_and_null_estimates(tmp_path):
    args = _command(tmp_path)
    args[args.index("--entry") + 1] = "close < 0"
    run = CliRunner().invoke(cli, args, obj=SingleFetch(_frames()))
    assert run.exit_code == 0, run.output
    assert "Risk estimates N/A" in run.output
    data = json.loads((tmp_path / "audit.json").read_text())
    assert data["status"] == "insufficient_data"
    assert data["market_replay"]["estimates"] is None
    assert "Risk estimates N/A" in (tmp_path / "audit.html").read_text()


def test_html_escapes_warnings_and_text_fields(tmp_path):
    test = _audit(universe_note="<script>alert(1)</script>")
    out = tmp_path / "escaped.html"
    write_audit_html(test, out)
    html = out.read_text()
    assert "<script>alert(1)</script>" not in html
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html


@pytest.mark.parametrize(
    "args",
    [
        ["--market-paths", "0"],
        ["--block", "0"],
        ["--seed", "-1"],
        ["--train-days", "-1"],
        ["--ruin-threshold", "1.1"],
        ["--stress-participation", "0"],
        ["--interval", "5m"],
    ],
)
def test_bad_cli_parameters_do_not_download_data(args, tmp_path):
    fetcher = SingleFetch(_frames())
    # Use a minimal command so each tested option appears once.
    run = CliRunner().invoke(
        cli,
        [
            "backtest-audit",
            "-m",
            "us",
            "--tickers",
            "AAA",
            "--entry",
            "close > 0",
            "--json",
            str(tmp_path / "bad.json"),
            *args,
        ],
        obj=fetcher,
    )
    assert run.exit_code != 0 and fetcher.calls == 0
    assert not (tmp_path / "bad.json").exists()


def test_cli_rejects_shared_json_and_html_paths(tmp_path):
    args = _command(tmp_path)
    args[-1] = args[-3]
    run = CliRunner().invoke(cli, args, obj=SingleFetch(_frames()))
    assert run.exit_code == 2 and "different paths" in run.output


@pytest.mark.parametrize(
    "case", ["duplicate", "unordered", "nonfinite", "negative", "range", "missing"]
)
def test_invalid_raw_data_fails_before_simulation(case):
    data = _frames()
    frame = data["AAA"]
    if case == "duplicate":
        data["AAA"] = pd.concat([frame, frame.iloc[[-1]]])
    elif case == "unordered":
        data["AAA"] = frame[::-1]
    elif case == "nonfinite":
        frame.iloc[22, 1] = np.inf
    elif case == "negative":
        frame.iloc[22, 4] = -1
    elif case == "range":
        frame.iloc[22, 2] = 500
    elif case == "missing":
        data["AAA"] = frame.drop(columns="volume")
    with pytest.raises(ValueError, match="AAA"):
        _audit(data)


@pytest.mark.parametrize(
    "field,endpoint,direction", [("high", "close", -1), ("low", "open", 1)]
)
def test_snapshot_repairs_only_one_float_step_and_preserves_source(
    field, endpoint, direction
):
    frames = _frames()
    frame = frames["AAA"]
    day = frame.index[22]
    frame.loc[day, ["open", "high", "low", "close"]] = [99, 100, 99, 100]
    price = frame.at[day, endpoint]
    error = np.nextafter(price, direction * np.inf)
    frame.at[day, field] = error
    warnings = []
    fetcher = SingleFetch(frames)
    _, snapshot = freeze_daily_prices(_config(), fetcher, START, END, warnings)
    assert snapshot.frames["AAA"].at[day, field] == frame.at[day, endpoint]
    assert fetcher._data["AAA"].at[day, field] == error
    assert any("AAA" in w and "rounding" in w for w in warnings)

    frame.at[day, field] = np.nextafter(error, direction * np.inf)
    with pytest.raises(ValueError, match="inconsistent OHLC"):
        freeze_daily_prices(_config(), SingleFetch(frames), START, END, [])


@pytest.mark.parametrize(
    "flags",
    [
        {"fundamentals_provider": "fmp"},
        {"earnings_blackout_days": 3},
        {"sector_neutral": True},
    ],
)
def test_external_inputs_require_their_own_replay_model(flags):
    with pytest.raises(ValueError, match="price-driven"):
        _audit(cfg=_config(**flags))


@pytest.mark.parametrize("side", ["entry", "exit"])
def test_partial_signal_failure_cannot_reduce_the_audited_universe(side):
    frames = _frames()
    frames["AAA"]["raw_close"] = frames["AAA"].close
    cfg = _config(**{f"{side}_expr": "raw_close > 0"})
    with pytest.raises(ValueError, match=f"BBB {side} evaluation failed.*raw_close"):
        _audit(frames, cfg=cfg)


def test_cli_reports_invalid_expression_without_fetching(tmp_path):
    args = _command(tmp_path)
    args[args.index("--entry") + 1] = "close >"
    fetcher = SingleFetch(_frames())
    run = CliRunner().invoke(cli, args, obj=fetcher)
    assert run.exit_code == 1 and "Error:" in run.output
    assert fetcher.calls == 0


def test_external_precomputed_signals_are_not_carried_into_market_draws():
    frames = _frames()
    frames["AAA"]["vendor_score"] = 2.5
    with pytest.raises(ValueError, match="external signal inputs.*vendor_score"):
        _audit(frames, cfg=_config(entry_expr="vendor_score > 0"))


def test_missing_prices_do_not_report_fake_zero_returns(tmp_path):
    frames = _frames()
    frames.pop("SPY")
    missing = _audit(frames).report
    assert missing["observed"]["benchmark_return"] is None
    assert missing["walk_forward"]["metrics"]["benchmark_return"] is None
    assert all(row["benchmark_return"] is None for row in missing["scenarios"])
    empty = _audit({})
    assert empty.report["observed"]["return"] is None
    assert not empty.report["scenarios"]
    file = tmp_path / "empty.html"
    write_audit_html(empty, file)
    assert "No observed marks" in file.read_text()


def test_untraded_index_volume_and_unrelated_sell_lock_do_not_constrain_orders():
    frames = _frames()
    frames["SPY"]["volume"] = 0
    evidence = _evidence(
        ticker="ZZZ", locks=[("2024-01-11", True, "2024-01-12T10:00:00Z")]
    )
    report = _audit(frames, cfg=_config(execution_evidence=evidence)).report
    assert report["coverage"]["zero_volume_stock_bars"] == 0
    assert report["market_replay"]["status"] == "completed"


def test_replay_does_not_use_a_frozen_snapshot_to_fetch_extra_symbols():
    with pytest.raises(ValueError, match="outside"):
        FrozenPrices(_frames()).fetch(["NOT_CAPTURED"], START, END)


def test_future_partial_sales_may_only_change_roundoff_in_a_reconstructed_lot():
    tickers = tuple("ABCDE")
    frames = {
        symbol: make_bars(
            start="2023-08-01",
            n=400,
            seed=10 + i,
            drift=0.05 + (0.02 * i),
            open_base=100 + 10 * i,
        )
        for i, symbol in enumerate([*tickers, "SPY"])
    }
    start = frames["A"].index[75].date()
    end = frames["A"].index[327].date()
    cfg = _cfg(
        tickers=tickers,
        top=3,
        entry_expr="close > sma(close, 20)",
        initial_capital=100000,
        hold=12,
        partial_exits=((0.03, 0.33),),
        stop_loss=0.05,
        commission_bps=7,
        slippage_bps=3,
    )
    cfg, prices = freeze_daily_prices(cfg, StubPriceFetcher(frames), start, end, [])
    baseline = run_rolling_backtest(cfg, prices, start_date=start, end_date=end)
    cutoff = baseline.equity_curve.index[126]
    alternate = run_rolling_backtest(
        cfg, prices.perturb_after(cutoff), start_date=start, end_date=end
    )
    assert audit._same_prefix(baseline, alternate, cutoff)
    alternate.equity_curve.iloc[20] += 0.01
    assert not audit._same_prefix(baseline, alternate, cutoff)


@pytest.mark.parametrize("lead", [1, 3, 5, 10, 20])
@pytest.mark.parametrize("side", ["entry", "exit"])
def test_future_price_probe_catches_leaks_before_a_fill(monkeypatch, side, lead):
    from screener.backtester import signal_panel

    original = signal_panel.evaluate_panel_many

    def lookahead(nodes, bars, **kwargs):
        results = original(nodes, bars, **kwargs)
        for symbol, frame in bars.items():
            close = frame.close
            results[0 if side == "entry" else 1][symbol] = (
                close.shift(-lead) > close
            ).to_numpy()
        return results

    monkeypatch.setattr(signal_panel, "evaluate_panel_many", lookahead)
    report = _audit(cfg=_config(exit_expr="close < 0")).report
    assert report["status"] == "failed"
    assert report["market_replay"]["status"] == "skipped"
    assert report["market_replay"]["estimates"] is None
    assert "signals" in report["market_replay"]["reason"]
    assert report["future_signal_cutoffs"]


@pytest.mark.parametrize(
    ("side", "day"), [("entry", "2024-01-11"), ("exit", "2024-01-17")]
)
def test_daily_signal_probe_catches_sparse_leak_among_frequent_signals(
    monkeypatch, side, day
):
    from screener.backtester import signal_panel

    original = signal_panel.evaluate_panel_many

    # BBB legitimately signals each day. Neither date is in the 32 execution
    # probes. On the second date tomorrow's decline suppresses the exit entirely.
    def mixed_signals(nodes, bars, **kwargs):
        results = original(nodes, bars, **kwargs)
        close = bars["AAA"].close
        leak = (close.index == pd.Timestamp(day)) & (close.shift(-1) > close)
        results[0 if side == "entry" else 1]["AAA"] = leak.to_numpy()
        return results

    monkeypatch.setattr(signal_panel, "evaluate_panel_many", mixed_signals)
    report = _audit(cfg=_config(entry_expr="close > 0", exit_expr="close < 0")).report
    assert report["status"] == "failed"
    assert report["future_signal_cutoffs"][-1] == day
    assert day not in report["future_execution_cutoffs"]
    assert report["market_replay"]["estimates"] is None
    assert "signals" in report["market_replay"]["reason"]


@pytest.mark.parametrize("field", ["filter", "rank_score", "dollar_volume"])
def test_probe_catches_leak_in_candidate_inputs_without_an_order(monkeypatch, field):
    from screener.backtester import signal_panel

    build = signal_panel._build_rolling_candidate_matrices
    day = pd.Timestamp("2024-01-11")

    def with_leak(bars, entries, filters, *args, **kwargs):
        close = bars["AAA"].close
        leak = (close.index == day) & (close.shift(-1) > close)
        if field == "filter":
            filters = {**filters, "AAA": leak}
        else:
            bars = {**bars, "AAA": bars["AAA"].assign(**{field: leak.astype(float)})}
        return build(bars, entries, filters, *args, **kwargs)

    monkeypatch.setattr(signal_panel, "_build_rolling_candidate_matrices", with_leak)
    run = _audit(cfg=_config(entry_expr="close < 0"))
    assert not run.observed.trades
    assert run.report["status"] == "failed"
    assert run.report["future_signal_cutoffs"][-1] == day.date().isoformat()
    assert run.report["market_replay"]["estimates"] is None
    assert "signals" in run.report["market_replay"]["reason"]


def test_cutoffs_include_decisions_but_do_not_require_same_later_limit_fills(
    monkeypatch,
):
    checked = []
    original = audit._same_prefix

    def track_execution(left, right, cutoff):
        checked.append(cutoff.date().isoformat())
        return original(left, right, cutoff)

    monkeypatch.setattr(audit, "_same_prefix", track_execution)
    cfg = _config(entry_order_type="limit", entry_limit_bps=70, entry_limit_ttl_bars=3)
    run = _audit(cfg=cfg)
    assert run.report["status"] == "review"
    cutoffs = run.report["future_execution_cutoffs"]
    assert run.report["future_price_cutoffs"] == cutoffs
    assert run.report["future_signal_cutoffs"] == [
        d.date().isoformat() for d in run.observed.equity_curve.index[:-1]
    ]
    assert checked == cutoffs
    assert len(set(cutoffs)) == len(cutoffs) and 9 < len(cutoffs) <= 32
    assert cutoffs[0] == START.isoformat()
    assert cutoffs[-1] == run.observed.equity_curve.index[-2].date().isoformat()
    observed = _audit().observed
    cutoff = pd.Timestamp(observed.selection.iloc[0]["signal_date"])
    assert cutoff < pd.Timestamp(observed.trades[0].entry_date)
    changed = observed.model_copy(deep=True)
    changed.selection.loc[0, "ticker"] = "LEAK"
    assert not audit._same_prefix(observed, changed, cutoff)


def test_listing_filter_quarantines_invalid_prints_before_price_validation():
    frames = _frames()
    frames["AAA"].iloc[:2, 1] = -99
    evidence = _evidence(listed_on="2024-01-03")
    report = _audit(frames, cfg=_config(execution_evidence=evidence)).report
    assert report["status"] == "review"
    assert any("excluded 2 bars outside" in w for w in report["warnings"])


def test_long_hold_and_replay_assumptions_are_visible_in_the_checks():
    cfg = _config(hold=20, membership_added=(("BBB", START), ("AAA", START)))
    report = _audit(cfg=cfg).report
    checks = {row["name"]: row for row in report["checks"]}
    assert checks["Holding period"]["status"] == "warn"
    assert "original calendar" in checks["Universe"]["detail"]
    assert "Dollar turnover" in checks["Replay volume"]["detail"]
    assert "integrity only" in checks["Walk-forward integrity"]["detail"]


def test_participation_stress_discloses_freeze_even_when_the_limit_never_binds(
    tmp_path,
):
    from io import StringIO
    from rich.console import Console
    from screener.backtester.audit_report import print_audit

    stock = _bars(12, volume=10_000_000)
    stock.iloc[7:, :4] *= 0.5
    stock = stock.drop(stock.index[3:7])
    other = _bars(12, price=20, volume=10_000_000)
    cfg = _cfg(
        tickers=("AAA", "BBB"),
        entry_expr="close > 80",
        hold=20,
        max_volume_participation=0.02,
        avg_dollar_volume_window=1,
    )
    run = run_backtest_audit(
        cfg,
        SingleFetch({"AAA": stock, "BBB": other, "SPY": other}),
        start_date=cfg.as_of,
        end_date=other.index[-1].date(),
        settings=_settings(paths=1, train_days=5, test_days=4, block=2),
    )
    report = run.report
    participation, freeze = report["scenarios"][2:]
    # Only 100 shares were held. The 5% sale limit allows 500,000.
    assert report["observed"]["return"] == 0
    assert participation["return"] == freeze["return"] == -0.5
    name = participation["name"]
    assert "2.00%" in name and "5.00%" in name
    assert "freeze" in name and "positive current and trailing volume" in name
    target = tmp_path / "stress.html"
    write_audit_html(run, target)
    assert name in target.read_text()
    out = StringIO()
    print_audit(run, Console(file=out, width=180))
    assert name in out.getvalue()


@pytest.mark.parametrize("csv", [True, False])
def test_failed_replay_writes_diagnostics_and_returns_failure(
    tmp_path, monkeypatch, csv
):
    def cannot_execute(self, indices):
        raise RuntimeError("synthetic path could not execute")

    monkeypatch.setattr(MarketTape, "draw", cannot_execute)
    args = _command(tmp_path)
    if csv:
        args.append("--csv")
    run = CliRunner().invoke(cli, args, obj=SingleFetch(_frames()))
    assert run.exit_code == 1
    report = json.loads((tmp_path / "audit.json").read_text())
    assert report["status"] == "failed"
    assert report["market_replay"]["estimates"] is None
    assert "synthetic path could not execute" in (tmp_path / "audit.html").read_text()
    if csv:
        assert run.output.startswith("ticker,rank,signal_date")


def test_india_replay_reconciles_dividends_on_partial_whole_share_sales():
    source = _frames()
    frames = {"AAA.NS": source["AAA"], "BBB.NS": source["BBB"], "^NSEI": source["SPY"]}
    for frame in frames.values():
        frame["dividend"] = 0.0
        frame.loc[frame.index[::3], "dividend"] = 1.2
        frame["split_factor"] = frame["raw_split_factor"] = 1.0
        frame["stock_splits"] = 0.0
        frame["raw_close"] = frame["close"]
        frame["dollar_volume"] = frame.close * frame.volume
    frames["^NSEI"]["volume"] = 0
    cfg = _config(
        market="india",
        tickers=("NSE:AAA", "NSE:BBB"),
        benchmark="^NSEI",
        cost_model="india",
        price_adjustment="splits_only",
        hold=5,
        max_exit_volume_participation=0.10,
        partial_exits=((0.007, 0.5),),
    )
    run = _audit(frames, cfg=cfg, settings=_settings(paths=3, method="stationary"))
    assert run.report["market_replay"]["completed_iterations"] == 3
    tranches = {}
    for trade in run.observed.trades:
        assert trade.shares == int(trade.shares)
        tranches.setdefault((trade.ticker, trade.open_seq), []).append(trade.shares)
        bars = frames[trade.ticker.removeprefix("NSE:") + ".NS"]
        entitled = (bars.index > pd.Timestamp(trade.entry_date)) & (
            bars.index <= pd.Timestamp(trade.exit_date)
        )
        assert trade.dividend_income == pytest.approx(
            trade.shares * bars.loc[entitled, "dividend"].sum()
        )
    partials = [lot for lot in tranches.values() if len(lot) == 2]
    assert partials and all(lot[0] == sum(lot) // 2 for lot in partials)
    assert any(lot[1] > lot[0] for lot in partials)


@pytest.mark.parametrize(
    "leak", ["tomorrow_green", "later_green", "upper_half", "sparse", "volume"]
)
def test_probe_changes_future_candle_shape_and_uses_signal_dates(monkeypatch, leak):
    from screener.backtester import signal_panel

    original = signal_panel.evaluate_panel_many

    def lookahead(nodes, bars, **kwargs):
        results = original(nodes, bars, **kwargs)
        for symbol, frame in bars.items():
            if leak == "sparse":
                # These signal days fall between the nine regularly spaced cutoffs.
                gate = np.arange(len(frame)) % 17 == 2
                signal = gate & (frame.close.shift(-1) > frame.close)
            elif leak == "upper_half":
                signal = ((frame.close - frame.low) > (frame.high - frame.close)).shift(
                    -1, fill_value=False
                )
            elif leak == "volume":
                signal = frame.volume.shift(-1) < frame.volume
            else:
                lead = 3 if leak == "later_green" else 1
                signal = frame.close.shift(-lead) > frame.open.shift(-lead)
            results[0][symbol] = signal.to_numpy()
        return results

    monkeypatch.setattr(signal_panel, "evaluate_panel_many", lookahead)
    report = _audit().report
    assert report["status"] == "failed"
    assert "signals" in report["market_replay"]["reason"]
    assert report["market_replay"]["estimates"] is None


def test_perturbation_keeps_valid_bars_and_adjustments_and_only_changes_the_future():
    prices = _frames()
    for frame in prices.values():
        frame["raw_close"] = frame.close * 1.5
        frame["adj_close"] = frame.close * 0.9
        frame["dollar_volume"] = frame.raw_close * frame.volume
    snapshot = FrozenPrices(prices)
    cutoff = prices["AAA"].index[30]
    changed = snapshot.perturb_after(cutoff)
    for ticker, frame in changed.frames.items():
        original = prices[ticker]
        pd.testing.assert_frame_equal(
            original.loc[:cutoff], frame.loc[:cutoff], check_dtype=False
        )
        later = frame.index > cutoff
        assert (frame.high >= frame[["open", "close"]].max(axis=1)).all()
        assert (frame.low <= frame[["open", "close"]].min(axis=1)).all()
        assert (frame.low > 0).all()
        assert ((frame.close > frame.open) != (original.close > original.open))[
            later
        ].all()
        assert (frame.volume > original.volume)[later].any()
        assert (frame.volume < original.volume)[later].any()
        np.testing.assert_allclose(frame.raw_close, frame.close * 1.5)
        np.testing.assert_allclose(frame.adj_close, frame.close * 0.9)
        np.testing.assert_allclose(frame.dollar_volume, frame.raw_close * frame.volume)
