"""The audit's look-ahead probe: prices after a cutoff must not change what came before it."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from screener.backtester import audit, run_rolling_backtest
from screener.backtester.market_replay import FrozenPrices, freeze_daily_prices
from tests.conftest import StubPriceFetcher, make_bars
from tests.correctness.test_equity_execution_sizing_pr2 import _cfg
from tests.test_backtest_audit import (
    END,
    START,
    SingleFetch,
    _audit,
    _config,
    _frames,
)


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
    cfg, prices = freeze_daily_prices(_config(), SingleFetch(_frames()), START, END, [])
    observed = run_rolling_backtest(cfg, prices, start_date=START, end_date=END)
    cutoff = pd.Timestamp(observed.selection.iloc[0]["signal_date"])
    assert cutoff < pd.Timestamp(observed.trades[0].entry_date)
    changed = observed.model_copy(deep=True)
    changed.selection.loc[0, "ticker"] = "LEAK"
    assert not audit._same_prefix(observed, changed, cutoff)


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


def test_too_few_sessions_to_probe_is_unknown_and_not_a_pass():
    checks = {row["name"]: row["status"] for row in _audit({}).report["checks"]}
    assert checks["Future prices"] == "unknown"
