from __future__ import annotations

from datetime import date

import pandas as pd
import pytest

from screener.backtester.fills import (
    FillModel,
    _resolve_stop_fill,
    _resolve_target_fill,
)
from screener.backtester.models import BacktestConfig
from screener.backtester.slippage import HalfSpreadSlippage


def _cfg(**overrides) -> BacktestConfig:
    defaults = dict(
        market="us",
        as_of=date(2024, 3, 1),
        hold=5,
        top=10,
        entry_expr="close > sma(close, 3)",
        exit_expr=None,
        stop_loss=None,
        take_profit=None,
        trailing_stop=None,
        slippage_bps=0.0,
        commission_bps=0.0,
        initial_capital=100_000.0,
        benchmark="SPY",
        tickers=None,
    )
    defaults.update(overrides)
    return BacktestConfig(**defaults)


def _bars() -> pd.DataFrame:
    idx = pd.date_range("2024-03-01", periods=4, freq="D")
    return pd.DataFrame(
        {
            "open": [10.0, 11.0, 12.0, 13.0],
            "high": [10.5, 11.5, 12.5, 13.5],
            "low": [9.5, 10.5, 11.5, 12.5],
            "close": [10.2, 11.2, 12.2, 13.2],
            "volume": [1000.0, 1000.0, 1000.0, 1000.0],
        },
        index=idx,
    )


def test_entry_moo_fills_next_bar_open():
    fm = FillModel(_cfg(entry_order_type="moo", slippage_bps=0.0))
    idx, fill, warn = fm.entry_price(_bars(), signal_idx=0)
    assert (idx, warn) == (1, None)
    assert fill == pytest.approx(11.0)


def test_entry_moc_fills_next_bar_close():
    fm = FillModel(_cfg(entry_order_type="moc", slippage_bps=0.0))
    idx, fill, warn = fm.entry_price(_bars(), signal_idx=0)
    assert (idx, warn) == (1, None)
    assert fill == pytest.approx(11.2)


def test_entry_limit_fills_at_min_of_open_and_limit():
    cfg = _cfg(entry_order_type="limit", entry_limit_bps=1000.0, slippage_bps=0.0)
    fm = FillModel(cfg)
    idx, fill, warn = fm.entry_price(_bars(), signal_idx=0)
    assert idx is None and fill is None
    assert "never filled" in (warn or "")


def test_entry_limit_requires_limit_bps():
    cfg = _cfg(entry_order_type="limit", entry_limit_bps=100.0).model_copy(
        update={"entry_limit_bps": None}
    )
    fm = FillModel(cfg)
    idx, fill, warn = fm.entry_price(_bars(), signal_idx=0)
    assert idx is None and fill is None
    assert "requires entry_limit_bps" in (warn or "")


def test_config_refuses_limit_without_limit_bps():
    with pytest.raises(ValueError, match="requires entry_limit_bps"):
        _cfg(entry_order_type="limit", entry_limit_bps=None)


def test_entry_no_post_signal_bar_warns():
    fm = FillModel(_cfg(entry_order_type="moo"))
    idx, fill, warn = fm.entry_price(_bars(), signal_idx=3)
    assert idx is None and fill is None
    assert warn == "no post-signal entry bar"


def test_entry_applies_buy_slippage_to_reference():
    fm = FillModel(_cfg(entry_order_type="moo", slippage_bps=50.0))
    _idx, fill, _warn = fm.entry_price(_bars(), signal_idx=0)
    assert fill == pytest.approx(11.0 * (1.0 + 50.0 / 10_000.0))


def test_resolve_entry_quote_preserves_unslipped_entry_ref():
    fm = FillModel(_cfg(entry_order_type="moo", slippage_bps=200.0))
    quote = fm.resolve_entry_quote(_bars(), signal_idx=0)
    assert quote.entry_idx == 1
    assert quote.entry_ref == pytest.approx(11.0)
    assert quote.entry_fill == pytest.approx(11.0 * 1.02)
    assert quote.warning is None


def test_resolve_entry_quote_limit_touched_inside_bar_caps_fill_at_limit():
    idx = pd.date_range("2024-03-01", periods=3, freq="D")
    bars = pd.DataFrame(
        {
            "open": [100.0, 100.0, 100.0],
            "high": [101.0, 101.0, 101.0],
            "low": [99.0, 98.5, 99.5],
            "close": [100.0, 99.5, 100.0],
            "volume": [1000.0, 1000.0, 1000.0],
        },
        index=idx,
    )
    fm = FillModel(
        _cfg(entry_order_type="limit", entry_limit_bps=100.0, slippage_bps=50.0)
    )
    quote = fm.resolve_entry_quote(bars, signal_idx=0)
    assert quote.entry_idx == 1
    assert quote.entry_ref == pytest.approx(99.0)
    assert quote.entry_fill == pytest.approx(99.0)
    assert quote.shares > 0
    assert quote.warning is None


def test_resolve_entry_quote_gap_down_limit_uses_open_ref_and_caps_fill_at_limit():
    idx = pd.date_range("2024-03-01", periods=3, freq="D")
    bars = pd.DataFrame(
        {
            "open": [100.0, 95.0, 96.0],
            "high": [101.0, 98.0, 97.0],
            "low": [99.0, 95.0, 95.5],
            "close": [100.0, 97.0, 96.5],
            "volume": [1000.0, 1000.0, 1000.0],
        },
        index=idx,
    )
    fm_moderate = FillModel(
        _cfg(entry_order_type="limit", entry_limit_bps=100.0, slippage_bps=200.0)
    )
    quote_moderate = fm_moderate.resolve_entry_quote(bars, signal_idx=0)
    assert quote_moderate.entry_idx == 1
    assert quote_moderate.entry_ref == pytest.approx(95.0)
    assert quote_moderate.entry_fill == pytest.approx(95.0 * 1.02)
    assert quote_moderate.warning is None

    fm_large = FillModel(
        _cfg(entry_order_type="limit", entry_limit_bps=100.0, slippage_bps=600.0)
    )
    quote_large = fm_large.resolve_entry_quote(bars, signal_idx=0)
    assert quote_large.entry_idx == 1
    assert quote_large.entry_ref == pytest.approx(95.0)
    assert quote_large.entry_fill == pytest.approx(99.0)
    assert quote_large.warning is None


def test_resolve_entry_quote_moc_uses_close_ref_and_slipped_fill():
    fm = FillModel(_cfg(entry_order_type="moc", slippage_bps=150.0))
    quote = fm.resolve_entry_quote(_bars(), signal_idx=0)
    assert quote.entry_idx == 1
    assert quote.entry_ref == pytest.approx(11.2)
    assert quote.entry_fill == pytest.approx(11.2 * 1.015)
    assert quote.shares > 0
    assert quote.warning is None


def test_resolve_entry_quote_unfilled_limit_returns_none_fields():
    fm = FillModel(
        _cfg(entry_order_type="limit", entry_limit_bps=1000.0, slippage_bps=50.0)
    )
    quote = fm.resolve_entry_quote(_bars(), signal_idx=0)
    assert quote.entry_idx is None
    assert quote.entry_ref is None
    assert quote.entry_fill is None
    assert quote.shares == 0.0
    assert "never filled" in (quote.warning or "")


def test_exit_stop_gap_down_uses_bar_open():
    fm = FillModel(_cfg(gap_fills=True, slippage_bps=0.0))
    px = fm.exit_price(reason="stop", bar_open=90.0, level=95.0)
    assert px == pytest.approx(90.0)


def test_exit_stop_inside_bar_uses_stop_ref():
    fm = FillModel(_cfg(gap_fills=True, slippage_bps=0.0))
    px = fm.exit_price(reason="stop", bar_open=98.0, level=95.0)
    assert px == pytest.approx(95.0)


def test_exit_target_gap_up_uses_bar_open():
    fm = FillModel(_cfg(gap_fills=True, slippage_bps=0.0))
    px = fm.exit_price(reason="target", bar_open=110.0, level=105.0)
    assert px == pytest.approx(110.0)


def test_exit_gap_fills_disabled_uses_level():
    fm = FillModel(_cfg(gap_fills=False, slippage_bps=0.0))
    assert fm.exit_price(reason="stop", bar_open=90.0, level=95.0) == pytest.approx(
        95.0
    )
    assert fm.exit_price(reason="target", bar_open=110.0, level=105.0) == pytest.approx(
        105.0
    )


def test_exit_trail_uses_stop_resolution():
    fm = FillModel(_cfg(gap_fills=True, slippage_bps=0.0))
    assert fm.exit_price(reason="trail", bar_open=90.0, level=95.0) == pytest.approx(
        90.0
    )


def test_exit_close_reasons_use_close():
    fm = FillModel(_cfg(slippage_bps=0.0))
    for reason in ("exit_expr", "time", "eod"):
        assert fm.exit_price(reason=reason, close=42.0) == pytest.approx(42.0)


def test_exit_uses_default_fixed_bps_slippage_model():
    fm = FillModel(_cfg(slippage_bps=25.0))
    px = fm.exit_price(reason="eod", close=100.0)
    assert px == pytest.approx(99.75)


def test_explicit_model_overrides_bps():
    fm = FillModel(
        _cfg(slippage_bps=50.0, slippage_model=HalfSpreadSlippage(half_spread_bps=5.0))
    )
    px = fm.exit_price(reason="eod", close=100.0)
    assert px == pytest.approx(99.95)


def test_partial_exit_pricing_matches_target_resolution():
    fm = FillModel(_cfg(gap_fills=True, slippage_bps=10.0))
    direct = fm.exit_price(reason="target", bar_open=110.0, level=105.0)
    assert direct == pytest.approx(110.0 * (1.0 - 10.0 / 10_000.0))


def test_resolve_helpers_round_trip():
    assert _resolve_stop_fill(90.0, 95.0, True) == 90.0
    assert _resolve_stop_fill(98.0, 95.0, True) == 95.0
    assert _resolve_target_fill(110.0, 105.0, True) == 110.0
    assert _resolve_target_fill(100.0, 105.0, True) == 105.0


def test_india_whole_share_affordability_uses_raw_close_and_keeps_pnl_invariant():
    from screener.backtester.portfolio import Portfolio
    from screener.backtester.rolling_simulation import run_rolling_backtest
    from tests.conftest import StubPriceFetcher

    idx = pd.bdate_range("2024-03-01", periods=5)
    unadjusted = pd.DataFrame(
        {
            "open": [1000.0, 1000.0, 1050.0, 1100.0, 1100.0],
            "high": [1010.0, 1010.0, 1060.0, 1110.0, 1110.0],
            "low": [990.0, 990.0, 1040.0, 1090.0, 1090.0],
            "close": [1000.0, 1000.0, 1050.0, 1100.0, 1100.0],
            "raw_close": [1000.0, 1000.0, 1050.0, 1100.0, 1100.0],
            "volume": [1000.0] * 5,
        },
        index=idx,
    )
    adjusted = unadjusted.copy()
    for col in ("open", "high", "low", "close"):
        adjusted[col] = adjusted[col] * 0.8

    fm = FillModel(_cfg(market="india", top=1, slippage_bps=0.0, commission_bps=0.0))

    unaffordable = fm.resolve_entry_quote(adjusted, signal_idx=0, budget=900.0)
    assert unaffordable.shares == 0.0

    quote_unadj = fm.resolve_entry_quote(unadjusted, signal_idx=0, budget=2500.0)
    quote_adj = fm.resolve_entry_quote(adjusted, signal_idx=0, budget=2500.0)
    assert quote_unadj.shares == pytest.approx(2.0)
    assert quote_adj.shares == pytest.approx(2.5)
    assert quote_adj.entry_fill == pytest.approx(800.0)
    assert quote_adj.shares * quote_adj.entry_fill == pytest.approx(
        quote_unadj.shares * quote_unadj.entry_fill
    )

    p_unadj = Portfolio(2500.0, 1, whole_shares=False)
    p_adj = Portfolio(2500.0, 1, whole_shares=False)
    p_unadj.open(
        "AAA",
        idx[1].date(),
        quote_unadj.entry_fill,
        budget=2500.0,
        shares=quote_unadj.shares,
    )
    p_adj.open(
        "AAA",
        idx[1].date(),
        quote_adj.entry_fill,
        budget=2500.0,
        shares=quote_adj.shares,
    )
    t_unadj = p_unadj.close("AAA", idx[3].date(), 1100.0, "time")
    t_adj = p_adj.close("AAA", idx[3].date(), 880.0, "time")
    assert t_adj.entry_cost == pytest.approx(t_unadj.entry_cost)
    assert t_adj.exit_value == pytest.approx(t_unadj.exit_value)
    assert t_adj.pnl == pytest.approx(t_unadj.pnl)
    assert p_adj.cash() == pytest.approx(p_unadj.cash())

    spy = unadjusted.copy()
    result_unaffordable = run_rolling_backtest(
        _cfg(
            market="india",
            top=1,
            hold=2,
            entry_expr="close > 0",
            initial_capital=900.0,
            tickers=("AAA",),
            min_price=None,
            min_avg_dollar_volume=None,
        ),
        StubPriceFetcher({"AAA.NS": adjusted, "SPY": spy}),
        start_date=idx[0].date(),
        end_date=idx[-1].date(),
    )
    assert result_unaffordable.trades == []
    assert result_unaffordable.equity_curve.iloc[-1] == pytest.approx(900.0)

    result_affordable = run_rolling_backtest(
        _cfg(
            market="india",
            top=1,
            hold=2,
            entry_expr="close > 0",
            initial_capital=2500.0,
            tickers=("AAA",),
            min_price=None,
            min_avg_dollar_volume=None,
        ),
        StubPriceFetcher({"AAA.NS": adjusted, "SPY": spy}),
        start_date=idx[0].date(),
        end_date=idx[-1].date(),
    )
    assert result_affordable.trades
    assert result_affordable.trades[0].shares == pytest.approx(2.5)
    assert result_affordable.trades[0].entry_cost == pytest.approx(2000.0)
    for trade in result_affordable.trades:
        assert trade.entry_cost == pytest.approx(trade.shares * trade.entry_price)
        assert trade.pnl == pytest.approx(trade.exit_value - trade.entry_cost)
    assert result_affordable.equity_curve.iloc[-1] == pytest.approx(
        2500.0 + sum(t.pnl for t in result_affordable.trades)
    )

    p_india = Portfolio(2500.0, 1, whole_shares=True)
    pos = p_india.open(
        "AAA",
        idx[1].date(),
        quote_adj.entry_fill,
        budget=2500.0,
        shares=quote_adj.shares,
        share_scale=quote_adj.nominal_ratio,
    )
    assert pos.shares == pytest.approx(2.5)
    partial_trade = p_india.partial_close("AAA", idx[2].date(), 850.0, "target", 0.5)
    assert partial_trade.shares == pytest.approx(1.25)

    reverse_split = pd.DataFrame(
        {
            "open": [1000.0, 1000.0, 1000.0],
            "high": [1000.0, 1000.0, 1000.0],
            "low": [1000.0, 1000.0, 1000.0],
            "close": [1000.0, 1000.0, 1000.0],
            "raw_close": [100.0, 100.0, 100.0],
            "volume": [10_000.0, 10_000.0, 10_000.0],
        },
        index=idx[:3],
    )
    quote_rev = fm.resolve_entry_quote(reverse_split, signal_idx=0, budget=500.0)
    assert quote_rev.shares == pytest.approx(0.5)
    assert quote_rev.shares * quote_rev.entry_fill == pytest.approx(500.0)
