from __future__ import annotations

from datetime import date

import pandas as pd
import pytest

from screener.backtester.data import _normalize_frame
from screener.backtester.fills import _resolve_stop_fill, _resolve_target_fill
from screener.backtester.historical import run_backtest
from screener.backtester.models import BacktestConfig
from screener.backtester.portfolio import Portfolio
from screener.backtester.slippage import (
    CompositeSlippage,
    FixedBpsSlippage,
    HalfSpreadSlippage,
    VolumeImpactSlippage,
    apply_slippage,
)
from tests.backtest_helpers import simulate_single_ticker
from tests.conftest import make_bars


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


def test_fixed_bps_slippage_matches_legacy_factor():
    model = FixedBpsSlippage(bps=25.0)
    assert apply_slippage(model, 100.0, "buy") == pytest.approx(100.25)
    assert apply_slippage(model, 100.0, "sell") == pytest.approx(99.75)


def test_half_spread_buys_above_mid_sells_below():
    model = HalfSpreadSlippage(half_spread_bps=10.0)
    assert apply_slippage(model, 100.0, "buy") == pytest.approx(100.10)
    assert apply_slippage(model, 100.0, "sell") == pytest.approx(99.90)


def test_vol_impact_scales_with_sqrt_shares_over_adv():
    model = VolumeImpactSlippage(k=0.1)
    base = model.adverse_fraction(
        "buy", shares=1000.0, adv=1_000_000.0, sigma_daily=0.02
    )
    four_x = model.adverse_fraction(
        "buy", shares=4000.0, adv=1_000_000.0, sigma_daily=0.02
    )
    assert four_x == pytest.approx(2.0 * base, rel=1e-9)


def test_vol_impact_sell_price_floors_at_zero():
    model = VolumeImpactSlippage(k=0.1)
    price = apply_slippage(model, 1.0, "sell", 1e6, adv=10.0, sigma_daily=1.0)
    assert price == 0.0


def test_composite_sums_components():
    a = FixedBpsSlippage(bps=5.0)
    b = HalfSpreadSlippage(half_spread_bps=3.0)
    c = VolumeImpactSlippage(k=0.1)
    comp = CompositeSlippage(models=(a, b, c))
    shares, adv, sig = 1000.0, 1_000_000.0, 0.02
    expected = (
        a.adverse_fraction("buy", shares, adv, sig)
        + b.adverse_fraction("buy", shares, adv, sig)
        + c.adverse_fraction("buy", shares, adv, sig)
    )
    assert comp.adverse_fraction("buy", shares, adv, sig) == pytest.approx(expected)


def test_zero_adv_falls_back_safely():
    model = VolumeImpactSlippage(k=0.5)
    zero_adv = model.adverse_fraction("buy", shares=1000.0, adv=0.0, sigma_daily=0.02)
    assert 0.0 < zero_adv <= 1.0
    assert zero_adv == pytest.approx(min(1.0, 0.5 * 0.02 * (1000.0**0.5)))
    assert model.adverse_fraction("buy", shares=0.0, adv=1e6, sigma_daily=0.02) == 0.0
    assert model.adverse_fraction("buy", shares=1000.0, adv=1e6, sigma_daily=0.0) == 0.0


def test_config_resolves_default_slippage_model_from_bps():
    cfg = _cfg(slippage_bps=42.0)
    assert isinstance(cfg.slippage_model, FixedBpsSlippage)
    assert cfg.slippage_model.bps == pytest.approx(42.0)


def test_custom_slippage_model_overrides_bps_via_engine(monkeypatch):
    bars = make_bars(n=20, seed=11)
    cfg_legacy = _cfg(hold=5, slippage_bps=50.0)
    o_legacy = simulate_single_ticker(bars, signal_idx=3, cfg=cfg_legacy)
    cfg_halfspread = _cfg(
        hold=5,
        slippage_bps=50.0,
        slippage_model=HalfSpreadSlippage(half_spread_bps=5.0),
    )
    o_half = simulate_single_ticker(bars, signal_idx=3, cfg=cfg_halfspread)
    assert o_legacy.trade is not None and o_half.trade is not None
    assert o_half.trade.entry_price < o_legacy.trade.entry_price
    assert o_half.trade.exit_price > o_legacy.trade.exit_price


def test_volume_impact_changes_engine_entry_and_exit_fills():
    bars = make_bars(n=20, seed=11)
    bars["volume"] = 1_000.0
    zero = simulate_single_ticker(
        bars,
        signal_idx=5,
        cfg=_cfg(hold=5, top=1, slippage_model=VolumeImpactSlippage(k=0.0)),
    )
    impacted = simulate_single_ticker(
        bars,
        signal_idx=5,
        cfg=_cfg(hold=5, top=1, slippage_model=VolumeImpactSlippage(k=5.0)),
    )
    assert zero.trade is not None and impacted.trade is not None
    assert impacted.trade.entry_price > zero.trade.entry_price
    assert impacted.trade.exit_price < zero.trade.exit_price


def test_zero_volume_impact_preserves_zero_slippage_numbers_exactly():
    bars = make_bars(n=20, seed=11)
    fixed = simulate_single_ticker(
        bars, signal_idx=5, cfg=_cfg(hold=5, slippage_bps=0.0)
    )
    impact = simulate_single_ticker(
        bars,
        signal_idx=5,
        cfg=_cfg(hold=5, slippage_model=VolumeImpactSlippage(k=0.0)),
    )
    assert fixed.trade == impact.trade


def test_fixed_slippage_skips_unused_liquidity_work(monkeypatch):
    def fail_if_called(*_args, **_kwargs):
        raise AssertionError("fixed slippage must not prepare ADV/sigma")

    monkeypatch.setattr("screener.backtester.core._trailing_liquidity", fail_if_called)
    outcome = simulate_single_ticker(
        make_bars(n=20, seed=11), signal_idx=5, cfg=_cfg(hold=5, slippage_bps=10.0)
    )
    assert outcome.trade is not None


def test_gap_down_stop_fills_at_open_worse_than_stop_ref():
    assert _resolve_stop_fill(bar_open=90.0, stop_ref=95.0, gap_fills=True) == 90.0


def test_gap_up_target_fills_at_open_better_than_target_ref():
    assert (
        _resolve_target_fill(bar_open=110.0, target_ref=105.0, gap_fills=True) == 110.0
    )


def test_gap_fills_false_preserves_legacy_behavior():
    assert _resolve_stop_fill(bar_open=90.0, stop_ref=95.0, gap_fills=False) == 95.0
    assert (
        _resolve_target_fill(bar_open=110.0, target_ref=105.0, gap_fills=False) == 105.0
    )


def test_stop_refprice_fill_when_bar_opens_above_stop():
    assert _resolve_stop_fill(bar_open=98.0, stop_ref=95.0, gap_fills=True) == 95.0


def test_engine_gap_down_stop_uses_bar_open():
    bars = make_bars(
        n=10,
        spikes={
            4: {"open": 100.0, "high": 100.5, "low": 99.5, "close": 100.0},
            5: {"open": 88.0, "high": 88.5, "low": 85.0, "close": 86.0},
        },
    )
    cfg = _cfg(hold=10, stop_loss=0.05, gap_fills=True)
    outcome = simulate_single_ticker(bars, signal_idx=3, cfg=cfg)
    assert outcome.trade is not None
    assert outcome.trade.exit_reason == "stop"
    assert outcome.trade.exit_price == pytest.approx(88.0)


def test_engine_gap_up_target_uses_bar_open():
    bars = make_bars(
        n=10,
        spikes={
            4: {"open": 100.0, "high": 100.5, "low": 99.5, "close": 100.0},
            5: {"open": 120.0, "high": 125.0, "low": 120.0, "close": 122.0},
        },
    )
    cfg = _cfg(hold=10, take_profit=0.10, gap_fills=True)
    outcome = simulate_single_ticker(bars, signal_idx=3, cfg=cfg)
    assert outcome.trade is not None
    assert outcome.trade.exit_reason == "target"
    assert outcome.trade.exit_price == pytest.approx(120.0)


def test_gap_fills_false_engine_reproduces_legacy():
    bars = make_bars(
        n=10,
        spikes={
            4: {"open": 100.0, "high": 100.5, "low": 99.5, "close": 100.0},
            5: {"open": 88.0, "high": 88.5, "low": 85.0, "close": 86.0},
        },
    )
    cfg = _cfg(hold=10, stop_loss=0.05, gap_fills=False)
    outcome = simulate_single_ticker(bars, signal_idx=3, cfg=cfg)
    assert outcome.trade is not None
    assert outcome.trade.exit_price == pytest.approx(95.0)


def test_limit_entry_fills_at_limit_when_low_touches():
    bars = make_bars(
        n=10,
        spikes={
            3: {"open": 100.0, "high": 100.5, "low": 99.5, "close": 100.0},
            4: {"open": 99.0, "high": 99.0, "low": 94.0, "close": 96.0},
        },
    )
    cfg = _cfg(hold=5, entry_order_type="limit", entry_limit_bps=500.0)
    outcome = simulate_single_ticker(bars, signal_idx=3, cfg=cfg)
    assert outcome.trade is not None
    assert outcome.trade.entry_price == pytest.approx(95.0)
    assert outcome.trade.entry_date == bars.index[4].date()


def test_limit_entry_fills_at_bar_open_when_gap_through_limit():
    bars = make_bars(
        n=10,
        spikes={
            3: {"open": 100.0, "high": 100.5, "low": 99.5, "close": 100.0},
            4: {"open": 92.0, "high": 93.0, "low": 90.0, "close": 92.5},
        },
    )
    cfg = _cfg(hold=5, entry_order_type="limit", entry_limit_bps=500.0)
    outcome = simulate_single_ticker(bars, signal_idx=3, cfg=cfg)
    assert outcome.trade is not None
    assert outcome.trade.entry_price == pytest.approx(92.0)


def test_limit_entry_unfilled_when_price_never_touches():
    bars = make_bars(n=10, seed=1)
    for i in range(4, 10):
        bars.iat[i, bars.columns.get_loc("open")] = 110.0
        bars.iat[i, bars.columns.get_loc("high")] = 112.0
        bars.iat[i, bars.columns.get_loc("low")] = 105.0
        bars.iat[i, bars.columns.get_loc("close")] = 108.0
    bars.iat[3, bars.columns.get_loc("close")] = 100.0
    cfg = _cfg(hold=5, entry_order_type="limit", entry_limit_bps=500.0)
    outcome = simulate_single_ticker(bars, signal_idx=3, cfg=cfg)
    assert outcome.trade is None
    assert outcome.warning and "limit order never filled" in outcome.warning


def test_moc_entry_fills_at_close():
    bars = make_bars(
        n=10,
        spikes={
            3: {"open": 100.0, "high": 100.5, "low": 99.5, "close": 100.0},
            4: {"open": 101.0, "high": 102.0, "low": 100.5, "close": 101.7},
        },
    )
    cfg = _cfg(hold=5, entry_order_type="moc")
    outcome = simulate_single_ticker(bars, signal_idx=3, cfg=cfg)
    assert outcome.trade is not None
    assert outcome.trade.entry_price == pytest.approx(101.7)
    assert outcome.trade.entry_date == bars.index[4].date()


def test_allow_reentry_false_preserves_single_trade(stub_fetcher_factory):
    bars = make_bars(n=30, seed=3, open_base=100.0, drift=0.05)
    bars.iat[5, bars.columns.get_loc("open")] = 100.0
    bars.iat[5, bars.columns.get_loc("high")] = 100.5
    bars.iat[5, bars.columns.get_loc("low")] = 80.0
    bars.iat[5, bars.columns.get_loc("close")] = 85.0
    fetcher = stub_fetcher_factory({"AAA": bars, "SPY": bars.copy()})
    cfg = _cfg(
        as_of=bars.index[3].date(),
        hold=20,
        top=1,
        entry_expr="close > 0",
        stop_loss=0.05,
        tickers=("AAA",),
        allow_reentry=False,
    )
    result = run_backtest(cfg, fetcher)
    aaa_trades = [t for t in result.trades if t.ticker == "AAA"]
    assert len(aaa_trades) == 1
    assert aaa_trades[0].exit_reason == "stop"


def test_reentry_after_stop_fires_again(stub_fetcher_factory):
    bars = make_bars(n=30, seed=3, open_base=100.0)
    bars.iat[4, bars.columns.get_loc("open")] = 100.0
    bars.iat[5, bars.columns.get_loc("open")] = 100.0
    bars.iat[5, bars.columns.get_loc("high")] = 100.5
    bars.iat[5, bars.columns.get_loc("low")] = 80.0
    bars.iat[5, bars.columns.get_loc("close")] = 85.0
    for i in range(6, 30):
        bars.iat[i, bars.columns.get_loc("open")] = 90.0
        bars.iat[i, bars.columns.get_loc("high")] = 91.0
        bars.iat[i, bars.columns.get_loc("low")] = 89.0
        bars.iat[i, bars.columns.get_loc("close")] = 90.0
    fetcher = stub_fetcher_factory({"AAA": bars, "SPY": bars.copy()})
    cfg = _cfg(
        as_of=bars.index[3].date(),
        hold=3,
        top=1,
        entry_expr="close > 0",
        stop_loss=0.05,
        tickers=("AAA",),
        allow_reentry=True,
        max_reentries=2,
    )
    result = run_backtest(cfg, fetcher)
    aaa_trades = sorted(
        (t for t in result.trades if t.ticker == "AAA"), key=lambda t: t.entry_date
    )
    assert len(aaa_trades) >= 2
    assert aaa_trades[0].exit_reason == "stop"
    assert aaa_trades[1].entry_date > aaa_trades[0].exit_date


def test_reentry_respects_max_reentries(stub_fetcher_factory):
    bars = make_bars(n=40, seed=3, open_base=100.0)
    bars.iat[4, bars.columns.get_loc("open")] = 100.0
    for stop_bar in (5, 8, 11, 14, 17):
        bars.iat[stop_bar, bars.columns.get_loc("low")] = 70.0
        bars.iat[stop_bar, bars.columns.get_loc("close")] = 72.0
    fetcher = stub_fetcher_factory({"AAA": bars, "SPY": bars.copy()})
    cfg = _cfg(
        as_of=bars.index[3].date(),
        hold=3,
        top=1,
        entry_expr="close > 0",
        stop_loss=0.05,
        tickers=("AAA",),
        allow_reentry=True,
        max_reentries=1,
    )
    result = run_backtest(cfg, fetcher)
    aaa_trades = [t for t in result.trades if t.ticker == "AAA"]
    assert len(aaa_trades) <= 2


def test_partial_exit_closes_half_at_tier_and_raises_stop_to_break_even(
    stub_fetcher_factory,
):
    bars = make_bars(n=20, seed=4, open_base=100.0)
    bars.iat[4, bars.columns.get_loc("open")] = 100.0
    bars.iat[4, bars.columns.get_loc("high")] = 101.0
    bars.iat[4, bars.columns.get_loc("low")] = 99.5
    bars.iat[4, bars.columns.get_loc("close")] = 100.0
    bars.iat[5, bars.columns.get_loc("open")] = 100.5
    bars.iat[5, bars.columns.get_loc("high")] = 106.0
    bars.iat[5, bars.columns.get_loc("low")] = 100.0
    bars.iat[5, bars.columns.get_loc("close")] = 104.0
    for i in range(6, 20):
        bars.iat[i, bars.columns.get_loc("open")] = 103.0
        bars.iat[i, bars.columns.get_loc("high")] = 103.5
        bars.iat[i, bars.columns.get_loc("low")] = 102.0
        bars.iat[i, bars.columns.get_loc("close")] = 103.0
    fetcher = stub_fetcher_factory({"AAA": bars, "SPY": bars.copy()})
    cfg = _cfg(
        as_of=bars.index[3].date(),
        hold=5,
        top=1,
        entry_expr="close > 0",
        tickers=("AAA",),
        partial_exits=((0.05, 0.5),),
    )
    result = run_backtest(cfg, fetcher)
    aaa_trades = sorted(
        (t for t in result.trades if t.ticker == "AAA"), key=lambda t: t.exit_date
    )
    assert len(aaa_trades) == 2
    partial, runner = aaa_trades
    assert partial.exit_reason == "target"
    assert partial.exit_price == pytest.approx(105.0)
    total_cost = partial.entry_cost + runner.entry_cost
    assert partial.entry_cost == pytest.approx(total_cost * 0.5, rel=1e-6)
    assert runner.entry_cost == pytest.approx(total_cost * 0.5, rel=1e-6)


def _scale_out_bars() -> pd.DataFrame:
    bars = make_bars(n=20, seed=4, open_base=100.0)
    col = bars.columns
    for i, (o, h, low, close) in {
        4: (100.0, 101.0, 99.5, 100.0),
        5: (101.0, 104.0, 100.5, 103.5),
        6: (104.0, 107.0, 103.5, 106.5),
    }.items():
        bars.iat[i, col.get_loc("open")] = o
        bars.iat[i, col.get_loc("high")] = h
        bars.iat[i, col.get_loc("low")] = low
        bars.iat[i, col.get_loc("close")] = close
    for i in range(7, 20):
        bars.iat[i, col.get_loc("open")] = 106.0
        bars.iat[i, col.get_loc("high")] = 106.5
        bars.iat[i, col.get_loc("low")] = 105.5
        bars.iat[i, col.get_loc("close")] = 106.0
    return bars


def test_partial_exit_run_reports_the_same_exposure_as_one_whole_position(
    stub_fetcher_factory,
):
    bars = _scale_out_bars()
    fetcher = stub_fetcher_factory({"AAA": bars, "SPY": bars.copy()})
    base = dict(
        as_of=bars.index[3].date(),
        hold=5,
        top=1,
        entry_expr="close > 0",
        tickers=("AAA",),
    )
    whole = run_backtest(_cfg(**base), fetcher)
    scaled = run_backtest(
        _cfg(**base, partial_exits=((0.03, 0.34), (0.06, 0.33))), fetcher
    )

    assert len(whole.trades) == 1
    assert len(scaled.trades) == 3
    assert {t.exit_reason for t in scaled.trades} == {"target", "time"}
    assert {t.open_seq for t in scaled.trades} == {1}
    assert {t.entry_date for t in scaled.trades} == {whole.trades[0].entry_date}

    assert scaled.metrics["exposure"] == pytest.approx(5 / 7)
    assert scaled.metrics["exposure"] == pytest.approx(whole.metrics["exposure"])
    assert scaled.metrics["exposure"] <= 1.0


def test_pyramiding_via_portfolio_tracks_two_concurrent_lots():
    p = Portfolio(initial_capital=100_000.0, slot_count=2)
    d1, d2, d3, d4 = (
        date(2024, 1, 2),
        date(2024, 1, 3),
        date(2024, 1, 10),
        date(2024, 1, 12),
    )
    p.assign("AAA", rank=1, signal_date=d1)
    p.open("AAA", d1, entry_price=100.0)
    p.open("AAA", d2, entry_price=110.0, raise_if_exists=False)
    trade1 = p.close("AAA", d3, exit_price=120.0, reason="target")
    trade2 = p.close("AAA", d4, exit_price=130.0, reason="target")
    assert trade1.entry_date == d1
    assert trade2.entry_date == d2
    assert trade1.pnl > 0
    assert trade2.pnl > 0


def test_legacy_open_raises_on_duplicate_when_raise_if_exists_true():
    p = Portfolio(initial_capital=100_000.0, slot_count=1)
    p.assign("AAA", rank=1, signal_date=date(2024, 1, 2))
    p.open("AAA", date(2024, 1, 2), 100.0)
    with pytest.raises(ValueError, match="Position already open"):
        p.open("AAA", date(2024, 1, 3), 105.0)


def test_split_factor_applied_to_ohlc_but_not_volume_in_normalize():
    idx = pd.date_range("2024-01-02", periods=5, freq="B")
    raw = pd.DataFrame(
        {
            "Open": [200.0, 200.0, 200.0, 200.0, 100.0],
            "High": [202.0, 202.0, 202.0, 202.0, 101.0],
            "Low": [198.0, 198.0, 198.0, 198.0, 99.0],
            "Close": [200.0, 200.0, 200.0, 200.0, 100.0],
            "Volume": [1_000_000, 1_000_000, 1_000_000, 1_000_000, 2_000_000],
            "Dividends": [0.0, 0.0, 0.0, 0.0, 0.0],
            "Stock Splits": [0.0, 0.0, 0.0, 0.0, 2.0],
        },
        index=idx,
    )
    norm = _normalize_frame(raw, source_adjustment="unadjusted")
    assert "split_factor" in norm.columns
    assert norm["split_factor"].iloc[0] == pytest.approx(2.0)
    assert norm["split_factor"].iloc[-1] == pytest.approx(1.0)
    assert norm["volume"].iloc[0] == pytest.approx(1_000_000)


def test_dividend_column_preserved_in_normalize():
    idx = pd.date_range("2024-01-02", periods=3, freq="B")
    raw = pd.DataFrame(
        {
            "Open": [100.0, 100.0, 100.0],
            "High": [101.0, 101.0, 101.0],
            "Low": [99.0, 99.0, 99.0],
            "Close": [100.0, 100.0, 100.0],
            "Volume": [1_000, 1_000, 1_000],
            "Dividends": [0.0, 0.50, 0.0],
            "Stock Splits": [0.0, 0.0, 0.0],
        },
        index=idx,
    )
    norm = _normalize_frame(raw, source_adjustment="unadjusted")
    assert "dividend" in norm.columns
    assert norm["dividend"].iloc[1] == pytest.approx(0.50)
    assert norm["dividend"].iloc[0] == pytest.approx(0.0)


def test_dividend_credits_cash_and_updates_position_income():
    p = Portfolio(initial_capital=100_000.0, slot_count=1)
    p.assign("AAA", rank=1, signal_date=date(2024, 1, 2))
    p.open("AAA", date(2024, 1, 2), entry_price=100.0)
    cash_before = p.cash()
    credited = p.credit_dividends("AAA", cash_per_share=0.50)
    pos = p.get_position("AAA")
    assert pos is not None
    assert credited == pytest.approx(pos.shares * 0.50)
    assert p.cash() == pytest.approx(cash_before + credited)
    assert pos.dividend_income == pytest.approx(credited)


def test_trade_carries_dividend_income_on_close():
    p = Portfolio(initial_capital=100_000.0, slot_count=1)
    p.assign("AAA", rank=1, signal_date=date(2024, 1, 2))
    p.open("AAA", date(2024, 1, 2), entry_price=100.0)
    p.credit_dividends("AAA", cash_per_share=0.50)
    trade = p.close("AAA", date(2024, 1, 10), exit_price=105.0, reason="time")
    assert trade.dividend_income > 0
    assert trade.dividend_income == pytest.approx(trade.shares * 0.50)


def test_credit_dividends_noop_when_no_position():
    p = Portfolio(initial_capital=100_000.0, slot_count=1)
    cash_before = p.cash()
    credited = p.credit_dividends("AAA", cash_per_share=1.0)
    assert credited == 0.0
    assert p.cash() == cash_before


def test_price_adjustment_full_skips_dividend_credit(stub_fetcher_factory):
    bars = make_bars(n=20, seed=5, open_base=100.0)
    bars["dividend"] = 0.0
    bars.iat[6, bars.columns.get_loc("dividend")] = 1.0
    fetcher = stub_fetcher_factory({"AAA": bars, "SPY": bars.copy()})
    cfg = _cfg(
        as_of=bars.index[3].date(),
        hold=5,
        top=1,
        entry_expr="close > 0",
        tickers=("AAA",),
        price_adjustment="full",
    )
    result = run_backtest(cfg, fetcher)
    assert all(t.dividend_income == 0.0 for t in result.trades if t.ticker == "AAA")


def _spy_with_2for1_split(split_bar: int = 6, n: int = 20) -> pd.DataFrame:
    spy = make_bars(n=n, seed=9, open_base=200.0)
    for col in ("open", "high", "low", "close"):
        loc = spy.columns.get_loc(col)
        spy.iloc[split_bar:, loc] = spy.iloc[split_bar:, loc] / 2.0
    factor = pd.Series(1.0, index=spy.index)
    factor.iloc[:split_bar] = 2.0
    spy["split_factor"] = factor.astype(float)
    return spy


def test_benchmark_split_adjusted_in_splits_only(stub_fetcher_factory):
    aaa = make_bars(n=20, seed=5, open_base=100.0)
    spy = _spy_with_2for1_split(split_bar=6)
    fetcher = stub_fetcher_factory({"AAA": aaa, "SPY": spy})
    cfg = _cfg(
        as_of=aaa.index[3].date(),
        hold=5,
        top=1,
        entry_expr="close > 0",
        tickers=("AAA",),
        price_adjustment="splits_only",
    )
    result = run_backtest(cfg, fetcher)
    bench = result.benchmark_curve
    assert not bench.empty
    returns = bench.pct_change().dropna()
    assert returns.min() > -0.4, f"phantom split jump in benchmark: {returns.min()}"
    assert bench.max() / bench.min() < 1.5


def test_benchmark_split_adjusted_empty_selection(stub_fetcher_factory):
    aaa = make_bars(n=20, seed=5, open_base=100.0)
    spy = _spy_with_2for1_split(split_bar=6)
    fetcher = stub_fetcher_factory({"AAA": aaa, "SPY": spy})
    cfg = _cfg(
        as_of=aaa.index[3].date(),
        hold=5,
        top=1,
        entry_expr="close < 0",
        tickers=("AAA",),
        price_adjustment="splits_only",
    )
    result = run_backtest(cfg, fetcher)
    assert not result.trades
    bench = result.benchmark_curve
    assert not bench.empty
    returns = bench.pct_change().dropna()
    assert returns.min() > -0.4, f"phantom split jump in benchmark: {returns.min()}"


def test_benchmark_split_unchanged_in_full_mode(stub_fetcher_factory):
    aaa = make_bars(n=20, seed=5, open_base=100.0)
    spy = _spy_with_2for1_split(split_bar=6)
    fetcher = stub_fetcher_factory({"AAA": aaa, "SPY": spy})
    cfg = _cfg(
        as_of=aaa.index[3].date(),
        hold=5,
        top=1,
        entry_expr="close > 0",
        tickers=("AAA",),
        price_adjustment="full",
    )
    result = run_backtest(cfg, fetcher)
    bench = result.benchmark_curve
    returns = bench.pct_change().dropna()
    assert returns.min() < -0.4


def test_rolling_benchmark_split_adjusted_in_splits_only(stub_fetcher_factory):
    from screener.backtester.rolling_simulation import run_rolling_backtest

    aaa = make_bars(n=20, seed=5, open_base=100.0)
    spy = _spy_with_2for1_split(split_bar=6, n=20)
    fetcher = stub_fetcher_factory({"AAA": aaa, "SPY": spy})
    cfg = _cfg(
        as_of=aaa.index[-1].date(),
        hold=5,
        top=1,
        entry_expr="close > 0",
        tickers=("AAA",),
        price_adjustment="splits_only",
    )
    result = run_rolling_backtest(
        cfg,
        fetcher,
        start_date=aaa.index[0].date(),
        end_date=aaa.index[-1].date(),
    )
    bench = result.benchmark_curve
    assert not bench.empty
    returns = bench.pct_change().dropna()
    assert returns.min() > -0.4, f"phantom split jump in benchmark: {returns.min()}"
    assert bench.max() / bench.min() < 1.5


def test_price_adjustment_splits_only_credits_dividend(stub_fetcher_factory):
    bars = make_bars(n=20, seed=5, open_base=100.0)
    bars["dividend"] = 0.0
    bars.iat[6, bars.columns.get_loc("dividend")] = 1.0
    fetcher = stub_fetcher_factory({"AAA": bars, "SPY": bars.copy()})
    cfg = _cfg(
        as_of=bars.index[3].date(),
        hold=5,
        top=1,
        entry_expr="close > 0",
        tickers=("AAA",),
        price_adjustment="splits_only",
    )
    result = run_backtest(cfg, fetcher)
    aaa_trades = [t for t in result.trades if t.ticker == "AAA"]
    assert aaa_trades
    assert any(t.dividend_income > 0 for t in aaa_trades)
