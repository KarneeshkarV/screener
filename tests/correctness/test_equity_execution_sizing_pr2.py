from __future__ import annotations

from collections import deque
from datetime import date
from typing import Any

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from screener.backtester import run_backtest, run_rolling_backtest
from screener.backtester.book import fill_pending_entries, open_book
from screener.backtester.core import PendingEntryOrder, _RunCaches
from screener.backtester.fills import FillModel
from screener.backtester.historical import (
    _ReserveRotationSource,
    _rolling_only_gate_warnings,
)
from screener.backtester.models import BacktestConfig
from screener.backtester.pine import parse
from screener.backtester.portfolio import Portfolio
from screener.backtester.sizing import entry_budget_for
from screener.backtester.slippage import (
    CompositeSlippage,
    EstimatedHalfSpreadSlippage,
    VolumeImpactSlippage,
)
from screener.backtester.workflow import BacktestRequest, resolve_backtest_run
from tests.conftest import StubPriceFetcher


def _bars(
    n: int = 10,
    *,
    start: str = "2024-01-01",
    price: float = 100.0,
    volume: float = 10_000.0,
) -> pd.DataFrame:
    idx = pd.bdate_range(start, periods=n)
    return pd.DataFrame(
        {
            "open": np.full(n, price, dtype=float),
            "high": np.full(n, price + 1.0, dtype=float),
            "low": np.full(n, price - 1.0, dtype=float),
            "close": np.full(n, price, dtype=float),
            "volume": np.full(n, volume, dtype=float),
        },
        index=idx,
    )


def _cfg(**overrides: Any) -> BacktestConfig:
    values: dict[str, Any] = dict(
        market="us",
        as_of=date(2024, 1, 1),
        benchmark="SPY",
        tickers=("AAA",),
        entry_expr="close > 0",
        exit_expr=None,
        hold=5,
        stop_loss=None,
        take_profit=None,
        trailing_stop=None,
        slippage_bps=0.0,
        commission_bps=0.0,
        top=1,
        initial_capital=10_000.0,
        min_price=0.0,
        min_avg_dollar_volume=0.0,
        price_adjustment="none",
    )
    values.update(overrides)
    return BacktestConfig(**values)


def _run_engine(engine: str, frames: dict[str, pd.DataFrame], **overrides: Any):
    cfg = _cfg(tickers=tuple(frames), **overrides)
    max_len = max(len(frame) for frame in frames.values())
    bench_start = min(frame.index[0] for frame in frames.values())
    benchmark = _bars(max_len, start=bench_start.strftime("%Y-%m-%d"))
    symbols = {
        (
            ticker.removeprefix("NSE:") + ".NS" if cfg.market == "india" else ticker
        ): frame
        for ticker, frame in frames.items()
    }
    fetcher = StubPriceFetcher({**symbols, "SPY": benchmark, "^NSEI": benchmark})
    if engine == "historical":
        return run_backtest(cfg, fetcher)
    return run_rolling_backtest(
        cfg, fetcher, start_date=cfg.as_of, end_date=benchmark.index[-1].date()
    )


@pytest.mark.parametrize("engine", ["historical", "rolling"])
@pytest.mark.parametrize("limit_fill_mode", ["trade_through", "touch"])
def test_opening_fill_size_is_independent_of_other_stocks_intraday_low(
    engine: str, limit_fill_mode: str
) -> None:
    def _run_with_c_low(c_low: float):
        a = _bars(6, volume=30_000.0)
        a.iloc[1, a.columns.get_loc("open")] = 95.0
        a.iloc[1, a.columns.get_loc("low")] = 94.0
        a.iloc[2:, a.columns.get_loc("open")] = 400.0
        a.iloc[2:, a.columns.get_loc("high")] = 401.0
        a.iloc[2:, a.columns.get_loc("low")] = 399.0
        a.iloc[2:, a.columns.get_loc("close")] = 400.0

        b = _bars(6, volume=20_000.0)
        b.iloc[1:3, b.columns.get_loc("open")] = 150.0
        b.iloc[1:3, b.columns.get_loc("high")] = 151.0
        b.iloc[1:3, b.columns.get_loc("low")] = 149.0
        b.iloc[1:3, b.columns.get_loc("close")] = 150.0
        b.iloc[3, b.columns.get_loc("open")] = 95.0
        b.iloc[3, b.columns.get_loc("low")] = 94.0

        c = _bars(6, volume=10_000.0)
        c.iloc[1:3, c.columns.get_loc("open")] = 150.0
        c.iloc[1:3, c.columns.get_loc("high")] = 151.0
        c.iloc[1:3, c.columns.get_loc("low")] = 149.0
        c.iloc[1:3, c.columns.get_loc("close")] = 150.0
        c.iloc[3, c.columns.get_loc("open")] = 102.0
        c.iloc[3, c.columns.get_loc("high")] = 103.0
        c.iloc[3, c.columns.get_loc("low")] = c_low
        c.iloc[3, c.columns.get_loc("close")] = 101.0

        return _run_engine(
            engine,
            {"AAA": a, "BBB": b, "CCC": c},
            top=3,
            initial_capital=30_000.0,
            hold=20,
            entry_order_type="limit",
            entry_limit_bps=100.0,
            entry_limit_ttl_bars=None,
            limit_fill_mode=limit_fill_mode,
            sizing_rule="reinvested_equal_slot",
        )

    res_triggered = _run_with_c_low(95.0)
    res_untouched = _run_with_c_low(101.0)

    b_triggered = next(t for t in res_triggered.trades if t.ticker == "BBB")
    b_untouched = next(t for t in res_untouched.trades if t.ticker == "BBB")
    assert b_triggered.entry_cost == pytest.approx(20_000.0)
    assert b_untouched.entry_cost == pytest.approx(20_000.0)
    assert b_triggered.shares == pytest.approx(b_untouched.shares)
    assert not any(t.ticker == "CCC" for t in res_triggered.trades)


def test_trade_through_open_equal_limit_stays_in_intraday_phase() -> None:
    idx = pd.bdate_range("2024-01-01", periods=4)

    def _run_with_c_low(c_low: float) -> float:
        a = _bars(4)
        a.iloc[1, a.columns.get_loc("open")] = 95.0
        a.iloc[1, a.columns.get_loc("low")] = 95.0
        c = _bars(4)
        c.iloc[1, c.columns.get_loc("open")] = 99.0
        c.iloc[1, c.columns.get_loc("low")] = c_low

        cfg = _cfg(
            tickers=("AAA", "CCC"),
            top=2,
            initial_capital=20_000.0,
            entry_order_type="limit",
            entry_limit_bps=100.0,
            limit_fill_mode="trade_through",
            sizing_rule="reinvested_equal_slot",
        )
        book = open_book(cfg)
        book.portfolio.assign("HOLD", 1, idx[0].date())
        book.portfolio.open("HOLD", idx[0].date(), 100.0, budget=10_000.0)
        hold_frame = _bars(4, price=400.0)
        pending = {
            0: PendingEntryOrder("AAA", 0, 1, idx[0].date()),
            1: PendingEntryOrder("CCC", 0, 2, idx[0].date()),
        }
        fill_pending_entries(
            day=idx[1],
            at_close=False,
            pending_orders=pending,
            bars_by_ticker={"AAA": a, "CCC": c, "HOLD": hold_frame},
            cfg=cfg,
            portfolio=book.portfolio,
            slot_states=book.slot_states,
            slot_bars=book.slot_bars,
            fill_model=book.fill_model,
            caches=_RunCaches(),
            exit_ast=None,
            warnings=[],
        )
        pos = book.portfolio.get_position("AAA")
        assert pos is not None
        return pos.slot_capital

    assert _run_with_c_low(98.0) == pytest.approx(_run_with_c_low(99.0))


def test_limit_order_ttl_expires_after_configured_bars() -> None:
    frame = _bars(8)
    frame.iloc[1, frame.columns.get_loc("low")] = 99.5
    frame.iloc[2, frame.columns.get_loc("low")] = 99.5
    frame.iloc[3, frame.columns.get_loc("low")] = 90.0

    for ttl, expected_filled in [(1, False), (2, False), (3, True), (None, True)]:
        cfg = _cfg(
            entry_order_type="limit",
            entry_limit_bps=500.0,
            entry_limit_ttl_bars=ttl,
        )
        quote = FillModel(cfg).resolve_entry_quote(frame, signal_idx=0)
        assert (quote.entry_idx is not None) is expected_filled

        res = _run_engine(
            "historical",
            {"AAA": frame},
            entry_order_type="limit",
            entry_limit_bps=500.0,
            entry_limit_ttl_bars=ttl,
        )
        assert bool(res.trades) is expected_filled
        if expected_filled:
            assert res.trades[0].entry_date == frame.index[3].date()


def test_limit_fill_mode_trade_through_vs_touch_and_gap_slippage() -> None:
    exact_touch = _bars(4)
    exact_touch.iloc[1, exact_touch.columns.get_loc("open")] = 100.0
    exact_touch.iloc[1, exact_touch.columns.get_loc("low")] = 99.0

    tt_cfg = _cfg(
        entry_order_type="limit",
        entry_limit_bps=100.0,
        limit_fill_mode="trade_through",
        slippage_bps=50.0,
    )
    touch_cfg = tt_cfg.validated_update({"limit_fill_mode": "touch"})

    assert FillModel(tt_cfg).resolve_entry_quote(exact_touch, 0).entry_idx is None
    touch_quote = FillModel(touch_cfg).resolve_entry_quote(exact_touch, 0)
    assert touch_quote.entry_idx == 1
    assert touch_quote.entry_fill == pytest.approx(99.0)

    traded_through = exact_touch.copy()
    traded_through.iloc[1, traded_through.columns.get_loc("low")] = 98.99
    tt_quote = FillModel(tt_cfg).resolve_entry_quote(traded_through, 0)
    assert tt_quote.entry_idx == 1
    assert tt_quote.entry_fill == pytest.approx(99.0)

    gap_down = exact_touch.copy()
    gap_down.iloc[1, gap_down.columns.get_loc("open")] = 95.0
    gap_down.iloc[1, gap_down.columns.get_loc("low")] = 95.0
    gap_quote = FillModel(tt_cfg).resolve_entry_quote(gap_down, 0)
    assert gap_quote.entry_idx == 1
    assert gap_quote.entry_ref == pytest.approx(95.0)
    assert gap_quote.entry_fill == pytest.approx(95.0 * 1.005)


def test_delayed_resting_limit_uses_entry_minus_one_liquidity_and_sizing() -> None:
    n = 30
    idx = pd.bdate_range("2024-01-01", periods=n)
    close = np.full(n, 100.0)
    open_ = np.full(n, 100.0)
    high = np.full(n, 101.0)
    low = np.full(n, 99.0)
    vol = np.full(n, 1_000_000.0)

    for i in range(16, 20):
        close[i] = 100.0 + (4.0 if i % 2 == 0 else -4.0)
        open_[i] = 100.0
        high[i] = 115.0
        low[i] = 96.0
        vol[i] = 5_000.0

    open_[20] = 90.0
    low[20] = 89.0
    high[20] = 92.0
    close[20] = 91.0

    frame = pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": vol},
        index=idx,
    )

    slip = CompositeSlippage(
        models=(VolumeImpactSlippage(k=0.5), EstimatedHalfSpreadSlippage())
    )
    cfg = _cfg(
        as_of=idx[15].date(),
        hold=5,
        initial_capital=100_000.0,
        entry_order_type="limit",
        entry_limit_bps=500.0,
        entry_limit_ttl_bars=None,
        sizing_rule="atr_risk",
        sizing_risk_pct=0.01,
        sizing_atr_window=5,
        sizing_atr_multiple=2.0,
        slippage_model=slip,
        spread_proxy=True,
    )
    book = open_book(cfg)
    pending = {0: PendingEntryOrder("AAA", 15, 1, idx[15].date())}
    fill_pending_entries(
        day=idx[20],
        at_close=False,
        pending_orders=pending,
        bars_by_ticker={"AAA": frame},
        cfg=cfg,
        portfolio=book.portfolio,
        slot_states=book.slot_states,
        slot_bars=book.slot_bars,
        fill_model=book.fill_model,
        caches=_RunCaches(),
        exit_ast=None,
        warnings=[],
    )
    state = book.slot_states[0]
    assert state is not None
    pos = book.portfolio.get_position("AAA")
    assert pos is not None

    stale_budget = entry_budget_for(cfg, Portfolio(100_000.0, 1), frame, 15)
    fresh_budget = entry_budget_for(cfg, Portfolio(100_000.0, 1), frame, 19)
    assert fresh_budget < stale_budget
    assert pos.slot_capital == pytest.approx(fresh_budget, rel=1e-6)
    assert state.adv_shares < 1_000_000.0
    assert state.sigma_daily > 0.0


def test_zero_volume_bar_rejects_entries_and_defers_exits() -> None:
    frame = _bars(8)
    frame.iloc[1, frame.columns.get_loc("volume")] = 0.0
    res_moo = _run_engine("historical", {"AAA": frame}, entry_order_type="moo")
    assert res_moo.trades == []
    assert any("zero-volume entry bar" in w for w in res_moo.warnings)

    nan_vol = _bars(6)
    nan_vol.iloc[1, nan_vol.columns.get_loc("volume")] = np.nan
    assert FillModel(_cfg()).resolve_entry_quote(nan_vol, 0).entry_idx == 1

    no_vol = _bars(6).drop(columns=["volume"])
    assert FillModel(_cfg()).resolve_entry_quote(no_vol, 0).entry_idx == 1

    exit_frame = _bars(8)
    exit_frame["exit_sig"] = [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    exit_frame.iloc[2, exit_frame.columns.get_loc("low")] = 50.0
    exit_frame.iloc[2, exit_frame.columns.get_loc("volume")] = 0.0
    res_defer = _run_engine(
        "historical",
        {"AAA": exit_frame},
        stop_loss=0.05,
        exit_expr="exit_sig > 0",
        hold=10,
    )
    assert len(res_defer.trades) == 1
    assert res_defer.trades[0].exit_date == exit_frame.index[3].date()
    assert res_defer.trades[0].exit_reason == "exit_expr"

    forced_eod = _bars(3)
    forced_eod.iloc[2, forced_eod.columns.get_loc("volume")] = 0.0
    res_eod = _run_engine("historical", {"AAA": forced_eod}, hold=10)
    assert len(res_eod.trades) == 1
    assert res_eod.trades[0].exit_reason == "eod"


def test_max_volume_participation_caps_shares_and_validates() -> None:
    frame = _bars(6, price=100.0, volume=50.0)
    # Spike volume on the fill bar (idx 1) to prove MOO uses causal trailing ADV (50), not bar 1 (5000).
    frame.iloc[1, frame.columns.get_loc("volume")] = 5000.0
    res_us = _run_engine(
        "historical",
        {"AAA": frame},
        initial_capital=10_000.0,
        max_volume_participation=0.10,
    )
    assert len(res_us.trades) == 1
    assert res_us.trades[0].shares == pytest.approx(5.0)
    assert res_us.trades[0].entry_cost == pytest.approx(500.0)

    # MOC may use fill-bar volume (5000 * 0.10 = 500 cap, budget allows 100 shares).
    res_moc = _run_engine(
        "historical",
        {"AAA": frame},
        initial_capital=10_000.0,
        entry_order_type="moc",
        max_volume_participation=0.10,
    )
    assert len(res_moc.trades) == 1
    assert res_moc.trades[0].shares == pytest.approx(100.0)

    india_frame = _bars(6, price=100.0, volume=55.0)
    res_india = _run_engine(
        "historical",
        {"NSE:AAA": india_frame},
        market="india",
        benchmark="^NSEI",
        initial_capital=10_000.0,
        max_volume_participation=0.10,
    )
    assert len(res_india.trades) == 1
    assert res_india.trades[0].shares == pytest.approx(5.0)

    tiny_india = _bars(6, price=100.0, volume=5.0)
    res_tiny = _run_engine(
        "historical",
        {"NSE:AAA": tiny_india},
        market="india",
        benchmark="^NSEI",
        initial_capital=10_000.0,
        max_volume_participation=0.10,
    )
    assert res_tiny.trades == []
    assert any(
        "volume participation cap allows 0 shares" in w for w in res_tiny.warnings
    )

    # Known zero trailing ADV must enforce a zero-share cap, not disable it.
    zero_adv_bars = _bars(22, price=100.0, volume=0.0)
    zero_adv_bars.iloc[21, zero_adv_bars.columns.get_loc("volume")] = 1_000.0
    for engine in ("historical", "rolling"):
        res_zero_adv = _run_engine(
            engine,
            {"AAA": zero_adv_bars},
            as_of=zero_adv_bars.index[20].date(),
            initial_capital=10_000.0,
            max_volume_participation=0.10,
        )
        assert res_zero_adv.trades == []
        assert any(
            "volume participation cap allows 0 shares" in w
            for w in res_zero_adv.warnings
        )

    no_vol = frame.drop(columns=["volume"])
    quote = FillModel(_cfg(max_volume_participation=0.10)).resolve_entry_quote(
        no_vol, 0, budget=10_000.0, adv_shares=40.0
    )
    assert quote.shares == pytest.approx(4.0)

    for bad in (0.0, -0.1, 1.1, float("nan"), float("inf")):
        with pytest.raises(ValidationError):
            _cfg(max_volume_participation=bad)


def test_block_circuit_lock_buys_rejects_flat_upper_circuit_bars() -> None:
    locked = _bars(6, price=100.0)
    locked.iloc[1, locked.columns.get_loc("open")] = 105.0
    locked.iloc[1, locked.columns.get_loc("high")] = 105.0
    locked.iloc[1, locked.columns.get_loc("low")] = 105.0
    locked.iloc[1, locked.columns.get_loc("close")] = 105.0

    blocked = _run_engine(
        "historical",
        {"NSE:AAA": locked},
        market="india",
        benchmark="^NSEI",
        block_circuit_lock_buys=True,
    )
    assert blocked.trades == []
    assert any("upper-circuit locked entry bar" in w for w in blocked.warnings)

    locked_2pct = _bars(6, price=100.0)
    locked_2pct.iloc[1, :4] = 102.0
    blocked_2pct = _run_engine(
        "historical",
        {"NSE:AAA": locked_2pct},
        market="india",
        benchmark="^NSEI",
        block_circuit_lock_buys=True,
    )
    assert blocked_2pct.trades == []

    # US market is not subject to India upper-circuit band blocking.
    us_allowed = _run_engine(
        "historical", {"AAA": locked}, market="us", block_circuit_lock_buys=True
    )
    assert len(us_allowed.trades) == 1

    allowed = _run_engine(
        "historical",
        {"NSE:AAA": locked},
        market="india",
        benchmark="^NSEI",
        block_circuit_lock_buys=False,
    )
    assert len(allowed.trades) == 1

    not_flat = locked.copy()
    not_flat.iloc[1, not_flat.columns.get_loc("low")] = 104.0
    assert (
        len(
            _run_engine(
                "historical",
                {"NSE:AAA": not_flat},
                market="india",
                benchmark="^NSEI",
                block_circuit_lock_buys=True,
            ).trades
        )
        == 1
    )

    below_threshold = _bars(6, price=100.0)
    below_threshold.iloc[1, :4] = 101.0
    assert (
        len(
            _run_engine(
                "historical",
                {"NSE:AAA": below_threshold},
                market="india",
                benchmark="^NSEI",
                block_circuit_lock_buys=True,
            ).trades
        )
        == 1
    )


def test_volume_impact_zero_adv_penalty_scales_and_caps_at_one() -> None:
    model = VolumeImpactSlippage(k=0.1)
    small = model.adverse_fraction("buy", shares=100.0, adv=0.0, sigma_daily=0.02)
    large = model.adverse_fraction("buy", shares=5_000.0, adv=0.0, sigma_daily=0.02)
    assert small == pytest.approx(0.002)
    assert large == pytest.approx(0.002)
    capped = VolumeImpactSlippage(k=50.0).adverse_fraction(
        "buy", shares=10.0, adv=0.0, sigma_daily=0.05
    )
    assert capped == pytest.approx(1.0)
    assert (
        VolumeImpactSlippage(k=0.0).adverse_fraction(
            "buy", shares=100.0, adv=0.0, sigma_daily=0.02
        )
        == 0.0
    )


@pytest.mark.parametrize("engine", ["historical", "rolling"])
def test_fixed_fraction_allows_slot_growth_and_respects_max_position_pct(
    engine: str,
) -> None:
    frame = _bars(8, price=100.0)
    res_uncapped = _run_engine(
        engine,
        {"AAA": frame},
        top=5,
        initial_capital=100_000.0,
        sizing_rule="fixed_fraction",
        sizing_position_pct=0.30,
        compounding=False,
    )
    assert res_uncapped.trades[0].entry_cost == pytest.approx(30_000.0)

    res_capped = _run_engine(
        engine,
        {"AAA": frame},
        top=5,
        initial_capital=100_000.0,
        sizing_rule="fixed_fraction",
        sizing_position_pct=0.30,
        max_position_pct=0.25,
        compounding=False,
    )
    assert res_capped.trades[0].entry_cost == pytest.approx(25_000.0)

    for bad in (0.0, -0.2, 1.5, float("nan")):
        with pytest.raises(ValidationError):
            _cfg(max_position_pct=bad)


def test_compounding_risk_rules_drawdown_guard_preserves_adr_0004() -> None:
    bars = _bars(30, price=100.0)
    cfg = _cfg(
        sizing_rule="fixed_fraction",
        top=4,
        initial_capital=100_000.0,
        sizing_position_pct=0.20,
        compounding=True,
    )
    portfolio = Portfolio(100_000.0, 4, compounding=True)
    portfolio.assign("OPEN", 1, bars.index[0].date())
    portfolio.open(
        "OPEN", bars.index[0].date(), 100.0, budget=50_000.0, allow_slot_growth=True
    )

    gain_budget = entry_budget_for(cfg, portfolio, bars, 20, current_equity=140_000.0)
    assert gain_budget == pytest.approx(20_000.0)

    drawdown_budget = entry_budget_for(
        cfg, portfolio, bars, 20, current_equity=70_000.0
    )
    assert drawdown_budget == pytest.approx(14_000.0)

    frozen_portfolio = Portfolio(100_000.0, 4, compounding=False)
    frozen_cfg = cfg.validated_update({"compounding": False})
    frozen_budget = entry_budget_for(
        frozen_cfg, frozen_portfolio, bars, 20, current_equity=70_000.0
    )
    assert frozen_budget == pytest.approx(20_000.0)


@pytest.mark.parametrize("engine", ["historical", "rolling"])
def test_missing_risk_input_skips_entry_with_warning(engine: str) -> None:
    flat = _bars(25, price=100.0)
    res = _run_engine(
        engine,
        {"AAA": flat},
        as_of=flat.index[20].date(),
        sizing_rule="inverse_vol",
        sizing_vol_window=10,
    )
    assert res.trades == []
    assert any("inverse_vol" in w and "risk input" in w for w in res.warnings)


@pytest.mark.parametrize("engine", ["historical", "rolling"])
def test_delisted_exit_uses_observation_day_haircut_and_syncs_equity(
    engine: str,
) -> None:
    short = _bars(4, price=100.0, volume=20_000.0)
    short.iloc[3, short.columns.get_loc("close")] = 80.0
    alive = _bars(8, price=100.0, volume=10_000.0)

    res = _run_engine(
        engine,
        {"SHORT": short, "ALIVE": alive},
        top=1,
        hold=20,
        reinvest=True,
        reserve_multiple=2,
        delisting_haircut=0.25,
    )
    short_trade = next(t for t in res.trades if t.ticker == "SHORT")
    assert short_trade.exit_reason == "delisted"
    assert short_trade.exit_date == alive.index[4].date()
    assert short_trade.exit_price == pytest.approx(80.0 * 0.75)
    assert res.metrics["delisted_exits"] == 1
    assert any(
        "SHORT: history ended" in w and "25.00% haircut" in w for w in res.warnings
    )
    assert res.metrics["final_equity"] == pytest.approx(
        10_000.0 + sum(t.pnl for t in res.trades)
    )

    # A 1-day tail lag at the end of the run closes neutrally as eod with no haircut.
    lagged = _bars(7, price=100.0, volume=20_000.0)
    res_lag = _run_engine(
        engine,
        {"LAGGED": lagged, "ALIVE": alive},
        top=1,
        hold=20,
        delisting_haircut=0.25,
    )
    lag_trade = next(t for t in res_lag.trades if t.ticker == "LAGGED")
    assert lag_trade.exit_reason == "eod"
    assert lag_trade.exit_price == pytest.approx(100.0)
    assert res_lag.metrics["delisted_exits"] == 0

    for bad in (-0.1, 1.1, float("nan")):
        with pytest.raises(ValidationError):
            _cfg(delisting_haircut=bad)


def test_intraday_missing_tail_bars_in_final_session_are_not_marked_delisted() -> None:
    idx_alive = pd.DatetimeIndex(
        [
            "2024-01-02 09:30",
            "2024-01-02 10:30",
            "2024-01-02 11:30",
            "2024-01-02 12:30",
            "2024-01-02 13:30",
            "2024-01-02 14:30",
            "2024-01-02 15:30",
        ]
    )
    alive = pd.DataFrame(
        {
            "open": 100.0,
            "high": 101.0,
            "low": 99.0,
            "close": 100.0,
            "volume": 10_000.0,
        },
        index=idx_alive,
    )
    # Missing the last 4 hourly bars of the same session -> must close as neutral eod.
    sparse = alive.iloc[:3].copy()
    sparse["volume"] = 20_000.0
    cfg = _cfg(
        as_of=idx_alive[0].to_pydatetime(),
        interval="1h",
        tickers=("SPARSE", "ALIVE"),
        top=1,
        hold=20,
        delisting_haircut=0.5,
    )
    res = run_backtest(
        cfg, StubPriceFetcher({"SPARSE": sparse, "ALIVE": alive, "SPY": alive})
    )
    sparse_trade = next(t for t in res.trades if t.ticker == "SPARSE")
    assert sparse_trade.exit_reason == "eod"
    assert sparse_trade.exit_price == pytest.approx(100.0)
    assert res.metrics["delisted_exits"] == 0

    # Partial session (Jan 2 11:30) plus two later missing sessions (Jan 3, Jan 4)
    # is only 2 missing sessions (< 3), so both engines must close neutrally as eod.
    idx_3d = pd.DatetimeIndex(
        [
            "2024-01-02 09:30",
            "2024-01-02 10:30",
            "2024-01-02 11:30",
            "2024-01-02 12:30",
            "2024-01-03 09:30",
            "2024-01-04 09:30",
        ]
    )
    alive_3d = pd.DataFrame(
        {
            "open": 100.0,
            "high": 101.0,
            "low": 99.0,
            "close": 100.0,
            "volume": 10_000.0,
        },
        index=idx_3d,
    )
    sparse_3d = alive_3d.iloc[:3].copy()
    sparse_3d["volume"] = 20_000.0
    cfg_3d = _cfg(
        as_of=idx_3d[0].to_pydatetime(),
        interval="1h",
        tickers=("SPARSE", "ALIVE"),
        top=1,
        hold=20,
        delisting_haircut=0.5,
    )
    fetcher_3d = StubPriceFetcher(
        {"SPARSE": sparse_3d, "ALIVE": alive_3d, "SPY": alive_3d}
    )
    for res_3d in (
        run_backtest(cfg_3d, fetcher_3d),
        run_rolling_backtest(
            cfg_3d,
            fetcher_3d,
            start_date=idx_3d[0].date(),
            end_date=idx_3d[-1].date(),
        ),
    ):
        t = next(tr for tr in res_3d.trades if tr.ticker == "SPARSE")
        assert t.exit_reason == "eod"
        assert t.exit_price == pytest.approx(100.0)
        assert res_3d.metrics["delisted_exits"] == 0


def test_historical_reentry_runs_in_after_exits_with_causal_marks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import screener.backtester.historical as hist_mod

    idx = pd.bdate_range("2024-01-01", periods=6)
    frame = _bars(6, price=100.0)
    calls: list[tuple[pd.Timestamp, bool]] = []
    real_marked = hist_mod.marked_portfolio_equity

    def spy_marked(portfolio, bars_by_ticker, as_of, *, inclusive=True):
        calls.append((pd.Timestamp(as_of), inclusive))
        return real_marked(portfolio, bars_by_ticker, as_of, inclusive=inclusive)

    monkeypatch.setattr(hist_mod, "marked_portfolio_equity", spy_marked)

    cfg = _cfg(
        tickers=("AAA",),
        sizing_rule="reinvested_equal_slot",
        allow_reentry=True,
        max_reentries=1,
        reinvest=False,
        entry_order_type="moo",
    )
    portfolio = Portfolio(10_000.0, 1)
    source = _ReserveRotationSource(
        portfolio=portfolio,
        cfg=cfg,
        entry_ast=parse("close > 0"),
        exit_ast=None,
        lookback=0,
        fill_model=FillModel(cfg),
        bars_by_tv={"AAA": frame},
        slot_states={0: None},
        slot_bars={0: frame},
        reentries_left={0: 1},
        pending_reentry={0: "AAA"},
        pending_entry_orders={},
        reserve_queue=deque(),
        taken={"AAA"},
        warnings=[],
        caches=_RunCaches(),
        last_day=idx[-1],
    )

    source.before_exits(idx[2])
    assert 0 not in source.pending_entry_orders
    assert calls == []

    source.after_exits(idx[2], [])
    assert 0 in source.pending_entry_orders
    assert source.pending_entry_orders[0].signal_date == idx[2].date()
    assert calls == [(idx[2], True)]


def test_cli_exposes_and_forwards_pr2_execution_and_sizing_options() -> None:
    from click.testing import CliRunner

    from screener.backtester.workflow import BacktestRequest, _build_config
    from screener.cli import cli

    for cmd in ("backtest-historical", "backtest-rolling"):
        res = CliRunner().invoke(cli, [cmd, "--help"])
        assert res.exit_code == 0, res.output
        for flag in (
            "--entry-limit-ttl",
            "--limit-fill-mode",
            "--max-volume-participation",
            "--block-circuit-lock-buys",
            "--delisting-haircut",
            "--max-position-pct",
        ):
            assert flag in res.output

    req = BacktestRequest(
        mode="rolling",
        context_obj=None,
        market="india",
        hold=10,
        top=3,
        entry_expr="close > 0",
        exit_expr=None,
        strategy_name=None,
        stop_loss=None,
        take_profit=None,
        trailing_stop=None,
        slippage_bps=0.0,
        commission_bps=0.0,
        cost_model="flat",
        initial_capital=100_000.0,
        benchmark="^NSEI",
        tickers="AAA",
        universe_file=None,
        max_universe=0,
        min_price=None,
        min_avg_dollar_volume=None,
        adv_window=20,
        slippage_model="fixed",
        half_spread_bps=0.0,
        vol_impact_k=0.1,
        no_gap_fills=False,
        entry_order="limit",
        entry_limit_bps=50.0,
        partial_exit_args=(),
        price_adjustment="full",
        interval="1d",
        output_csv=False,
        report_path=None,
        open_report=False,
        sizing_rule="fixed_fraction",
        compounding=True,
        sizing_risk_pct=0.01,
        sizing_position_pct=0.30,
        sizing_atr_window=14,
        sizing_atr_multiple=2.0,
        sizing_vol_window=20,
        intraday_only=False,
        entry_limit_ttl_bars=0,
        limit_fill_mode="touch",
        max_volume_participation=0.05,
        block_circuit_lock_buys=True,
        delisting_haircut=0.15,
        max_position_pct=0.25,
    )
    cfg = _build_config(
        req,
        market="india",
        benchmark="^NSEI",
        as_of=date(2024, 6, 1),
        tickers=("AAA",),
        min_price=None,
        min_avg_dollar_volume=None,
        entry_expr="close > 0",
        exit_expr=None,
        slippage_model=None,
        partial_exits=(),
    )
    assert cfg.entry_limit_ttl_bars is None
    assert cfg.limit_fill_mode == "touch"
    assert cfg.max_volume_participation == pytest.approx(0.05)
    assert cfg.block_circuit_lock_buys is True
    assert cfg.delisting_haircut == pytest.approx(0.15)
    assert cfg.max_position_pct == pytest.approx(0.25)


def test_historical_warns_about_fundamentals_provider() -> None:
    (warning,) = _rolling_only_gate_warnings(_cfg(fundamentals_provider="fmp"))
    assert "fundamentals_provider" in warning


def test_workflow_forwards_refresh_to_fundamental_and_historical_fetchers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import screener.backtester.workflow as wf

    seen_fund: list[bool] = []
    seen_price: list[bool] = []

    def fake_fund(*args: Any, **kwargs: Any) -> Any:
        seen_fund.append(bool(kwargs.get("refresh")))
        return object()

    def fake_price(*args: Any, **kwargs: Any) -> Any:
        seen_price.append(bool(kwargs.get("refresh")))
        return object()

    monkeypatch.setattr(wf, "build_fundamental_fetcher", fake_fund)
    monkeypatch.setattr(wf, "build_backtest_fetcher", fake_price)

    base = dict(
        context_obj=None,
        market="us",
        hold=5,
        top=5,
        entry_expr="close > 0",
        exit_expr=None,
        strategy_name=None,
        stop_loss=None,
        take_profit=None,
        trailing_stop=None,
        slippage_bps=0.0,
        commission_bps=0.0,
        cost_model="flat",
        initial_capital=10_000.0,
        benchmark="SPY",
        tickers="AAA",
        universe_file=None,
        max_universe=10,
        min_price=0.0,
        min_avg_dollar_volume=0.0,
        adv_window=20,
        slippage_model="fixed",
        half_spread_bps=0.0,
        vol_impact_k=0.1,
        no_gap_fills=False,
        entry_order="moo",
        entry_limit_bps=None,
        partial_exit_args=(),
        price_adjustment="full",
        interval="1d",
        output_csv=False,
        report_path=None,
        open_report=False,
        sizing_rule="equal_slot",
        compounding=True,
        sizing_risk_pct=0.01,
        sizing_position_pct=0.10,
        sizing_atr_window=14,
        sizing_atr_multiple=2.0,
        sizing_vol_window=20,
        intraday_only=False,
        refresh=True,
    )

    resolve_backtest_run(
        BacktestRequest(
            mode="rolling",
            fundamentals_provider="fmp",
            **base,
        )
    )
    resolve_backtest_run(
        BacktestRequest(
            mode="historical",
            as_of=date(2024, 1, 2),
            **base,
        )
    )

    assert seen_fund == [True]
    assert seen_price == [True, True]
