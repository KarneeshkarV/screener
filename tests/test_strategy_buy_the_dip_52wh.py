"""Tests for near_52wh, buy_the_dip_52wh, and India 52W-high study helpers."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from screener.strategies.plugins.buy_the_dip_52wh import (
    WINDOW_52W,
    closeness_to_52w_high,
)
from screener.strategies.spec import (
    ExpressionStrategySpec,
    PrepareCtx,
    discover_plugins,
    resolve_strategy_spec,
)
from scripts.run_india_buy_the_dip_study import (
    apply_ema200_bond_overlay,
    assign_liquidity_tier,
    calendar_year_returns,
    ema200_below_signal,
    summarize_monthly_series,
)


def _make_bars(closes: list[float], *, volume: float = 10_000.0) -> pd.DataFrame:
    idx = pd.bdate_range("2022-01-03", periods=len(closes))
    arr = np.asarray(closes, dtype=float)
    return pd.DataFrame(
        {
            "open": arr,
            "high": arr * 1.01,
            "low": arr * 0.99,
            "close": arr,
            "volume": np.full(len(closes), volume, dtype=float),
        },
        index=idx,
    )


def test_strategies_register_and_declare_lookback() -> None:
    discover_plugins()
    for name in ("near_52wh", "buy_the_dip_52wh"):
        spec = resolve_strategy_spec(name)
        assert isinstance(spec, ExpressionStrategySpec)
        assert spec.entry == "near_52w_high > 0"
        assert spec.exit is None
        assert spec.prepare_bars is not None
        assert spec.required_lookback is not None
        assert spec.required_lookback() > WINDOW_52W


def test_near_52wh_and_buy_the_dip_rank_in_opposite_order() -> None:
    discover_plugins()
    n = WINDOW_52W + 10
    # Stock A trends steadily upward (at its 52W high on the last bar).
    bars_a = _make_bars(np.linspace(100.0, 200.0, n).tolist())
    # Stock B peaked at 200 early and fell to 80 (deepest dip: ~60% below high).
    b_prices = np.concatenate([np.full(50, 200.0), np.linspace(200.0, 80.0, n - 50)])
    bars_b = _make_bars(b_prices.tolist())
    # Stock C is dormant with zero volume -> must be excluded (NaN).
    bars_c = _make_bars(np.full(n, 50.0).tolist(), volume=0.0)

    bars_by_tv = {"NSE:STRONG": bars_a, "NSE:DIP": bars_b, "NSE:DORMANT": bars_c}
    ctx = PrepareCtx(
        market="india",
        benchmark="^NSEI",
        bars_by_tv=bars_by_tv,
        price_panel={},
        tv_symbols=list(bars_by_tv),
        start=date(2022, 1, 3),
        end=date(2023, 6, 30),
        fetcher=None,
        warnings=[],
    )

    near_spec = resolve_strategy_spec("near_52wh")
    dip_spec = resolve_strategy_spec("buy_the_dip_52wh")
    assert isinstance(near_spec, ExpressionStrategySpec)
    assert isinstance(dip_spec, ExpressionStrategySpec)
    assert near_spec.prepare_bars is not None
    assert dip_spec.prepare_bars is not None

    near_out = near_spec.prepare_bars(ctx)
    dip_out = dip_spec.prepare_bars(ctx)

    # Strong stock beats dip stock on near_52wh, and vice versa on buy_the_dip_52wh.
    assert (
        near_out["NSE:STRONG"]["rank_score"].iloc[-1]
        > near_out["NSE:DIP"]["rank_score"].iloc[-1]
    )
    assert (
        dip_out["NSE:DIP"]["rank_score"].iloc[-1]
        > dip_out["NSE:STRONG"]["rank_score"].iloc[-1]
    )
    # Dormant zero-volume stub is masked to NaN under both.
    assert pd.isna(near_out["NSE:DORMANT"]["rank_score"].iloc[-1])
    assert pd.isna(dip_out["NSE:DORMANT"]["rank_score"].iloc[-1])


def test_membership_window_masks_rank_score() -> None:
    discover_plugins()
    n = WINDOW_52W + 10
    bars_a = _make_bars(np.linspace(100.0, 180.0, n).tolist())
    cutoff = bars_a.index[-5].date()
    ctx = PrepareCtx(
        market="india",
        benchmark="^NSEI",
        bars_by_tv={"NSE:STRONG": bars_a},
        price_panel={},
        tv_symbols=["NSE:STRONG"],
        start=bars_a.index[0].date(),
        end=bars_a.index[-1].date(),
        fetcher=None,
        warnings=[],
        membership_windows=(("NSE:STRONG", bars_a.index[0].date(), cutoff),),
    )
    dip_spec = resolve_strategy_spec("buy_the_dip_52wh")
    assert isinstance(dip_spec, ExpressionStrategySpec)
    assert dip_spec.prepare_bars is not None
    out = dip_spec.prepare_bars(ctx)
    # Inside window: valid; on/after half-open end date: NaN.
    assert pd.notna(out["NSE:STRONG"]["rank_score"].iloc[-6])
    assert pd.isna(out["NSE:STRONG"]["rank_score"].iloc[-1])


def test_closeness_to_52w_high_stays_bounded_by_one() -> None:
    bars = _make_bars(np.linspace(50.0, 150.0, WINDOW_52W + 5).tolist())
    ratio = closeness_to_52w_high(bars["close"], bars["high"], bars["volume"]).dropna()
    assert not ratio.empty
    assert (ratio > 0.0).all()
    assert (ratio <= 1.0).all()


def test_study_helpers_tiers_summary_and_calendar_years() -> None:
    ranks = pd.Series([1, 100, 101, 250, 251, 500, 501, 960])
    tiers = assign_liquidity_tier(ranks).tolist()
    assert tiers == [
        "large_1_100",
        "large_1_100",
        "mid_101_250",
        "mid_101_250",
        "small_251_500",
        "small_251_500",
        "micro_501_plus",
        "micro_501_plus",
    ]

    idx = pd.period_range("2024-01", periods=24, freq="M")
    # Constant +1% per month => (1.01)^12 - 1 = 12.6825% annual CAGR
    r = pd.Series(0.01, index=idx)
    bm = pd.Series(0.005, index=idx)
    stats = summarize_monthly_series(r, benchmark=bm)
    assert stats["cagr_pct"] == pytest.approx(((1.01**12) - 1.0) * 100.0, abs=1e-4)
    assert stats["max_dd_pct"] == pytest.approx(0.0, abs=1e-6)
    assert stats["active_cagr_pp"] > 0.0

    cal = calendar_year_returns(r)
    assert set(cal) == {"2024", "2025"}
    assert cal["2024"] == pytest.approx(12.68, abs=0.02)


def test_rolling_backtest_selects_opposite_extremes_over_liquidity() -> None:
    from screener.backtester.models import BacktestConfig
    from screener.backtester.rolling_simulation import run_rolling_backtest
    from tests.conftest import StubPriceFetcher

    discover_plugins()
    n = WINDOW_52W + 40
    # STRONG trends steadily up (lowest volume -> proves factor beats liquidity).
    strong = _make_bars(np.linspace(100.0, 220.0, n).tolist(), volume=5_000.0)
    # MID peaks mid-window at 150 then trades around 120 (huge volume, ~20% below high).
    mid_prices = np.concatenate(
        [
            np.linspace(110.0, 150.0, 120),
            np.linspace(150.0, 120.0, 20),
            120.0 + np.sin(np.arange(n - 140)) * 0.5,
        ]
    )
    mid = _make_bars(mid_prices.tolist(), volume=900_000.0)
    # DIP peaks mid-window at 200 and falls to 60 (lowest volume -> deepest dip).
    dip_prices = np.concatenate(
        [np.linspace(150.0, 200.0, 120), np.linspace(200.0, 60.0, n - 120)]
    )
    dip = _make_bars(dip_prices.tolist(), volume=5_000.0)
    bench = _make_bars(np.linspace(100.0, 110.0, n).tolist(), volume=1_000_000.0)

    data = {"STRONG": strong, "MID": mid, "DIP": dip, "SPY": bench}
    start_d = strong.index[WINDOW_52W + 5].date()
    end_d = strong.index[-1].date()

    for strat_name, expected in (
        ("near_52wh", {"STRONG"}),
        ("buy_the_dip_52wh", {"DIP"}),
    ):
        cfg = BacktestConfig(
            market="us",
            as_of=end_d,
            hold=10,
            top=1,
            strategy_name=strat_name,
            entry_expr="near_52w_high > 0",
            exit_expr=None,
            stop_loss=None,
            take_profit=None,
            trailing_stop=None,
            slippage_bps=0.0,
            commission_bps=0.0,
            initial_capital=100_000.0,
            benchmark="SPY",
            tickers=("STRONG", "MID", "DIP"),
            min_price=None,
            min_avg_dollar_volume=None,
        )
        res = run_rolling_backtest(
            cfg, StubPriceFetcher(data), start_date=start_d, end_date=end_d
        )
        assert {t.ticker for t in res.trades} == expected


def test_ema200_bond_overlay_is_causal_and_cushions_crash() -> None:
    idx = pd.bdate_range("2022-01-03", periods=260)
    # 210 steady up days so 200-EMA warms up, then a 50-day crash.
    prices = np.concatenate(
        [np.linspace(100.0, 150.0, 210), np.linspace(150.0, 90.0, 50)]
    )
    eq = pd.Series(prices, index=idx)
    below = ema200_below_signal(eq)
    # Strictly False during 200-bar warmup and shifted by 1 session (causal).
    assert not below.iloc[:200].any()
    assert below.iloc[-1]

    base_eq, base_st = apply_ema200_bond_overlay(
        eq, pd.Series(False, index=idx), bond_yield=0.06
    )
    ov_eq, ov_st = apply_ema200_bond_overlay(eq, below, bond_yield=0.06)
    assert ov_st["switches"] >= 1
    assert ov_st["max_dd_pct"] > base_st["max_dd_pct"]
    assert ov_eq.iloc[-1] > base_eq.iloc[-1]
