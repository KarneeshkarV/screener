from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from screener.backtester.fills import FillModel, is_limit_opening_fill
from screener.backtester.slippage import VolumeImpactSlippage
from tests.correctness.test_equity_execution_sizing_pr2 import _bars, _cfg, _run_engine


@pytest.mark.parametrize("engine", ["historical", "rolling"])
def test_stop_loss_exact_touch_triggers_at_decimal_level(engine: str) -> None:
    # 50.4 * (1 - 0.05) == 47.879999999999995 in IEEE 754 float.
    frame = _bars(8, price=50.4)
    frame.iloc[1, frame.columns.get_loc("low")] = 47.88

    res = _run_engine(engine, {"AAA": frame}, stop_loss=0.05)

    assert res.trades
    assert res.trades[0].exit_reason == "stop"
    assert res.trades[0].exit_price == 47.88


@pytest.mark.parametrize("engine", ["historical", "rolling"])
@pytest.mark.parametrize(
    ("peak_price", "trail_pct", "exact_stop"),
    [
        (50.4, 0.05, 47.88),
        (500_000.0, 0.07, 465_000.0),
    ],
)
def test_trailing_stop_exact_touch_triggers_across_price_scales(
    engine: str,
    peak_price: float,
    trail_pct: float,
    exact_stop: float,
) -> None:
    frame = _bars(8, price=peak_price)
    frame["high"] = peak_price
    frame["low"] = peak_price
    frame.iloc[2, frame.columns.get_loc("low")] = exact_stop

    res = _run_engine(
        engine,
        {"AAA": frame},
        initial_capital=peak_price * 2.0,
        trailing_stop=trail_pct,
    )

    assert res.trades
    assert res.trades[0].exit_reason == "trail"
    assert res.trades[0].exit_price == exact_stop


@pytest.mark.parametrize("engine", ["historical", "rolling"])
def test_limit_trade_through_vs_touch_including_opening_fills(engine: str) -> None:
    # 50.2 * (1 - 0.10) == 45.18000000000001 in IEEE 754 float.
    exact_intraday = _bars(8, price=50.2)
    exact_intraday.iloc[1, exact_intraday.columns.get_loc("low")] = 45.18

    tt_res = _run_engine(
        engine,
        {"AAA": exact_intraday},
        entry_order_type="limit",
        entry_limit_bps=1000.0,
        limit_fill_mode="trade_through",
    )
    assert tt_res.trades == []

    touch_res = _run_engine(
        engine,
        {"AAA": exact_intraday},
        entry_order_type="limit",
        entry_limit_bps=1000.0,
        limit_fill_mode="touch",
    )
    assert len(touch_res.trades) == 1
    assert touch_res.trades[0].entry_price == 45.18

    # Opening exactly at 45.18 must not count as a trade-through opening fill.
    exact_open = _bars(8, price=50.2)
    exact_open.iloc[1, exact_open.columns.get_loc("open")] = 45.18
    exact_open.iloc[1, exact_open.columns.get_loc("low")] = 45.18
    tt_cfg = _cfg(
        entry_order_type="limit",
        entry_limit_bps=1000.0,
        limit_fill_mode="trade_through",
    )
    touch_cfg = tt_cfg.validated_update({"limit_fill_mode": "touch"})
    assert not is_limit_opening_fill(exact_open, 0, 1, tt_cfg)
    assert is_limit_opening_fill(exact_open, 0, 1, touch_cfg)
    assert (
        _run_engine(
            engine,
            {"AAA": exact_open},
            entry_order_type="limit",
            entry_limit_bps=1000.0,
            limit_fill_mode="trade_through",
        ).trades
        == []
    )

    # Opening at 45.18 then trading through to 45.17 fills intraday, not at open.
    open_touch_intraday_through = exact_open.copy()
    open_touch_intraday_through.iloc[1, exact_open.columns.get_loc("low")] = 45.17
    assert not is_limit_opening_fill(open_touch_intraday_through, 0, 1, tt_cfg)
    tt_intraday = _run_engine(
        engine,
        {"AAA": open_touch_intraday_through},
        entry_order_type="limit",
        entry_limit_bps=1000.0,
        limit_fill_mode="trade_through",
    )
    assert len(tt_intraday.trades) == 1
    assert tt_intraday.trades[0].entry_price == 45.18

    # Opening strictly below 45.18 fills at open in trade_through mode.
    gap_open = exact_open.copy()
    gap_open.iloc[1, exact_open.columns.get_loc("open")] = 45.17
    gap_open.iloc[1, exact_open.columns.get_loc("low")] = 45.17
    assert is_limit_opening_fill(gap_open, 0, 1, tt_cfg)

    # 50.4 * (1 - 0.05) == 47.879999999999995 (rounds DOWN): exact touch must fill.
    round_down_open = _bars(8, price=50.4)
    round_down_open.iloc[1, round_down_open.columns.get_loc("open")] = 47.88
    round_down_open.iloc[1, round_down_open.columns.get_loc("low")] = 47.88
    touch_500 = _cfg(
        entry_order_type="limit",
        entry_limit_bps=500.0,
        limit_fill_mode="touch",
    )
    assert is_limit_opening_fill(round_down_open, 0, 1, touch_500)
    res_touch_500 = _run_engine(
        engine,
        {"AAA": round_down_open},
        entry_order_type="limit",
        entry_limit_bps=500.0,
        limit_fill_mode="touch",
    )
    assert len(res_touch_500.trades) == 1
    assert res_touch_500.trades[0].entry_price == 47.88


def test_level_equality_with_non_terminating_adjustment_factor() -> None:
    factor = 1.0 / 7.0
    frame = _bars(6, price=50.2 * factor)
    frame["high"] = 50.2 * factor
    frame["low"] = 50.2 * factor
    frame.iloc[1, frame.columns.get_loc("low")] = 45.18 * factor

    tt_cfg = _cfg(
        entry_order_type="limit",
        entry_limit_bps=1000.0,
        limit_fill_mode="trade_through",
    )
    touch_cfg = tt_cfg.validated_update({"limit_fill_mode": "touch"})

    assert FillModel(tt_cfg).resolve_entry_quote(frame, 0).entry_idx is None
    assert FillModel(touch_cfg).resolve_entry_quote(frame, 0).entry_idx == 1


@pytest.mark.parametrize("engine", ["historical", "rolling"])
def test_india_partial_exit_after_split_explicit_unadjusted_and_yahoo(
    engine: str,
) -> None:
    explicit = _bars(8, price=200.0, volume=100.0)
    explicit.iloc[2:, :4] = [100.0, 101.0, 99.0, 100.0]
    explicit.iloc[3, :4] = [100.0, 111.0, 99.0, 108.0]
    explicit["split_factor"] = [2.0, 2.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    explicit["stock_splits"] = [0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0]

    res_explicit = _run_engine(
        engine,
        {"NSE:AAA": explicit},
        market="india",
        benchmark="^NSEI",
        price_adjustment="splits_only",
        initial_capital=210.0,
        partial_exits=((0.10, 0.50),),
    )
    first_explicit = [t for t in res_explicit.trades if t.open_seq == 1]
    assert len(first_explicit) == 2
    assert first_explicit[0].exit_reason == "target"
    assert first_explicit[0].shares == pytest.approx(1.0)
    assert first_explicit[1].shares == pytest.approx(1.0)

    # Yahoo-like already split-adjusted OHLCV with provider-wired exchange raw_close.
    yahoo = _bars(8, price=100.0, volume=200.0)
    yahoo.iloc[3, :4] = [100.0, 111.0, 99.0, 108.0]
    yahoo["raw_close"] = [200.0, 200.0, 100.0, 108.0, 100.0, 100.0, 100.0, 100.0]
    yahoo["dollar_volume"] = yahoo["close"] * yahoo["volume"]
    yahoo["split_factor"] = 1.0
    yahoo["stock_splits"] = [0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0]

    res_yahoo = _run_engine(
        engine,
        {"NSE:AAA": yahoo},
        market="india",
        benchmark="^NSEI",
        price_adjustment="splits_only",
        initial_capital=210.0,
        partial_exits=((0.10, 0.50),),
    )
    first_yahoo = [t for t in res_yahoo.trades if t.open_seq == 1]
    assert len(first_yahoo) == 2
    assert first_yahoo[0].exit_reason == "target"
    assert first_yahoo[0].shares == pytest.approx(1.0)
    assert first_yahoo[1].shares == pytest.approx(1.0)


@pytest.mark.parametrize("engine", ["historical", "rolling"])
def test_india_partial_exit_reverse_split_and_missing_raw_close_fallback(
    engine: str,
) -> None:
    # 1-for-2 reverse split: 2 pre-split shares become 1 post-split share, so 50% partial must not fire.
    rev = _bars(8, price=50.0, volume=200.0)
    rev.iloc[2:, :4] = [100.0, 101.0, 99.0, 100.0]
    rev.iloc[3, :4] = [100.0, 111.0, 99.0, 108.0]
    rev["split_factor"] = [0.5, 0.5, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    rev["stock_splits"] = [0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0]

    res_rev = _run_engine(
        engine,
        {"NSE:AAA": rev},
        market="india",
        benchmark="^NSEI",
        price_adjustment="splits_only",
        initial_capital=105.0,
        partial_exits=((0.10, 0.50),),
    )
    first_rev = [t for t in res_rev.trades if t.open_seq == 1]
    assert len(first_rev) == 1
    assert first_rev[0].exit_reason == "time"
    assert first_rev[0].shares == pytest.approx(1.0)

    # Missing raw_close on exit bar falls back to entry share_scale (2.0),
    # so 1 pre-split share (2 adjusted shares) cannot sell 50%.
    missing_raw = _bars(8, price=100.0, volume=200.0)
    missing_raw.iloc[3, :4] = [100.0, 111.0, 99.0, 108.0]
    missing_raw["raw_close"] = [
        200.0,
        200.0,
        200.0,
        np.nan,
        200.0,
        200.0,
        200.0,
        200.0,
    ]
    missing_raw["split_factor"] = 1.0
    missing_raw["stock_splits"] = 0.0

    res_one_share = _run_engine(
        engine,
        {"NSE:AAA": missing_raw},
        market="india",
        benchmark="^NSEI",
        price_adjustment="splits_only",
        initial_capital=210.0,
        partial_exits=((0.10, 0.50),),
    )
    first_one = [t for t in res_one_share.trades if t.open_seq == 1]
    assert len(first_one) == 1
    assert first_one[0].exit_reason == "time"

    # With 2 pre-split shares (4 adjusted shares), fallback scale 2.0 sells 1 pre-split (2 adjusted).
    res_two_shares = _run_engine(
        engine,
        {"NSE:AAA": missing_raw},
        market="india",
        benchmark="^NSEI",
        price_adjustment="splits_only",
        initial_capital=410.0,
        partial_exits=((0.10, 0.50),),
    )
    first_two = [t for t in res_two_shares.trades if t.open_seq == 1]
    assert len(first_two) == 2
    assert first_two[0].exit_reason == "target"
    assert first_two[0].shares == pytest.approx(2.0)


@pytest.mark.parametrize("engine", ["historical", "rolling"])
def test_india_partial_exit_after_split_under_full_adjustment(engine: str) -> None:
    # 2:1 split at bar 2 plus 0.8 future dividend factor:
    # Pre-split: raw_close=200, close=80 (scale=2.5). 1 real share = 2.5 adjusted shares.
    # Post-split: raw_close=108, close=86.4 (scale=1.25). 2 real shares -> 50% partial sells 1 real (1.25 adj).
    frame = _bars(8, price=80.0, volume=200.0)
    frame.iloc[3, :4] = [80.0, 88.8, 79.2, 86.4]
    frame["raw_close"] = [200.0, 200.0, 100.0, 108.0, 100.0, 100.0, 100.0, 100.0]
    frame["dollar_volume"] = (frame["close"] / 0.8) * frame["volume"]
    frame["stock_splits"] = [0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0]

    res = _run_engine(
        engine,
        {"NSE:AAA": frame},
        market="india",
        benchmark="^NSEI",
        price_adjustment="full",
        initial_capital=210.0,
        partial_exits=((0.10, 0.50),),
    )
    first = [t for t in res.trades if t.open_seq == 1]
    assert len(first) == 2
    assert first[0].exit_reason == "target"
    assert first[0].shares == pytest.approx(1.25)
    assert first[0].exit_value == pytest.approx(110.0)
    assert first[1].shares == pytest.approx(1.25)


@pytest.mark.parametrize("engine", ["historical", "rolling"])
def test_participation_cap_consistent_across_split_and_dividend_regimes(
    engine: str,
) -> None:
    # 1) Explicit unadjusted frame converted by apply_splits_only_adjustment.
    explicit = _bars(8, price=200.0, volume=100.0)
    explicit.iloc[4:, :4] = [100.0, 101.0, 99.0, 100.0]
    explicit["split_factor"] = [2.0, 2.0, 2.0, 2.0, 1.0, 1.0, 1.0, 1.0]
    explicit["stock_splits"] = [0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0]

    res_india = _run_engine(
        engine,
        {"NSE:AAA": explicit},
        market="india",
        benchmark="^NSEI",
        price_adjustment="splits_only",
        max_volume_participation=0.10,
    )
    assert res_india.trades[0].entry_cost == pytest.approx(2_000.0)
    assert res_india.trades[0].shares == pytest.approx(20.0)

    # Same explicit frame without a stock_splits column (only split_factor).
    explicit_no_col = explicit.drop(columns=["stock_splits"])
    res_no_col = _run_engine(
        engine,
        {"NSE:AAA": explicit_no_col},
        market="india",
        benchmark="^NSEI",
        price_adjustment="splits_only",
        max_volume_participation=0.10,
    )
    assert res_no_col.trades[0].entry_cost == pytest.approx(2_000.0)

    # 2) Yahoo-like splits_only with exchange raw_close and dollar_volume.
    yahoo_splits = _bars(8, price=100.0, volume=200.0)
    yahoo_splits["raw_close"] = [200.0, 200.0, 200.0, 200.0, 100.0, 100.0, 100.0, 100.0]
    yahoo_splits["dollar_volume"] = 20_000.0
    yahoo_splits["split_factor"] = 1.0
    yahoo_splits["stock_splits"] = [0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0]

    for market, ticker, bench in (("india", "NSE:AAA", "^NSEI"), ("us", "AAA", "SPY")):
        res = _run_engine(
            engine,
            {ticker: yahoo_splits},
            market=market,
            benchmark=bench,
            price_adjustment="splits_only",
            max_volume_participation=0.10,
        )
        assert res.trades[0].entry_cost == pytest.approx(2_000.0)

    # 3) Yahoo-like full adjustment (2:1 split + 0.8 dividend factor):
    # Real daily turnover = 20,000; 10% cap = 2,000 in both US and India.
    yahoo_full = _bars(8, price=80.0, volume=200.0)
    yahoo_full["raw_close"] = [200.0, 200.0, 200.0, 200.0, 100.0, 100.0, 100.0, 100.0]
    yahoo_full["dollar_volume"] = 20_000.0
    yahoo_full["stock_splits"] = [0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0]

    for market, ticker, bench in (("india", "NSE:AAA", "^NSEI"), ("us", "AAA", "SPY")):
        res = _run_engine(
            engine,
            {ticker: yahoo_full},
            market=market,
            benchmark=bench,
            price_adjustment="full",
            max_volume_participation=0.10,
        )
        assert res.trades[0].entry_cost == pytest.approx(2_000.0)
        assert res.trades[0].shares == pytest.approx(25.0)

    # 4) Float rounding edge in whole-share floor: v=100, p=0.1, div=0.95, split=5 -> exact 10 nominal shares.
    edge = _bars(6, price=100.0 * 0.95, volume=500.0)
    edge["raw_close"] = 500.0
    edge["dollar_volume"] = 50_000.0
    edge["stock_splits"] = 0.0
    res_edge = _run_engine(
        engine,
        {"NSE:AAA": edge},
        market="india",
        benchmark="^NSEI",
        price_adjustment="full",
        initial_capital=100_000.0,
        max_volume_participation=0.10,
    )
    assert res_edge.trades[0].entry_cost == pytest.approx(5_000.0)

    # 5) MOC entry uses entry-bar volume and ratio on dividend+split adjusted bars.
    yahoo_moc = yahoo_full.copy()
    yahoo_moc.iloc[1, yahoo_moc.columns.get_loc("volume")] = 400.0
    yahoo_moc.iloc[1, yahoo_moc.columns.get_loc("dollar_volume")] = 40_000.0
    res_moc = _run_engine(
        engine,
        {"NSE:AAA": yahoo_moc},
        market="india",
        benchmark="^NSEI",
        price_adjustment="full",
        entry_order_type="moc",
        max_volume_participation=0.10,
    )
    assert res_moc.trades[0].entry_cost == pytest.approx(4_000.0)
    assert res_moc.trades[0].shares == pytest.approx(50.0)

    # 6) Dividend-only full frame without dollar_volume falls back to nominal_ratio.
    div_only = _bars(6, price=800.0, volume=1_000.0)
    div_only["raw_close"] = 1_000.0
    for market, ticker, bench in (("india", "NSE:AAA", "^NSEI"), ("us", "AAA", "SPY")):
        res_div = _run_engine(
            engine,
            {ticker: div_only},
            market=market,
            benchmark=bench,
            price_adjustment="full",
            initial_capital=500_000.0,
            max_volume_participation=0.10,
        )
        assert res_div.trades[0].entry_cost == pytest.approx(100_000.0)
        assert res_div.trades[0].shares == pytest.approx(125.0)


@pytest.mark.parametrize("engine", ["historical", "rolling"])
def test_volume_impact_exit_slippage_invariant_to_dividend_and_split_adjustment(
    engine: str,
) -> None:
    idx = pd.bdate_range("2024-01-01", periods=10)
    # Non-constant prices give non-zero trailing sigma_daily for VolumeImpactSlippage.
    base_close = np.array(
        [100.0, 104.0, 98.0, 105.0, 101.0, 112.0, 108.0, 115.0, 111.0, 114.0]
    )
    unadjusted = pd.DataFrame(
        {
            "open": base_close,
            "high": base_close + 2.0,
            "low": base_close - 2.0,
            "close": base_close,
            "volume": np.full(10, 1_000.0),
        },
        index=idx,
    )

    # Dividend + 2:1 split-adjusted Yahoo-like full frame representing the exact same market.
    div_factor = 0.75
    split = 2.0
    yahoo_full = pd.DataFrame(
        {
            "open": (base_close / split) * div_factor,
            "high": ((base_close + 2.0) / split) * div_factor,
            "low": ((base_close - 2.0) / split) * div_factor,
            "close": (base_close / split) * div_factor,
            "raw_close": base_close,
            "volume": np.full(10, 1_000.0 * split),
            "dollar_volume": base_close * 1_000.0,
            "stock_splits": np.zeros(10),
        },
        index=idx,
    )

    common = dict(
        as_of=idx[3].date(),
        hold=4,
        initial_capital=10_000.0,
        slippage_model=VolumeImpactSlippage(k=0.5),
        partial_exits=((0.08, 0.5),),
    )

    res_raw = _run_engine(
        engine, {"AAA": unadjusted}, price_adjustment="none", **common
    )
    res_full = _run_engine(
        engine, {"AAA": yahoo_full}, price_adjustment="full", **common
    )

    assert len(res_raw.trades) == len(res_full.trades) >= 2
    for t_raw, t_full in zip(res_raw.trades, res_full.trades, strict=True):
        assert t_full.exit_reason == t_raw.exit_reason
        assert t_full.entry_cost == pytest.approx(t_raw.entry_cost, rel=1e-9)
        assert t_full.exit_value == pytest.approx(t_raw.exit_value, rel=1e-9)
        assert t_full.pnl == pytest.approx(t_raw.pnl, rel=1e-9)
        assert t_full.return_pct == pytest.approx(t_raw.return_pct, rel=1e-9)

    # Also verify forced EOD exit via _close_at_last_bar matches unadjusted exit slippage.
    eod_common = dict(
        as_of=idx[3].date(),
        hold=50,
        initial_capital=10_000.0,
        slippage_model=VolumeImpactSlippage(k=0.5),
    )
    eod_raw = _run_engine(
        engine, {"AAA": unadjusted}, price_adjustment="none", **eod_common
    )
    eod_full = _run_engine(
        engine, {"AAA": yahoo_full}, price_adjustment="full", **eod_common
    )
    assert eod_raw.trades[0].exit_reason == "eod"
    assert eod_full.trades[0].exit_reason == "eod"
    assert eod_full.trades[0].exit_value == pytest.approx(
        eod_raw.trades[0].exit_value, rel=1e-9
    )
    assert eod_full.trades[0].pnl == pytest.approx(eod_raw.trades[0].pnl, rel=1e-9)
