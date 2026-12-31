from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from screener.backtester.core import prepare_strategy_bars, strategy_fetch_days
from screener.backtester.models import BacktestConfig
from screener.backtester.rolling_simulation import run_rolling_backtest
from screener.screen_candidates import resolve_screen_strategy
from screener.strategies.plugins.ath_atr_trail import stop_through_exit_bar, stop_level
from screener.strategies.spec import resolve_strategy_spec
from tests.conftest import StubPriceFetcher

BARS = 1100
INDEX = pd.bdate_range("2020-01-01", periods=BARS)
NAMES = [f"N{i:02d}" for i in range(12)]
SHORT, DELISTED, FLAT, EMPTY = "SHORT", "GONE", "FLAT", "EMPTY"
START = 500


def _bars(seed: int, index: pd.DatetimeIndex = INDEX) -> pd.DataFrame:
    rng = np.random.default_rng(100 + seed)
    n = len(index)
    sigma = np.repeat(rng.uniform(0.004, 0.03, n // 50 + 1), 50)[:n]
    close = 100 * np.exp(np.cumsum(rng.normal(0.0006, sigma)))
    openp = np.r_[close[0], close[:-1]]
    return pd.DataFrame(
        {
            "open": openp,
            "high": np.maximum(openp, close) * (1 + sigma / 2),
            "low": np.minimum(openp, close) * (1 - sigma / 2),
            "close": close,
            "volume": rng.uniform(5e5, 3e6, n),
        },
        index=index,
    )


@pytest.fixture(scope="module")
def panel() -> dict[str, pd.DataFrame]:
    frames = {name: _bars(i) for i, name in enumerate(NAMES)}
    frames[SHORT] = _bars(50, INDEX[-30:])
    frames[DELISTED] = _bars(51, INDEX[:700])
    flat = _bars(52)
    flat[["open", "high", "low", "close"]] = 100.0
    frames[FLAT] = flat
    frames[EMPTY] = pd.DataFrame()
    return frames


def _prepare(frames, windows=()):
    return prepare_strategy_bars(
        "ath_atr_trail",
        dict(frames),
        {},
        list(frames),
        INDEX[0].date(),
        INDEX[-1].date(),
        StubPriceFetcher({}),
        [],
        market="india",
        benchmark="^NSEI",
        membership_windows=windows,
    )


def _research_signals(frames, member=None):
    live = {tv: b for tv, b in frames.items() if not b.empty}
    close, high, low = (
        pd.DataFrame({tv: b[column] for tv, b in live.items()})
        for column in ("close", "high", "low")
    )
    c = close.ffill()
    prev = c.shift(1)
    ranges = np.maximum(high, prev) - np.minimum(low, prev)
    atr = ranges.where(close.notna() & prev.notna()).rolling(42, min_periods=38).mean()
    atr = atr.ffill()
    sd = (close / prev - 1).rolling(42, min_periods=38).std().ffill()
    peak = close.cummax().ffill()
    level = peak * (1 - (atr / c).clip(upper=1)) ** 10
    enter = (close >= peak) & (sd > 0) & atr.notna()
    if member is not None:
        enter &= member
    return c, level, enter, sd


def _research_book(frames, member=None):
    closes, levels, enters, sd = _research_signals(frames, member)
    c, level, enter = closes.to_numpy(), levels.to_numpy(), enters.to_numpy(bool)
    held = np.zeros(c.shape[1], bool)
    stop = np.full(c.shape[1], -np.inf)
    book, stops = np.zeros(c.shape, bool), np.full(c.shape, np.nan)
    for t in range(len(c)):
        stop = np.where(held, np.fmax(stop, level[t]), stop)
        out = held & (c[t] < stop)
        new = enter[t] & ~held
        before = held
        held = (held & ~out) | new
        stop = np.where(new, level[t], np.where(before, stop, -np.inf))
        stops[t] = np.where(held | out, stop, np.nan)
        stop = np.where(held, stop, -np.inf)
        book[t] = held
    wide = dict(index=closes.index, columns=closes.columns)
    return pd.DataFrame(book, **wide), pd.DataFrame(stops, **wide), sd


def _run(frames, *, start=INDEX[START], calendar=INDEX, **changes):
    spec = resolve_strategy_spec("ath_atr_trail")
    values = dict(
        market="us",
        as_of=calendar[-1].date(),
        benchmark="SPY",
        tickers=tuple(frames),
        strategy_name="ath_atr_trail",
        entry_expr=spec.entry,
        exit_expr=spec.exit,
        hold=5000,
        top=200,
        stop_loss=None,
        take_profit=None,
        trailing_stop=None,
        slippage_bps=0.0,
        commission_bps=0.0,
        initial_capital=1e7,
    )
    return run_rolling_backtest(
        BacktestConfig(**{**values, **changes}),
        StubPriceFetcher({**frames, "SPY": _bars(0, calendar)}),
        start_date=start.date(),
        end_date=calendar[-1].date(),
    )


def _first_breach(bars, signal: pd.Timestamp) -> pd.Timestamp | None:
    close, level, _, _ = _research_signals({"X": bars})
    own = level["X"].loc[signal:].cummax()
    broken = close["X"].loc[signal:] < own
    return broken.index[broken][0] if broken.any() else None


def _assert_every_trade_uses_its_own_stop(result, frames) -> None:
    for trade in result.trades:
        bars = frames[trade.ticker]
        breach = _first_breach(bars, pd.Timestamp(trade.signal_date))
        exit_day = pd.Timestamp(trade.exit_date)
        if trade.exit_reason == "exit_expr":
            assert breach is not None, trade
            assert exit_day == bars.index[bars.index.get_loc(breach) + 1], trade
        else:
            assert breach is None or exit_day <= breach, trade


def test_stop_matches_the_research_rule(panel):
    _, stops, _ = _research_book(panel)
    assert stops[NAMES].notna().any().all()
    for tv, bars in _prepare(panel).items():
        if bars.empty:
            continue
        np.testing.assert_allclose(
            bars["ath_stop"], stops[tv].reindex(bars.index), rtol=1e-12
        )


def test_level_is_the_peak_less_ten_atr_steps():
    close = np.linspace(100.0, 150.0, 60)
    close[-1] = 140.0
    bars = pd.DataFrame(
        {"high": close + 1, "low": close - 1, "close": close}, index=INDEX[:60]
    )
    previous = close[:-1]
    ranges = np.maximum(close[1:] + 1, previous) - np.minimum(close[1:] - 1, previous)
    level = stop_level(bars)
    ratio = ranges[-42:].mean() / 140.0
    assert level.iloc[-1] == pytest.approx(close.max() * (1 - ratio) ** 10)
    assert level.iloc[:38].isna().all() and level.iloc[38:].notna().all()


def test_stop_ratchets_within_a_trade_and_restarts_after_it():
    close = np.array([10.0, 11.0, 12.0, 11.5, 9.0, 8.0, 13.0, 12.5])
    level = np.array([8.0, 7.0, 9.5, 9.0, 9.2, 6.0, 7.0, 6.5])
    enter = np.array([False, True, True, False, False, False, True, False])
    np.testing.assert_array_equal(
        stop_through_exit_bar(close, level, enter),
        [np.nan, 7.0, 9.5, 9.5, 9.5, np.nan, 7.0, 7.0],
    )


def test_stop_never_falls_while_a_trade_is_open(panel):
    falls = 0
    for bars in _prepare(panel).values():
        if bars.empty:
            continue
        stop, close = bars["ath_stop"], bars["close"]
        still_open = stop.notna() & stop.shift(1).notna() & (close >= stop).shift(1)
        assert (stop.diff()[still_open] >= 0).all()
        falls += int((stop_level(bars).diff()[still_open] < 0).sum())
    assert falls > 100, "the raw level never fell, so the ratchet was not tested"


def test_later_bars_do_not_change_earlier_values(panel):
    full = _prepare(panel)
    for cut in (60, 300, 701, 950):
        end = INDEX[cut]
        part = _prepare({tv: b if b.empty else b.loc[:end] for tv, b in panel.items()})
        for tv, bars in part.items():
            if bars.empty:
                continue
            pd.testing.assert_frame_equal(
                bars[["ath_entry", "ath_stop"]],
                full[tv].loc[:end, ["ath_entry", "ath_stop"]],
                check_freq=False,
            )


def test_short_flat_and_empty_histories_never_enter(panel):
    prepared = _prepare(panel)
    assert prepared[SHORT]["ath_stop"].isna().all()
    assert prepared[FLAT]["ath_stop"].isna().all()
    assert prepared[EMPTY].empty


def test_a_trade_opens_only_while_the_name_is_a_member(panel):
    joined, left = INDEX[400], INDEX[800]
    windows = tuple((tv, joined.date(), left.date()) for tv in NAMES)
    days = pd.Series(INDEX, index=INDEX)
    member = pd.DataFrame(
        {tv: days.ge(joined) & days.lt(left) for tv in NAMES}, index=INDEX
    )
    frames = {tv: panel[tv] for tv in NAMES}
    _, stops, _ = _research_book(frames, member)
    prepared = _prepare(frames, windows)
    for tv in NAMES:
        assert prepared[tv]["ath_stop"].loc[: INDEX[399]].isna().all()
        np.testing.assert_allclose(prepared[tv]["ath_stop"], stops[tv], rtol=1e-12)
    assert stops.loc[left:].notna().any().any(), "no trade outlived its membership"


def test_ten_years_load_but_a_new_listing_can_enter():
    spec = resolve_strategy_spec("ath_atr_trail")
    days = strategy_fetch_days(spec, spec.required_lookback(), "1d")
    assert 10 * 365 < days < 11 * 365
    young = _bars(1, INDEX[-60:])
    first = _prepare({"YOUNG": young})["YOUNG"]["ath_stop"].first_valid_index()
    assert young.index.get_loc(first) >= 38
    assert spec.required_lookback() == 38


def test_the_criterion_name_screens_the_same_strategy():
    screen = resolve_screen_strategy(("ath_atr_trail",))
    assert screen is not None and screen.spec is resolve_strategy_spec("ath_atr_trail")


def _expected_trades(frames, start) -> list[tuple]:
    trades = []
    last = len(INDEX) - 1
    for tv, bars in frames.items():
        close, level, enter, _ = _research_signals({tv: bars})
        _, stops, _ = _research_book({tv: bars})
        admitted = (enter & (level == stops))[tv].to_numpy(bool)
        t = start
        while t < last:
            if not admitted[t]:
                t += 1
                continue
            breach = _first_breach(bars, INDEX[t])
            sold = None if breach is None else INDEX.get_loc(breach) + 1
            if sold is None or sold > last:
                trades.append((tv, INDEX[t].date(), INDEX[last].date(), "eod"))
                break
            trades.append((tv, INDEX[t].date(), INDEX[sold].date(), "exit_expr"))
            t = sold
        assert close[tv].notna().all()
    return sorted(trades)


def _trade_keys(result) -> list[tuple]:
    return sorted(
        (t.ticker, t.signal_date, t.exit_date, t.exit_reason) for t in result.trades
    )


def test_the_trade_list_is_exactly_the_expected_one(panel):
    frames = {tv: panel[tv] for tv in NAMES}
    result = _run(
        frames,
        sizing_rule="inverse_vol",
        sizing_vol_window=42,
        sizing_risk_pct=0.30 / 252**0.5 / 200,
    )
    expected = _expected_trades(frames, START)
    assert _trade_keys(result) == expected
    assert sum(reason == "exit_expr" for *_, reason in expected) >= 5
    _assert_every_trade_uses_its_own_stop(result, frames)
    _, _, sd = _research_book(frames)
    first = min(result.trades, key=lambda t: t.signal_date)
    volatility = sd.at[pd.Timestamp(first.signal_date), first.ticker] * 252**0.5
    assert first.entry_cost == pytest.approx(1e7 * 0.30 / volatility / 200, rel=1e-3)


def test_every_research_entry_after_the_start_is_traded(panel):
    frames = {tv: panel[tv] for tv in NAMES}
    book, _, _ = _research_book(frames)
    opened = book & ~book.shift(1, fill_value=False)
    wanted = {
        (tv, day.date())
        for tv in NAMES
        for day in INDEX[START:-1][opened[tv][START:-1]]
    }
    assert len(wanted) >= 8
    assert wanted <= {(t.ticker, t.signal_date) for t in _run(frames).trades}


def test_a_late_entry_gets_its_own_stop_after_full_slots_and_time_exits(panel):
    frames = {tv: panel[tv] for tv in NAMES}
    result = _run(frames, top=3, hold=45)
    reasons = [t.exit_reason for t in result.trades]
    assert reasons.count("exit_expr") >= 1 and reasons.count("time") >= 3
    assert len({t.ticker for t in result.trades}) < len(result.trades)
    _assert_every_trade_uses_its_own_stop(result, frames)


def _steps(*moves: tuple[int, float], swing: float) -> pd.DataFrame:
    close = [100.0]
    for sessions, target in moves:
        close.extend(np.linspace(close[-1], target, sessions + 1)[1:])
    values = np.array(close)
    index = pd.bdate_range("2020-01-01", periods=len(values))
    spread = np.broadcast_to(swing, len(values)).copy()
    return pd.DataFrame(
        {
            "open": values,
            "high": values * (1 + spread),
            "low": values * (1 - spread),
            "close": values,
            "volume": 1e6,
        },
        index=index,
    )


def test_an_earlier_calm_trade_does_not_tighten_a_later_entry():
    calm, wide = 120, 60
    bars = _steps((calm, 103.0), (wide, 104.0), (1, 98.0), (40, 100.0), swing=0.0005)
    after = bars.index[calm:]
    bars.loc[after, "high"] = bars.loc[after, "close"] * 1.05
    bars.loc[after, "low"] = bars.loc[after, "close"] * 0.95
    start = bars.index[calm + 20]
    assert bars["close"].loc[start] == bars["close"].loc[:start].max()
    result = _run({"AAA": bars}, start=start, calendar=bars.index, top=1)
    _assert_every_trade_uses_its_own_stop(result, {"AAA": bars})


def test_a_flat_price_at_its_peak_is_not_an_entry():
    bars = _steps((100, 150.0), (60, 150.0), swing=0.01)
    prepared = _prepare({"AAA": bars})["AAA"]
    assert prepared["ath_stop"].iloc[-1] > 0, "the earlier trade must still be open"
    result = _run(
        {"AAA": bars}, start=bars.index[-10], calendar=bars.index, top=1, hold=50
    )
    assert result.trades == []


@pytest.mark.parametrize("policy", ["assume_delisted", "freeze"])
def test_a_trade_after_a_suspension_uses_its_own_stop(policy, panel):
    frames = {}
    for i, tv in enumerate(NAMES):
        gap = slice(600 + 20 * i, 600 + 20 * i + 25)
        frames[tv] = panel[tv].drop(INDEX[gap])
    result = _run(frames, missing_quote_policy=policy)
    reasons = {t.exit_reason for t in result.trades}
    assert ("delisted" in reasons) == (policy == "assume_delisted")
    _assert_every_trade_uses_its_own_stop(result, frames)


def test_highs_before_a_dynamic_admission_do_not_block_the_first_entry():
    aaa = _steps((120, 103.0), (60, 104.0), (20, 103.5), swing=0.0005)
    wide = aaa.index[120:]
    aaa.loc[wide, "high"] = aaa.loc[wide, "close"] * 1.05
    aaa.loc[wide, "low"] = aaa.loc[wide, "close"] * 0.95
    aaa["volume"] = np.where(np.arange(len(aaa)) < 140, 1e3, 1e8)
    bbb = _steps((200, 100.0), swing=0.001)
    result = _run(
        {"AAA": aaa, "BBB": bbb},
        start=aaa.index[125],
        calendar=aaa.index,
        top=1,
        dynamic_universe_size=1,
        dynamic_universe_lookback=2,
        dynamic_universe_rebalance="daily",
    )
    first = min(result.trades, key=lambda t: t.signal_date)
    assert (first.ticker, first.signal_date) == ("AAA", aaa.index[141].date())
    _assert_every_trade_uses_its_own_stop(result, {"AAA": aaa, "BBB": bbb})
