from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from screener.backtester.core import prepare_strategy_bars, strategy_fetch_days
from screener.backtester.models import BacktestConfig
from screener.backtester.rolling_candidates import _candidate_rows_for_day
from screener.backtester.rolling_simulation import (
    prepare_rolling_backtest,
    run_rolling_backtest,
)
from screener.screen_candidates import resolve_screen_strategy, screen_candidates
from screener.strategies.plugins.calm_momentum import (
    VOL_WINDOW,
    calm_half_volatility_rank,
    dividend_payments,
    trailing_dividend_yield,
)
from screener.strategies.spec import resolve_strategy_spec
from tests.conftest import StubPriceFetcher

BARS = 1000
INDEX = pd.bdate_range("2020-01-01", periods=BARS)
NAMES = [f"N{i:02d}.NS" for i in range(16)]
SHORT, DELISTED, HALTED, EMPTY = "SHORT.NS", "GONE.NS", "HALT.NS", "EMPTY.NS"
SPARSE, PATCHY = "SPARSE.NS", "PATCHY.NS"
STRATEGIES = ("calm_momentum", "calm_momentum_dividend")


def _bars(seed: int, index: pd.DatetimeIndex = INDEX) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = len(index)
    split_close = 100 * np.exp(
        np.cumsum(rng.normal(rng.normal(0, 0.001), 0.008 + 0.002 * (seed % 9), n))
    )
    dividend = np.zeros(n)
    dividend[seed % 200 :: 250] = split_close[seed % 200 :: 250] * 0.004 * (seed % 5)
    previous = np.r_[np.nan, split_close[:-1]]
    kept = 1 - np.nan_to_num(dividend / previous)
    factor = np.r_[np.cumprod(kept[::-1])[::-1][1:], 1.0]
    close = split_close * factor
    volume = rng.uniform(5e5, 3e6, n)
    return pd.DataFrame(
        {
            "open": close,
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "volume": volume,
            "dollar_volume": split_close * volume,
            "dividend": dividend,
        },
        index=index,
    )


@pytest.fixture(scope="module")
def panel() -> dict[str, pd.DataFrame]:
    frames = {name: _bars(i) for i, name in enumerate(NAMES)}
    frames[SHORT] = _bars(50, INDEX[-200:])
    frames[DELISTED] = _bars(45, INDEX[:700])
    halted = _bars(46)
    halted.loc[INDEX[800:], "volume"] = 0.0
    halted.loc[INDEX[800:], ["open", "high", "low", "close"]] = halted["close"].iloc[
        799
    ]
    frames[HALTED] = halted
    frames[SPARSE] = _bars(54).drop(INDEX[100:940:6])
    frames[PATCHY] = _bars(55).drop(INDEX[110:900:40])
    frames[EMPTY] = pd.DataFrame()
    return frames


def _prepare(strategy, frames, windows=()):
    warnings: list[str] = []
    out = prepare_strategy_bars(
        strategy,
        dict(frames),
        {},
        list(frames),
        INDEX[0].date(),
        INDEX[-1].date(),
        StubPriceFetcher({}),
        warnings,
        market="india",
        benchmark="^NSEI",
        membership_windows=windows,
    )
    return out, warnings


def _wide(frames, column):
    return pd.DataFrame(
        {tv: bars[column] for tv, bars in frames.items() if not bars.empty}
    )


def _research_order(frames, day, *, dividends: bool) -> list[str]:
    close, volume = _wide(frames, "close"), _wide(frames, "volume")
    seen = close.gt(0) & volume.gt(0)
    close = close.where(seen)
    start = close.where(seen).ffill(limit=5).shift(252).notna()
    ok = (seen.rolling(253).sum() >= 0.9 * 253) & seen & start
    vol = np.log(close).diff().rolling(756, min_periods=252).std()
    mom = close.shift(21) / close.shift(252) - 1
    split_close = _wide(frames, "dollar_volume") / volume.where(volume > 0)
    paid = _wide(frames, "dividend") / split_close.ffill().shift(1)
    paid *= close.ffill().shift(1)
    dy = paid.fillna(0.0).rolling(252, min_periods=1).sum() / close
    vol, mom, dy, ok = (f.loc[[day]] for f in (vol, mom, dy, ok))
    ok = ok & vol.notna() & mom.notna()
    ok &= vol.where(ok).rank(axis=1, method="first", pct=True) <= 0.5
    score = mom.where(ok).rank(axis=1, pct=True)
    if dividends:
        score = (score + dy.where(ok).round(12).rank(axis=1, pct=True)) / 2
    score = score.round(12)
    order = pd.DataFrame({"score": score.loc[day], "vol": vol.loc[day]}).dropna()
    return list(order.sort_values(["score", "vol"], ascending=[False, True]).index)


def _engine_order(prepared, day) -> list[str]:
    scores = _wide(
        {tv: b for tv, b in prepared.items() if not b.empty and day in b.index},
        "rank_score",
    ).loc[day]
    return list(scores.dropna().sort_values(ascending=False).index)


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_ranking_matches_the_research_rule(strategy, panel):
    prepared, _ = _prepare(strategy, panel)
    for position in (260, 400, 650, 699, 700, 850, 999):
        day = INDEX[position]
        expected = _research_order(panel, day, dividends=strategy != "calm_momentum")
        assert len(expected) >= 8
        assert _engine_order(prepared, day) == expected


def test_the_dividend_leg_changes_the_order(panel):
    plain, _ = _prepare("calm_momentum", panel)
    blended, _ = _prepare("calm_momentum_dividend", panel)
    plain_order = _engine_order(plain, INDEX[-1])
    blended_order = _engine_order(blended, INDEX[-1])
    assert set(plain_order) == set(blended_order)
    assert plain_order != blended_order


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_a_name_that_misses_market_sessions_is_not_seasoned(strategy, panel):
    prepared, _ = _prepare(strategy, panel)
    last = INDEX[900]
    on_calendar = panel[SPARSE].index
    share = on_calendar[(on_calendar > INDEX[647]) & (on_calendar <= last)].size / 253
    assert 0.8 < share < 0.9
    assert prepared[SPARSE].loc[:last, "rank_score"].isna().all()
    assert prepared[PATCHY].loc[:last, "rank_score"].notna().any()


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_dynamic_nonmembers_do_not_take_calm_places(strategy, panel, monkeypatch):
    names = NAMES[:9]
    frames = {}
    for i, tv in enumerate(names):
        frames[tv] = panel[tv].copy()
        frames[tv][["volume", "dollar_volume"]] *= 10.0**i
    leaders = names[-4:]
    fetcher = StubPriceFetcher({**frames, "^NSEI": frames[names[0]]})
    window = dict(start_date=INDEX[800].date(), end_date=INDEX[-1].date())
    dynamic = prepare_rolling_backtest(
        _config(
            strategy,
            tickers=tuple(names),
            dynamic_universe_size=4,
            dynamic_universe_rebalance="monthly",
        ),
        fetcher,
        **window,
    )
    explicit = prepare_rolling_backtest(
        _config(
            strategy,
            tickers=tuple(names),
            membership_windows=tuple((tv, INDEX[0].date(), None) for tv in leaders),
        ),
        fetcher,
        **window,
    )
    for day in (INDEX[800], INDEX[900], INDEX[-2]):
        got, want = (
            [
                row["ticker"]
                for row in _candidate_rows_for_day(
                    day, prepared.candidate_matrices, exclude=set()
                )[0]
            ]
            for prepared in (dynamic, explicit)
        )
        assert len(want) == 2
        assert got == want
    monkeypatch.setattr(
        "screener.backtester.data.build_price_fetcher", lambda **_: fetcher
    )
    screened = screen_candidates(
        resolve_screen_strategy((strategy,)),
        market="india",
        tickers=names,
        as_of=INDEX[-2].date(),
        dynamic_universe_size=4,
        dynamic_universe_rebalance="monthly",
        warnings=[],
    )
    assert list(screened["ticker"]) == want


def test_calm_half_keeps_the_lower_volatility_names():
    volatility = pd.DataFrame(
        [[0.4, 0.1, 0.3, 0.2, np.nan], [0.1, np.nan, 0.2, 0.3, np.nan]],
        columns=list("ABCDE"),
    )
    kept = calm_half_volatility_rank(volatility).notna()
    assert list(kept.columns[kept.iloc[0]]) == ["B", "D"]
    assert list(kept.columns[kept.iloc[1]]) == ["A"]


def test_later_turnover_does_not_change_an_earlier_selection(panel):
    frames = {tv: panel[tv] for tv in NAMES}
    missing = panel[NAMES[1]].assign(dollar_volume=np.nan)
    appears = missing.copy()
    appears.loc[INDEX[-1], "dollar_volume"] = 12_345_678.0
    before, after = (
        _prepare("calm_momentum_dividend", {**frames, NAMES[1]: bars})[0]
        for bars in (missing, appears)
    )
    for tv in NAMES:
        pd.testing.assert_series_equal(
            before[tv]["rank_score"].iloc[:-1], after[tv]["rank_score"].iloc[:-1]
        )


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_short_halted_and_empty_histories_are_never_ranked(strategy, panel):
    prepared, _ = _prepare(strategy, panel)
    assert prepared[SHORT]["rank_score"].isna().all()
    assert prepared[HALTED]["rank_score"].iloc[:800].notna().any()
    assert prepared[HALTED]["rank_score"].iloc[800:].isna().all()
    assert prepared[EMPTY].empty
    assert prepared[DELISTED]["rank_score"].notna().any()


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_non_members_do_not_affect_the_ranking(strategy, panel):
    members = NAMES[:10]
    alone, _ = _prepare(strategy, {tv: panel[tv] for tv in members})
    windows = tuple((tv, INDEX[0].date(), None) for tv in members)
    masked, _ = _prepare(strategy, panel, windows)
    for tv in members:
        pd.testing.assert_series_equal(
            masked[tv]["rank_score"], alone[tv]["rank_score"]
        )
    assert masked[NAMES[12]]["rank_score"].isna().all()


def test_dividend_yield_undoes_the_dividend_adjustment():
    bars = pd.DataFrame(
        {
            "close": [95.0, 95.0, 95.0, 95.0],
            "volume": [10.0, 10.0, 0.0, 10.0],
            "dollar_volume": [1000.0, 1000.0, 0.0, 950.0],
            "dividend": [0.0, 0.0, 5.0, 0.0],
        },
        index=INDEX[:4],
    )
    live = {
        "PAYS": bars,
        "ZERO": bars.assign(dividend=0.0),
        "UNKNOWN": bars.assign(dividend=np.nan),
        "ABSENT": bars.drop(columns="dividend"),
        "NO_TURNOVER": bars.drop(columns="dollar_volume"),
        "ZERO_NO_TURNOVER": bars.drop(columns="dollar_volume").assign(dividend=0.0),
    }
    close = pd.DataFrame({tv: frame["close"] for tv, frame in live.items()})
    got = trailing_dividend_yield(dividend_payments(live, close), close)
    assert got["PAYS"].tolist() == [0.0, 0.0, 0.05, 0.05]
    assert got["ZERO"].tolist() == [0.0] * 4
    assert got[["UNKNOWN", "ABSENT"]].isna().all().all()
    assert got["NO_TURNOVER"].isna().tolist() == [False, False, True, True]
    assert got["ZERO_NO_TURNOVER"].tolist() == [0.0] * 4


@pytest.mark.parametrize("turnover", [0.0, -500.0, np.inf, np.nan])
def test_impossible_turnover_counts_as_missing(turnover):
    bars = pd.DataFrame(
        {
            "close": 95.0,
            "volume": 10.0,
            "dollar_volume": [1000.0, turnover, 950.0],
            "dividend": [0.0, 0.0, 5.0],
        },
        index=INDEX[:3],
    )
    never = bars.assign(dollar_volume=turnover)
    live = {"LAST_KNOWN": bars, "NEVER": never}
    close = pd.DataFrame({tv: frame["close"] for tv, frame in live.items()})
    paid = dividend_payments(live, close)
    assert paid["LAST_KNOWN"].tolist() == pytest.approx([0.0, 0.0, 4.75])
    assert paid["NEVER"].isna().tolist() == [False, False, True]


def test_missing_dividends_warn_and_block_only_the_dividend_variant(panel):
    unknown = (NAMES[0], NAMES[3])
    frames = dict(panel)
    frames[NAMES[0]] = panel[NAMES[0]].drop(columns="dividend")
    frames[NAMES[3]] = panel[NAMES[3]].assign(dividend=np.nan)
    prepared, warnings = _prepare("calm_momentum_dividend", frames)
    for tv in unknown:
        assert prepared[tv]["rank_score"].isna().all()
    assert prepared[NAMES[1]]["rank_score"].notna().any()
    assert len(warnings) == 1
    assert all(tv in warnings[0] for tv in unknown)
    prepared, warnings = _prepare("calm_momentum", frames)
    assert prepared[NAMES[0]]["calm_half"].eq(1).any()
    assert warnings == []


def test_a_payment_on_the_first_bar_gives_no_warning(panel):
    frames = dict(panel)
    frames[NAMES[0]] = panel[NAMES[0]].copy()
    frames[NAMES[0]].loc[INDEX[0], "dividend"] = 18.0
    prepared, warnings = _prepare("calm_momentum_dividend", frames)
    assert prepared[NAMES[0]]["rank_score"].iloc[252:].notna().any()
    assert warnings == []


def test_an_unknown_dividend_blocks_a_name_until_it_leaves_the_window(panel):
    calm = NAMES[0]
    frames = dict(panel)
    frames[calm] = panel[calm].copy()
    frames[calm].loc[INDEX[500], "dividend"] = np.nan
    score = _prepare("calm_momentum_dividend", frames)[0][calm]["rank_score"]
    known = _prepare("calm_momentum_dividend", panel)[0][calm]["rank_score"]
    blocked = INDEX[500 : 500 + 252]
    assert known.loc[blocked].notna().all()
    assert score.loc[blocked].isna().all()
    pd.testing.assert_series_equal(score.iloc[:500], known.iloc[:500])
    assert score.iloc[752:].notna().any()


def test_the_fetch_span_covers_the_volatility_window():
    for name in STRATEGIES:
        spec = resolve_strategy_spec(name)
        assert spec.required_lookback() == 252
        days = strategy_fetch_days(spec, spec.required_lookback(), "1d")
        assert days * 244 / 366 >= VOL_WINDOW + 1


def _config(strategy, **changes) -> BacktestConfig:
    values = dict(
        market="india",
        as_of=INDEX[-1].date(),
        benchmark="^NSEI",
        tickers=tuple(NAMES),
        strategy_name=strategy,
        entry_expr="calm_half > 0",
        exit_expr=None,
        hold=5000,
        top=4,
        rank_exit_every=63,
        rank_universe_size=4,
        stop_loss=None,
        take_profit=None,
        trailing_stop=None,
        slippage_bps=0.0,
        commission_bps=0.0,
        initial_capital=1e7,
    )
    return BacktestConfig(**{**values, **changes})


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_a_screen_window_ranks_like_a_long_backtest(strategy):
    index = pd.bdate_range("2016-01-01", periods=2000)
    frames = {name: _bars(i, index) for i, name in enumerate(NAMES)}
    young = index[-253:]
    frames["YOUNG.NS"] = _bars(45, young)
    as_of = index[-1]
    fetcher = StubPriceFetcher({**frames, "^NSEI": frames[NAMES[0]]})
    ranked = []
    for start in (index[900], as_of - pd.Timedelta(days=15)):
        prepared = prepare_rolling_backtest(
            _config(strategy, as_of=as_of.date(), tickers=tuple(frames)),
            fetcher,
            start_date=start.date(),
            end_date=as_of.date(),
        )
        bars = prepared.bars_by_tv
        assert np.isfinite(bars["YOUNG.NS"]["rank_score"].iloc[-1])
        ranked.append(_engine_order(bars, as_of))
        rows, _ = _candidate_rows_for_day(
            index[-2], prepared.candidate_matrices, exclude=set()
        )
        assert [row["ticker"] for row in rows] == _engine_order(bars, index[-2])
    assert ranked[0] == ranked[1]
    assert len(ranked[0]) >= 8


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_the_criterion_name_screens_the_same_strategy(strategy):
    screen = resolve_screen_strategy((strategy,))
    assert screen is not None and screen.spec is resolve_strategy_spec(strategy)


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_rolling_engine_buys_the_research_picks(strategy, panel):
    frames = {tv: panel[tv] for tv in NAMES}
    start = INDEX[900]
    result = run_rolling_backtest(
        _config(strategy),
        StubPriceFetcher({**frames, "^NSEI": frames[NAMES[0]]}),
        start_date=start.date(),
        end_date=INDEX[-1].date(),
    )
    first = result.selection[result.selection["signal_date"] == start.date()]
    expected = _research_order(frames, start, dividends=strategy != "calm_momentum")
    assert list(first["ticker"]) == expected[:4]
    checked = INDEX[900 + 61]
    kept = _research_order(frames, checked, dividends=strategy != "calm_momentum")[:4]
    sold = {t.ticker for t in result.trades if t.exit_reason == "rank"}
    assert sold == set(first["ticker"]) - set(kept)
