from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from screener.backtester.models import BacktestConfig
from screener.backtester.rolling_candidates import _candidate_rows_for_day
from screener.backtester.rolling_simulation import (
    prepare_rolling_backtest,
    run_rolling_backtest,
)
from screener.screen_candidates import resolve_screen_strategy, screen_candidates
from screener.strategies.plugins.nse_momentum_score import clipped_zscore
from screener.strategies.spec import resolve_strategy_spec
from tests.conftest import StubPriceFetcher

STRATEGY = "nse_momentum_score"
INDEX = pd.bdate_range("2020-01-01", periods=700)
START = 300
NAMES = [f"N{i:02d}.NS" for i in range(24)]
SHORT, DELISTED, HALTED, FLAT = "SHORT.NS", "GONE.NS", "HALT.NS", "FLAT.NS"
SPARSE, PATCHY = "SPARSE.NS", "PATCHY.NS"
DAYS = [INDEX[i] for i in (300, 449, 450, 520, 698)]


def _bars(seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    daily = 0.008 + 0.002 * (seed % 9)
    close = 100 * np.exp(np.cumsum(rng.normal(rng.normal(0, 0.001), daily, 700)))
    return pd.DataFrame(
        {
            "open": close,
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "volume": rng.uniform(5e5, 3e6, 700),
        },
        index=INDEX,
    )


@pytest.fixture(scope="module")
def panel() -> dict[str, pd.DataFrame]:
    frames = {name: _bars(i) for i, name in enumerate(NAMES)}
    frames[NAMES[0]][["open", "high", "low", "close"]] *= np.exp(
        np.linspace(0, 9, 700)
    )[:, None]
    frames[SHORT] = _bars(50).iloc[-200:]
    frames[DELISTED] = _bars(51).iloc[:450]
    halted = _bars(52)
    halted.loc[INDEX[500:], "volume"] = 0.0
    frames[HALTED] = halted
    frames[FLAT] = _bars(53).assign(open=50.0, high=50.0, low=50.0, close=50.0)
    frames[SPARSE] = _bars(54).drop(INDEX[10:690:6])
    frames[PATCHY] = _bars(55).drop(INDEX[10:690:40])
    return frames


def _research_score(frames, members=None) -> pd.DataFrame:
    close, volume = (
        pd.DataFrame({tv: bars[column] for tv, bars in frames.items()})
        for column in ("close", "volume")
    )
    seen = close.gt(0) & volume.gt(0)
    close = close.where(seen)
    start = close.ffill(limit=5).shift(252).notna()
    ok = (seen.rolling(253).sum() >= 0.9 * 253) & seen & start
    if members is not None:
        ok &= close.columns.isin(members)
    vol = np.log(close).diff().rolling(252, min_periods=200).std() * 252**0.5
    ok &= vol > 0
    score = 0.0
    for lookback in (252, 126):
        ratio = ((close.shift(21) / close.shift(lookback) - 1) / vol).where(ok)
        z = ratio.sub(ratio.mean(axis=1), axis=0).div(ratio.std(axis=1), axis=0)
        score = score + z.clip(-3, 3)
    return score


def _config(**changes) -> BacktestConfig:
    spec = resolve_strategy_spec(STRATEGY)
    values = dict(
        market="india",
        as_of=INDEX[-1].date(),
        benchmark="^NSEI",
        tickers=tuple(NAMES),
        strategy_name=STRATEGY,
        entry_expr=spec.entry,
        exit_expr=spec.exit,
        hold=5000,
        top=5,
        rank_exit_every=21,
        rank_universe_size=10,
        stop_loss=None,
        take_profit=None,
        trailing_stop=None,
        slippage_bps=0.0,
        commission_bps=0.0,
        initial_capital=1e7,
    )
    return BacktestConfig(**{**values, **changes})


def _prepare(frames, **changes):
    return prepare_rolling_backtest(
        _config(tickers=tuple(frames), **changes),
        StubPriceFetcher({**frames, "^NSEI": _bars(99)}),
        start_date=INDEX[START].date(),
        end_date=INDEX[-1].date(),
    )


def _candidates(prepared, day) -> list[str]:
    rows, _ = _candidate_rows_for_day(day, prepared.candidate_matrices, exclude=set())
    return [row["ticker"] for row in rows]


def _order(score: pd.DataFrame, day) -> list[str]:
    return list(score.loc[day].dropna().sort_values(ascending=False).index)


def test_score_and_candidates_match_the_research_rule(panel):
    prepared = _prepare(panel)
    expected = _research_score(panel)
    assert (expected.loc[INDEX[START] :].max().max()) > 3
    for tv, bars in prepared.bars_by_tv.items():
        np.testing.assert_allclose(
            bars["rank_score"], expected[tv].reindex(bars.index), atol=1e-9
        )
    for day in DAYS:
        assert len(_order(expected, day)) >= 24
        assert _candidates(prepared, day) == _order(expected, day)


def test_names_without_a_full_year_of_trading_get_no_score(panel):
    bars = _prepare(panel).bars_by_tv
    for tv in (SHORT, FLAT, SPARSE):
        assert bars[tv]["rank_score"].isna().all(), tv
    assert bars[HALTED]["rank_score"].iloc[500:].isna().all()
    for tv in (HALTED, DELISTED, PATCHY):
        assert bars[tv]["rank_score"].notna().any(), tv


def test_zscore_is_taken_per_day_and_clipped():
    values = pd.DataFrame([[1.0, 2.0, 3.0, np.nan], [0.0] * 15 + [100.0]])
    got = clipped_zscore(values)
    assert got.iloc[0].dropna().tolist() == pytest.approx([-1.0, 0.0, 1.0])
    assert got.iloc[1, 15] == 3.0


@pytest.mark.parametrize("dynamic", [False, True], ids=["dated", "dynamic"])
def test_only_members_enter_the_zscores(dynamic, panel, monkeypatch):
    members = NAMES[-8:]
    frames = {tv: panel[tv].copy() for tv in NAMES}
    for tv in members:
        frames[tv]["volume"] *= 1e6
    changes: dict = (
        {"dynamic_universe_size": len(members)}
        if dynamic
        else {
            "membership_windows": tuple((tv, INDEX[0].date(), None) for tv in members)
        }
    )
    prepared = _prepare(frames, **changes)
    expected = _research_score(frames, members)
    everyone = _research_score(frames)
    assert not np.allclose(
        expected.loc[DAYS[0], members], everyone.loc[DAYS[0], members]
    )
    for tv in members:
        np.testing.assert_allclose(
            prepared.bars_by_tv[tv]["rank_score"].loc[INDEX[START] :],
            expected[tv].loc[INDEX[START] :],
            atol=1e-9,
        )
    for day in DAYS:
        assert _candidates(prepared, day) == _order(expected, day)
    if not dynamic:
        return
    monkeypatch.setattr(
        "screener.backtester.data.build_price_fetcher",
        lambda **_: StubPriceFetcher({**frames, "^NSEI": _bars(99)}),
    )
    screened = screen_candidates(
        resolve_screen_strategy((STRATEGY,)),
        market="india",
        tickers=NAMES,
        as_of=DAYS[-1].date(),
        warnings=[],
        **changes,
    )
    assert list(screened["ticker"]) == _order(expected, DAYS[-1])


def test_rolling_engine_holds_names_until_they_leave_the_buffer(panel):
    frames = {tv: panel[tv] for tv in NAMES}
    result = run_rolling_backtest(
        _config(),
        StubPriceFetcher({**frames, "^NSEI": _bars(99)}),
        start_date=INDEX[START].date(),
        end_date=INDEX[-1].date(),
    )
    score = _research_score(frames)
    first = result.selection[result.selection["signal_date"] == INDEX[START].date()]
    assert list(first["ticker"]) == _order(score, INDEX[START])[:5]
    sold = [t for t in result.trades if t.exit_reason == "rank"]
    assert len(sold) >= 5
    reviews = range(START + 20, len(INDEX), 21)
    for trade in result.trades:
        bought, left = (
            INDEX.get_loc(pd.Timestamp(day))
            for day in (trade.entry_date, trade.exit_date)
        )
        outside = [
            bar
            for bar in reviews
            if bought < bar <= left
            and trade.ticker not in _order(score, INDEX[bar - 1])[:10]
        ]
        assert outside == ([left] if trade.exit_reason == "rank" else [])
