from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from screener.backtester.models import BacktestConfig
from screener.backtester.rolling_candidates import _candidate_rows_for_day
from screener.backtester.rolling_simulation import prepare_rolling_backtest
from screener.strategies.spec import resolve_strategy_spec
from tests.conftest import StubPriceFetcher

STRATEGIES = (
    "calm_momentum",
    "calm_momentum_dividend",
    "ath_atr_trail",
    "nse_momentum_score",
)
FIELDS = ("open", "high", "low", "close", "volume", "dollar_volume", "dividend")
INDEX = pd.bdate_range("2020-01-01", periods=900)
START = 300
CUTS = (301, 420, 555, 640, 641, 780, 898)
NAMES = tuple(f"N{i:02d}" for i in range(14))


def _bars(seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = len(INDEX)
    sigma = np.repeat(rng.uniform(0.004, 0.02, n // 60 + 1), 60)[:n]
    split_close = 100 * np.exp(np.cumsum(rng.normal(0.0006, sigma)))
    dividend = np.zeros(n)
    paid = slice(20 + 11 * seed, None, 125)
    dividend[paid] = split_close[paid] * 0.004 * (1 + seed % 4)
    kept = 1 - dividend[1:] / split_close[:-1]
    close = split_close * np.r_[np.cumprod(kept[::-1])[::-1], 1.0]
    openp = np.r_[close[0], close[:-1]]
    volume = (
        rng.uniform(5e5, 3e6, n) * np.repeat(rng.uniform(0.2, 5, n // 90 + 1), 90)[:n]
    )
    return pd.DataFrame(
        {
            "open": openp,
            "high": np.maximum(openp, close) * (1 + sigma / 2),
            "low": np.minimum(openp, close) * (1 - sigma / 2),
            "close": close,
            "volume": volume,
            "dollar_volume": split_close * volume,
            "dividend": dividend,
        },
        index=INDEX,
    )


@pytest.fixture(scope="module")
def panel() -> dict[str, pd.DataFrame]:
    frames = {name: _bars(i) for i, name in enumerate(NAMES)}
    frames["N01"].loc[: INDEX[640], "dollar_volume"] = np.nan
    frames["N02"].loc[INDEX[400:430], "dividend"] = np.nan
    frames["N03"].loc[INDEX[500:560], "volume"] = 0.0
    frames["N04"] = frames["N04"].drop(INDEX[450:480])
    frames["N05"] = frames["N05"].iloc[:641]
    frames["N06"] = frames["N06"].iloc[420:]
    frames["N07"] = frames["N07"].drop(columns="dollar_volume")
    return frames


def _prepare(strategy, frames, *, end: pd.Timestamp, dynamic: bool, start=INDEX[START]):
    spec = resolve_strategy_spec(strategy)
    config = BacktestConfig(
        market="us",
        as_of=end.date(),
        benchmark="SPY",
        tickers=NAMES,
        strategy_name=strategy,
        entry_expr=spec.entry,
        exit_expr=spec.exit,
        hold=5000,
        top=5,
        stop_loss=None,
        take_profit=None,
        trailing_stop=None,
        slippage_bps=0.0,
        commission_bps=0.0,
        initial_capital=1e6,
        dynamic_universe_size=8 if dynamic else None,
    )
    return prepare_rolling_backtest(
        config,
        StubPriceFetcher({**frames, "SPY": _bars(99)}),
        start_date=start.date(),
        end_date=end.date(),
    )


def _signals(prepared, end: pd.Timestamp) -> dict[str, pd.DataFrame]:
    return {
        tv: bars.loc[:end].drop(columns=list(FIELDS), errors="ignore")
        for tv, bars in prepared.bars_by_tv.items()
        if not bars.loc[:end].empty
    }


def _candidates(prepared, days) -> dict[date, list[str]]:
    return {
        day.date(): [
            row["ticker"]
            for row in _candidate_rows_for_day(
                day, prepared.candidate_matrices, exclude=set()
            )[0]
        ]
        for day in days
    }


def _assert_same_past(got, want, end: pd.Timestamp) -> None:
    earlier, full = _signals(got, end), _signals(want, end)
    assert earlier.keys() == full.keys()
    for tv, frame in earlier.items():
        assert not frame.columns.empty
        pd.testing.assert_frame_equal(frame, full[tv], check_freq=False, obj=tv)
    days = INDEX[START : INDEX.get_loc(end)]
    assert _candidates(got, days) == _candidates(want, days)


@pytest.mark.parametrize("dynamic", [False, True], ids=["fixed", "dynamic"])
@pytest.mark.parametrize("strategy", STRATEGIES)
def test_cutting_the_bars_does_not_change_the_past(strategy, dynamic, panel):
    full = _prepare(strategy, panel, end=INDEX[-1], dynamic=dynamic)
    assert any(_candidates(full, INDEX[START:-1]).values())
    for cut in CUTS:
        end = INDEX[cut]
        frames = {tv: bars.loc[:end] for tv, bars in panel.items()}
        part = _prepare(strategy, frames, end=end, dynamic=dynamic)
        _assert_same_past(part, full, end)


@pytest.mark.parametrize("dynamic", [False, True], ids=["fixed", "dynamic"])
@pytest.mark.parametrize("field", FIELDS)
@pytest.mark.parametrize("strategy", STRATEGIES)
def test_changing_a_later_field_does_not_change_the_past(
    strategy, field, dynamic, panel
):
    full = _prepare(strategy, panel, end=INDEX[-1], dynamic=dynamic)
    cut = INDEX[640]
    for value in (np.nan, 12_345_678.0):
        if field not in ("dollar_volume", "dividend") and np.isnan(value):
            continue
        frames = {}
        for tv, bars in panel.items():
            frames[tv] = bars.copy()
            if field in bars.columns:
                frames[tv].loc[bars.index > cut, field] = value
        changed = _prepare(strategy, frames, end=INDEX[-1], dynamic=dynamic)
        _assert_same_past(changed, full, cut)


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_a_later_dividend_adjustment_does_not_change_the_past(strategy, panel):
    frames = {
        tv: bars.assign(**{f: bars[f] * (0.5 + 0.03 * i) for f in FIELDS[:4]})
        for i, (tv, bars) in enumerate(panel.items())
    }
    days = INDEX[START:-1]
    before = _prepare(strategy, panel, end=INDEX[-1], dynamic=False)
    after = _prepare(strategy, frames, end=INDEX[-1], dynamic=False)
    assert _candidates(after, days) == _candidates(before, days)


@pytest.mark.parametrize("dynamic", [False, True], ids=["fixed", "dynamic"])
@pytest.mark.parametrize("strategy", STRATEGIES)
def test_the_window_start_does_not_change_the_candidates(strategy, dynamic, panel):
    long = _prepare(strategy, panel, end=INDEX[-1], dynamic=dynamic)
    for first in (640, 700, 885):
        short = _prepare(
            strategy, panel, end=INDEX[-1], dynamic=dynamic, start=INDEX[first]
        )
        days = INDEX[first:-1]
        assert _candidates(short, days) == _candidates(long, days)
