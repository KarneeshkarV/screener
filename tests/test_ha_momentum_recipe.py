from __future__ import annotations

import numpy as np
import pandas as pd

from screener.factors.recipes import HA_STREAK_MIN, ha_momentum


def _ohlc_with_a_break(n: int = 320, break_at: int = -8) -> dict[str, pd.Series]:
    idx = pd.bdate_range("2022-01-03", periods=n)
    close = pd.Series(np.linspace(100.0, 300.0, n), index=idx)
    close.iloc[break_at] = close.iloc[break_at - 1] * 0.7
    open_ = close.shift(1).fillna(close.iloc[0])
    high = pd.concat([open_, close], axis=1).max(axis=1) * 1.001
    low = pd.concat([open_, close], axis=1).min(axis=1) * 0.999
    return {"open_": open_, "high": high, "low": low, "close": close}


def test_the_streak_restarts_at_one_after_a_bearish_candle() -> None:
    assert HA_STREAK_MIN == 3
    scored = ha_momentum(**_ohlc_with_a_break())

    assert scored.iloc[-8:-6].isna().all(), "the bearish bars carry no score"
    assert scored.iloc[-6:-4].isna().all(), "two bullish bars are not yet a streak"
    assert scored.iloc[-4:].notna().all(), "the third bullish bar confirms"


def test_an_uninterrupted_uptrend_is_confirmed_from_the_third_bar() -> None:
    idx = pd.bdate_range("2022-01-03", periods=320)
    close = pd.Series(np.linspace(100.0, 300.0, len(idx)), index=idx)
    open_ = close.shift(1).fillna(close.iloc[0])
    high = pd.concat([open_, close], axis=1).max(axis=1) * 1.001
    low = pd.concat([open_, close], axis=1).min(axis=1) * 0.999

    scored = ha_momentum(open_, high, low, close)

    assert scored.notna().any()
    assert scored.iloc[-1] > 0
