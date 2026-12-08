from __future__ import annotations

import pandas as pd

from screener.strategies.spec import (
    DEFAULT_STRATEGY_PROFILE,
    PrepareCtx,
    register_expression_strategy,
)
from screener.tradeable import tradeable_span

_WINDOW = 252


def realized_volatility(close: pd.Series, volume: pd.Series | None = None) -> pd.Series:
    values = close.astype(float)
    returns = values.pct_change()
    vol = returns.rolling(_WINDOW, min_periods=_WINDOW).std()
    return vol.where(tradeable_span(values, volume, window=_WINDOW))


def _prepare_low_vol(ctx: PrepareCtx) -> dict[str, pd.DataFrame]:
    out: dict[str, pd.DataFrame] = {}
    for tv, bars in ctx.bars_by_tv.items():
        if bars is None or bars.empty:
            out[tv] = bars
            continue
        frame = bars.copy()
        vol = realized_volatility(frame["close"], frame.get("volume"))
        frame["vol_252"] = vol
        frame["rank_score"] = -vol
        out[tv] = frame
    return out


def _low_vol_lookback() -> int:
    return _WINDOW + 1


register_expression_strategy(
    "low_volatility",
    entry="vol_252 > 0",
    exit=None,
    prepare_bars=_prepare_low_vol,
    required_lookback=_low_vol_lookback,
    profile=DEFAULT_STRATEGY_PROFILE,
)
