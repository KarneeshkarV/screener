from __future__ import annotations

import numpy as np
import pandas as pd

from screener.strategies.spec import (
    DEFAULT_STRATEGY_PROFILE,
    PrepareCtx,
    register_expression_strategy,
)
from screener.tradeable import tradeable_span

ENTRY_STACK = (
    "ema(close, 5) > ema(close, 20) "
    "and ema(close, 20) > ema(close, 100) "
    "and ema(close, 100) > ema(close, 200) "
    "and ema(close, 200) > 0"
)

_VOL_WINDOW = 60
_SLOWEST_EMA = 200
_ANNUAL = 252.0


def downside_volatility(
    close: pd.Series,
    window: int = _VOL_WINDOW,
    volume: pd.Series | None = None,
) -> pd.Series:
    prices = close.astype(float)
    log_prices = pd.Series(np.log(prices.where(prices > 0.0)), index=prices.index)
    log_returns = log_prices.diff()
    losses = log_returns.where(log_returns < 0.0, 0.0).where(log_returns.notna())
    mean_square = (losses**2).rolling(window, min_periods=window).mean()
    vol = pd.Series(np.sqrt(mean_square) * np.sqrt(_ANNUAL), index=prices.index)
    return vol.where(tradeable_span(prices, volume, window=window + 1))


def _prepare_lowvol(ctx: PrepareCtx) -> dict[str, pd.DataFrame]:
    out: dict[str, pd.DataFrame] = {}
    for tv, bars in ctx.bars_by_tv.items():
        if bars is None or bars.empty:
            out[tv] = bars
            continue
        frame = bars.copy()
        vol = downside_volatility(frame["close"], volume=frame.get("volume"))
        frame["downside_vol_60"] = vol
        frame["rank_score"] = -vol
        out[tv] = frame
    return out


def _stack_lookback() -> int:
    return _SLOWEST_EMA


register_expression_strategy(
    "ema_stack",
    entry=ENTRY_STACK,
    exit=None,
    required_lookback=_stack_lookback,
    profile=DEFAULT_STRATEGY_PROFILE,
)

register_expression_strategy(
    "ema_stack_lowvol",
    entry=ENTRY_STACK,
    exit=None,
    prepare_bars=_prepare_lowvol,
    required_lookback=_stack_lookback,
    profile=DEFAULT_STRATEGY_PROFILE,
)
