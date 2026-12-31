"""All-time-high breakout with a ratcheting ATR stop (Zarattini, Pagani, Wilcox, SSRN 5084316)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from screener.indicators.frames import true_range
from screener.strategies.spec import (
    DEFAULT_STRATEGY_PROFILE,
    PrepareCtx,
    register_expression_strategy,
)

WINDOW = 42
MIN_TRUE_RANGES = 38
ATR_STEPS = 10
ALL_TIME_HIGH_BARS = 2520


def stop_level(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"].astype(float)
    ranges = true_range(bars["high"], bars["low"], close, first_bar="nan")
    atr = ranges.rolling(WINDOW, min_periods=MIN_TRUE_RANGES).mean()
    return close.cummax() * (1 - (atr / close).clip(upper=1)) ** ATR_STEPS


def stop_through_exit_bar(
    close: np.ndarray, level: np.ndarray, enter: np.ndarray
) -> np.ndarray:
    stop = np.full(close.size, np.nan)
    entries = np.flatnonzero(enter)
    flat_from = 0
    while (nth := int(np.searchsorted(entries, flat_from))) < entries.size:
        first = int(entries[nth])
        path = np.fmax.accumulate(level[first:])
        broken = np.flatnonzero(close[first:] < path)
        flat_from = first + int(broken[0]) + 1 if broken.size else close.size
        stop[first:flat_from] = path[: flat_from - first]
    return stop


def _prepare_ath_atr_trail(ctx: PrepareCtx) -> dict[str, pd.DataFrame]:
    out = dict(ctx.bars_by_tv)
    live = {tv: bars for tv, bars in out.items() if bars is not None and not bars.empty}
    if not live:
        return out
    member = ctx.mask_reference_universe(
        pd.DataFrame(
            {tv: pd.Series(1.0, index=bars.index) for tv, bars in live.items()}
        )
    ).notna()
    for tv, bars in live.items():
        frame = bars.copy()
        close = frame["close"].astype(float)
        level = stop_level(frame)
        returns = close.pct_change(fill_method=None)
        moves = returns.rolling(WINDOW, min_periods=MIN_TRUE_RANGES).std() > 0
        enter = (
            (close >= close.cummax())
            & level.notna()
            & moves
            & member[tv].reindex(frame.index, fill_value=False)
        )
        frame["ath_stop"] = stop_through_exit_bar(
            close.to_numpy(), level.to_numpy(), enter.to_numpy(dtype=bool)
        )
        new_entry_gets_its_own_stop = level == frame["ath_stop"]
        frame["ath_entry"] = (enter & new_entry_gets_its_own_stop).astype(float)
        out[tv] = frame
    return out


register_expression_strategy(
    "ath_atr_trail",
    entry="ath_entry > 0",
    exit="close < ath_stop",
    prepare_bars=_prepare_ath_atr_trail,
    required_lookback=lambda: MIN_TRUE_RANGES,
    history_bars=ALL_TIME_HIGH_BARS,
    screen_columns=("ath_stop",),
    profile=DEFAULT_STRATEGY_PROFILE,
)
