"""George & Hwang (2004) 52-week-high closeness and its inverse ("buy the dip").

Signal (causal, as-of bar ``t``):

    near_52w_high[t] = close[t] / max(high[t - 251 .. t])

Two cross-sectional strategies share the same signal and eligibility gate:

- ``near_52wh``: ranks highest by ``near_52w_high`` (closest to 52-week high).
- ``buy_the_dip_52wh``: ranks highest by ``1 - near_52w_high`` (furthest below
  52-week high — the "buy the dip" side tested on Indian equities).

Both require a tradeable 252-session span via
:func:`screener.tradeable.tradeable_span` so stale or zero-volume stubs cannot
pollute the extreme deciles, and mask cross-sectional scores to dated
membership windows via :meth:`PrepareCtx.mask_rank_reference`.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

from screener.strategies.spec import (
    DEFAULT_STRATEGY_PROFILE,
    PrepareCtx,
    register_expression_strategy,
)
from screener.tradeable import tradeable_span

WINDOW_52W = 252


def closeness_to_52w_high(
    close: pd.Series,
    high: pd.Series,
    volume: pd.Series | None = None,
    *,
    window: int = WINDOW_52W,
) -> pd.Series:
    """Return causal ``close / rolling_max(high, window)`` on tradeable bars."""
    close_f = close.astype(float)
    high_f = high.astype(float)
    rolling_high = high_f.rolling(window, min_periods=window).max()
    ratio = close_f / rolling_high.where(rolling_high > 0.0)
    live = tradeable_span(close_f, volume, window=window)
    return ratio.where(live & np.isfinite(ratio) & (ratio > 0.0))


def _prepare_52wh(*, invert: bool) -> Callable[[PrepareCtx], dict[str, pd.DataFrame]]:
    def prepare(ctx: PrepareCtx) -> dict[str, pd.DataFrame]:
        scores: dict[str, pd.Series] = {}
        out: dict[str, pd.DataFrame] = {}
        for tv, bars in ctx.bars_by_tv.items():
            if bars is None or bars.empty:
                out[tv] = bars
                continue
            frame = bars.copy()
            near = closeness_to_52w_high(
                frame["close"],
                frame["high"],
                frame.get("volume"),
                window=WINDOW_52W,
            )
            frame["near_52w_high"] = near
            frame["dip_from_52w_high"] = 1.0 - near
            scores[tv] = (1.0 - near) if invert else near
            out[tv] = frame
        if not scores:
            return out
        masked = ctx.mask_rank_reference(pd.DataFrame(scores))
        for tv, frame in out.items():
            if frame is not None and not frame.empty and tv in masked.columns:
                frame["rank_score"] = masked[tv].reindex(frame.index)
        return out

    return prepare


def _lookback_52w() -> int:
    # 252-bar rolling high plus a few sessions of slack for holidays/warm-up.
    return WINDOW_52W + 8


register_expression_strategy(
    "near_52wh",
    entry="near_52w_high > 0",
    exit=None,
    prepare_bars=_prepare_52wh(invert=False),
    required_lookback=_lookback_52w,
    profile=DEFAULT_STRATEGY_PROFILE,
)

register_expression_strategy(
    "buy_the_dip_52wh",
    entry="near_52w_high > 0",
    exit=None,
    prepare_bars=_prepare_52wh(invert=True),
    required_lookback=_lookback_52w,
    profile=DEFAULT_STRATEGY_PROFILE,
)
