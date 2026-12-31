from __future__ import annotations

import pandas as pd

from screener.factors.recipes import MOMENTUM_LOOKBACK
from screener.strategies.plugins.calm_momentum import (
    SEASONED_MIN_BARS,
    log_volatility,
    printed_closes,
    seasoned,
    skip_month_momentum,
)
from screener.strategies.spec import (
    DEFAULT_STRATEGY_PROFILE,
    PrepareCtx,
    register_expression_strategy,
)

LOOKBACKS = (MOMENTUM_LOOKBACK, 126)
VOL_WINDOW = 252
VOL_MIN_BARS = 200
Z_CLIP = 3
LOWEST_SCORE = -Z_CLIP * len(LOOKBACKS)


def clipped_zscore(values: pd.DataFrame) -> pd.DataFrame:
    centered = values.sub(values.mean(axis=1), axis=0)
    return centered.div(values.std(axis=1), axis=0).clip(-Z_CLIP, Z_CLIP)


def _prepare_nse_momentum_score(ctx: PrepareCtx) -> dict[str, pd.DataFrame]:
    out = dict(ctx.bars_by_tv)
    live = {tv: bars for tv, bars in out.items() if bars is not None and not bars.empty}
    if not live:
        return out
    close = printed_closes(live)
    volatility = log_volatility(close, VOL_WINDOW, min_periods=VOL_MIN_BARS)
    eligible = ctx.mask_reference_universe(
        volatility.where(seasoned(close) & (volatility > 0))
    )
    long, short = (
        clipped_zscore(skip_month_momentum(close, lookback) / eligible)
        for lookback in LOOKBACKS
    )
    score = long + short
    for tv, bars in live.items():
        frame = bars.copy()
        frame["nse_score"] = score[tv].reindex(frame.index)
        frame["rank_score"] = frame["nse_score"]
        out[tv] = frame
    return out


register_expression_strategy(
    "nse_momentum_score",
    entry=f"nse_score >= {LOWEST_SCORE}",
    exit=None,
    prepare_bars=_prepare_nse_momentum_score,
    required_lookback=lambda: SEASONED_MIN_BARS - 1,
    profile=DEFAULT_STRATEGY_PROFILE,
)
