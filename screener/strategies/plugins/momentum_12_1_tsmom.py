from __future__ import annotations

import math

import pandas as pd

from screener.strategies.plugins.low_volatility import realized_volatility
from screener.strategies.plugins.momentum_12_1 import ENTRY_PURE, momentum_12_1_score
from screener.strategies.spec import (
    DEFAULT_STRATEGY_PROFILE,
    PrepareCtx,
    register_expression_strategy,
)
from screener.tradeable import tradeable_window

_XS_TOP = 20
_TS_WINDOWS = {"tsmom_12": 252, "tsmom_6": 126, "tsmom_3": 63, "tsmom_1": 21}

ENTRY_TSMOM = f"{ENTRY_PURE} and mom_xs_rank <= {_XS_TOP} and tsmom_12 > 0"


def trailing_return(
    close: pd.Series, volume: pd.Series | None, lookback: int
) -> pd.Series:
    values = pd.to_numeric(close, errors="coerce").astype(float)
    raw = values / values.shift(lookback) - 1.0
    return raw.where(tradeable_window(values, volume, lookback=lookback))


def _prepare_tsmom(ctx: PrepareCtx) -> dict[str, pd.DataFrame]:
    out: dict[str, pd.DataFrame] = dict(ctx.bars_by_tv)
    frames: dict[str, pd.DataFrame] = {}
    for tv, bars in ctx.bars_by_tv.items():
        if bars is None or bars.empty:
            continue
        frame = bars.copy()
        volume = frame["volume"] if "volume" in frame.columns else None
        frame["mom_12_1"] = momentum_12_1_score(frame["close"], volume)
        for column, lookback in _TS_WINDOWS.items():
            frame[column] = trailing_return(frame["close"], volume, lookback)
        frame["vol_252"] = realized_volatility(frame["close"], volume)
        annual_vol = frame["vol_252"] * math.sqrt(252)
        frame["tsmom_12_vol"] = (frame["tsmom_12"] / annual_vol).where(annual_vol > 0)
        frame["rank_score"] = frame["mom_12_1"]
        frames[tv] = frame
    if not frames:
        return out

    mom = ctx.mask_rank_reference(
        pd.DataFrame({tv: frame["mom_12_1"] for tv, frame in frames.items()})
    )
    xs_rank = mom.rank(axis=1, ascending=False, method="min")
    for tv, frame in frames.items():
        frame["mom_xs_rank"] = xs_rank[tv].reindex(frame.index)
        out[tv] = frame
    return out


def _tsmom_lookback() -> int:
    return max(_TS_WINDOWS.values()) + 1


register_expression_strategy(
    "momentum_12_1_tsmom",
    entry=ENTRY_TSMOM,
    exit=None,
    prepare_bars=_prepare_tsmom,
    required_lookback=_tsmom_lookback,
    profile=DEFAULT_STRATEGY_PROFILE,
)
