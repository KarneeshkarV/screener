from __future__ import annotations

import pandas as pd

from screener.strategies.plugins.low_volatility import realized_volatility
from screener.strategies.plugins.momentum_12_1 import momentum_12_1_score
from screener.strategies.spec import (
    DEFAULT_STRATEGY_PROFILE,
    PrepareCtx,
    register_expression_strategy,
)

_MOM_WEIGHT = 0.5
_VOL_WEIGHT = 0.5


def _prepare_combo(ctx: PrepareCtx) -> dict[str, pd.DataFrame]:
    mom_by_tv: dict[str, pd.Series] = {}
    vol_by_tv: dict[str, pd.Series] = {}
    for tv, bars in ctx.bars_by_tv.items():
        if bars is None or bars.empty:
            continue
        mom_by_tv[tv] = momentum_12_1_score(
            bars["close"], bars["volume"] if "volume" in bars.columns else None
        )
        vol_by_tv[tv] = realized_volatility(bars["close"])

    out: dict[str, pd.DataFrame] = {tv: bars for tv, bars in ctx.bars_by_tv.items()}
    if not mom_by_tv:
        return out

    mom_df = ctx.mask_rank_reference(pd.DataFrame(mom_by_tv))
    invvol_df = ctx.mask_rank_reference(-pd.DataFrame(vol_by_tv))
    mom_pct = mom_df.rank(axis=1, pct=True)
    invvol_pct = invvol_df.rank(axis=1, pct=True)
    blended = _MOM_WEIGHT * mom_pct + _VOL_WEIGHT * invvol_pct

    for tv, bars in ctx.bars_by_tv.items():
        if bars is None or bars.empty:
            continue
        frame = bars.copy()
        frame["mom_12_1"] = mom_by_tv[tv]
        frame["vol_252"] = vol_by_tv[tv]
        frame["rank_score"] = blended[tv].reindex(frame.index)
        out[tv] = frame
    return out


def _combo_lookback() -> int:
    return 253


register_expression_strategy(
    "mom_lowvol_combo",
    entry="mom_12_1 > 0 and vol_252 > 0",
    exit=None,
    prepare_bars=_prepare_combo,
    required_lookback=_combo_lookback,
    profile=DEFAULT_STRATEGY_PROFILE,
)
