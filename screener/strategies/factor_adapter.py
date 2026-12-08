from __future__ import annotations

import pandas as pd

from screener.factors import PriceScoreSpec, score_bars
from screener.strategies.spec import LookbackFn, PrepareBarsFn, PrepareCtx


def make_rank_score_prepare(spec: PriceScoreSpec) -> PrepareBarsFn:

    def _prepare(ctx: PrepareCtx) -> dict[str, pd.DataFrame]:
        out: dict[str, pd.DataFrame] = {}
        for tv, bars in ctx.bars_by_tv.items():
            if bars is None or bars.empty:
                out[tv] = bars
                continue
            frame = bars.copy()
            score = score_bars(spec, frame)
            if spec.aux_column:
                frame[spec.aux_column] = score
            frame["rank_score"] = score
            out[tv] = frame
        return out

    return _prepare


def make_rank_score_lookback(spec: PriceScoreSpec) -> LookbackFn:

    def _lookback() -> int:
        return spec.required_lookback

    return _lookback


__all__ = ["make_rank_score_lookback", "make_rank_score_prepare"]
