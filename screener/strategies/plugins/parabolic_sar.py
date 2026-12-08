from __future__ import annotations

import numpy as np
import pandas as pd

from screener.indicators.plugins.sar import sar as _sar
from screener.strategies import bar_column_recipes as _cols
from screener.strategies.spec import (
    DEFAULT_STRATEGY_PROFILE,
    register_expression_strategy,
)
from screener.strategies.trades import ResearchTrade, _walk


def strat_parabolic_sar(df: pd.DataFrame) -> list[ResearchTrade]:
    hi = df["high"].to_numpy(dtype=float)
    lo = df["low"].to_numpy(dtype=float)
    cl = df["close"].to_numpy(dtype=float)

    real_sar = _sar(hi, lo, cl)

    below = real_sar < cl
    below_prev = np.concatenate(([False], below[:-1]))

    entries = (~below_prev) & below
    exits = below_prev & (~below)

    return _walk(entries, exits, cl, df["date"].values)


register_expression_strategy(
    "parabolic_sar",
    entry="crossunder(sar, close)",
    exit="crossover(sar, close)",
    bar_columns={"sar": _cols.parabolic_sar},
    profile=DEFAULT_STRATEGY_PROFILE,
)
