from __future__ import annotations

from screener.strategies.spec import (
    StrategyProfile,
    register_expression_strategy,
)

_PROFILE = StrategyProfile(tv_prefilter="above_avg_volume")

register_expression_strategy(
    "breakout",
    entry="close >= highest(close, 252) * 0.9 and volume > sma(volume, 10)",
    exit=None,
    profile=_PROFILE,
)
