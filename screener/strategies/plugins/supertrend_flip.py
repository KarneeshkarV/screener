from __future__ import annotations

from screener.strategies.spec import register_expression_strategy

register_expression_strategy(
    "supertrend_flip",
    entry="supertrend(10, 3.0) < 0",
    exit="supertrend(10, 3.0) > 0",
)
