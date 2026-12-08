from __future__ import annotations

from tradingview_screener import col

from screener.criteria import criterion
from screener.vendor_columns import DIVIDEND_YIELD_COLUMN


@criterion("cheap_quality")
def cheap_quality() -> list:
    return [
        col("price_earnings_ttm") > 0,
        col("price_earnings_ttm") <= 20,
        col("return_on_equity") > 15,
        col("debt_to_equity") < 1,
        col("EMA20") > col("EMA200"),
    ]


@criterion("dividend")
def dividend() -> list:
    return [
        col(DIVIDEND_YIELD_COLUMN) > 3,
        col("price_earnings_ttm") > 0,
        col("price_earnings_ttm") <= 25,
        col("debt_to_equity") < 1.5,
    ]


@criterion("quality")
def quality() -> list:
    return [
        col("return_on_equity") > 15,
        col("debt_to_equity") < 1,
    ]


@criterion("undervalued")
def undervalued() -> list:
    return [
        col("price_earnings_ttm") > 0,
        col("price_earnings_ttm") <= 12,
        col("volume") > col("average_volume_10d_calc"),
    ]


@criterion("value")
def value() -> list:
    return [
        col("price_earnings_ttm") > 0,
        col("price_earnings_ttm") <= 20,
    ]
