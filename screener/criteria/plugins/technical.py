from __future__ import annotations

from tradingview_screener import col

from screener.criteria import combine, criterion


@criterion("breakout")
def near_52w_breakout() -> list:
    return [
        col("close").above_pct("price_52_week_high", 0.9),
        col("volume") > col("average_volume_10d_calc"),
    ]


@criterion("above_avg_volume")
def above_average_volume() -> list:
    return [
        col("volume") > col("average_volume_10d_calc"),
    ]


@criterion("ema")
def ema_bullish_stack() -> list:
    return [
        col("EMA5") > col("EMA20"),
        col("EMA20") > col("EMA100"),
        col("EMA100") > col("EMA200"),
        col("EMA200") > 0,
    ]


@criterion("ema_breakout")
def ema_with_breakout() -> list:
    return combine(ema_bullish_stack, near_52w_breakout)()


@criterion("intraday_breakout")
def intraday_breakout() -> list:
    return [
        col("close").above_pct("price_52_week_high", 0.97),
        col("relative_volume_10d_calc") >= 2.0,
        col("change") >= 1.5,
        col("EMA5") > col("EMA20"),
    ]


@criterion("intraday_momentum")
def intraday_momentum() -> list:
    return [
        col("relative_volume_10d_calc") >= 1.5,
        col("volume") >= 200_000,
        col("close") >= col("EMA20"),
        col("EMA20") > col("EMA200"),
        col("RSI") >= 55,
        col("RSI") <= 80,
        col("change") >= 1.0,
    ]


@criterion("momentum_value")
def momentum_value() -> list:
    return [
        col("price_earnings_ttm") > 0,
        col("price_earnings_ttm") <= 25,
        col("RSI") >= 50,
        col("RSI") <= 70,
        col("EMA5") > col("EMA20"),
        col("EMA20") > col("EMA200"),
    ]


@criterion("momentum_12_1")
def momentum_12_1() -> list:
    return [
        col("Perf.Y") > col("Perf.1M"),
    ]


@criterion("momentum_12_1_ema10")
def momentum_12_1_ema10() -> list:
    return momentum_12_1()


@criterion("mark_minervini")
def mark_minervini() -> list:
    return [
        col("close") > col("SMA150"),
        col("close") > col("SMA200"),
        col("SMA150") > col("SMA200"),
        col("SMA50") > col("SMA150"),
        col("SMA50") > col("SMA200"),
        col("close") > col("SMA50"),
        col("close").above_pct("price_52_week_low", 1.3),
        col("close").above_pct("price_52_week_high", 0.75),
    ]


@criterion("near_52_high")
def near_52_week_high() -> list:
    return [
        col("close").between_pct("price_52_week_high", 0.8, 1),
        col("close") < col("price_52_week_high"),
    ]
