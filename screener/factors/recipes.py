from __future__ import annotations

import numpy as np
import pandas as pd

from screener.factors import BarFeatures, price_score
from screener.indicators.plugins.heikin_ashi import heikin_ashi_ohlc
from screener.indicators.plugins.rsi import rsi as _wilder_rsi
from screener.tradeable import (
    MIN_TRADEABLE_PRICE,
    MIN_TRADED_FRACTION,
    tradeable_window,
)

MOMENTUM_LOOKBACK = 252
MOMENTUM_SKIP = 21

HA_STREAK_MIN = 3

RSI_PERIOD = 14
RVOL_WINDOW = 10
PERF_Y_LOOKBACK = 252


def tradeable_momentum_window(
    close: pd.Series,
    volume: pd.Series | None,
    *,
    lookback: int = MOMENTUM_LOOKBACK,
    skip: int = MOMENTUM_SKIP,
) -> pd.Series:
    return tradeable_window(close, volume, lookback=lookback, skip=skip)


def momentum_12_1(
    close: pd.Series,
    volume: pd.Series | None = None,
    *,
    lookback: int = MOMENTUM_LOOKBACK,
    skip: int = MOMENTUM_SKIP,
) -> pd.Series:
    values = pd.to_numeric(close, errors="coerce").astype(float)
    raw = values.shift(skip) / values.shift(lookback) - 1.0
    return raw.where(
        tradeable_momentum_window(values, volume, lookback=lookback, skip=skip)
    )


@price_score(
    "momentum_12_1",
    required_lookback=MOMENTUM_LOOKBACK,
    description="Jegadeesh-Titman 12-1 momentum: close[t-21]/close[t-252] - 1",
    aux_column="mom_12_1",
    eligible_above=0.0,
)
def score_momentum_12_1(features: BarFeatures) -> pd.Series:
    return momentum_12_1(features.close, features.volume)


def ha_momentum(
    open_: pd.Series,
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    volume: pd.Series | None = None,
    *,
    lookback: int = MOMENTUM_LOOKBACK,
    skip: int = MOMENTUM_SKIP,
    min_streak: int = HA_STREAK_MIN,
) -> pd.Series:
    op = np.asarray(pd.to_numeric(open_, errors="coerce"), dtype=np.float64)
    hi = np.asarray(pd.to_numeric(high, errors="coerce"), dtype=np.float64)
    lo = np.asarray(pd.to_numeric(low, errors="coerce"), dtype=np.float64)
    cl = np.asarray(pd.to_numeric(close, errors="coerce"), dtype=np.float64)

    ha_open, _ha_high, ha_low, ha_close = heikin_ashi_ohlc(op, hi, lo, cl)
    bullish = pd.Series((ha_close > ha_open) & (ha_open == ha_low), index=close.index)
    running = bullish.cumsum()
    streak = running - running.where(~bullish).ffill().fillna(0)
    confirmed = streak >= min_streak

    mom = momentum_12_1(close, volume, lookback=lookback, skip=skip)
    return mom.where(confirmed)


@price_score(
    "ha_momentum",
    required_lookback=MOMENTUM_LOOKBACK,
    description=(
        "12-1 momentum, ranked only while Heikin-Ashi confirms an active "
        f"uptrend ({HA_STREAK_MIN}+ consecutive bullish HA candles)"
    ),
    aux_column="ha_mom_12_1",
    eligible_above=0.0,
)
def score_ha_momentum(features: BarFeatures) -> pd.Series:
    if features.open is None or features.high is None or features.low is None:
        return pd.Series(np.nan, index=features.close.index, dtype=float)
    return ha_momentum(
        features.open,
        features.high,
        features.low,
        features.close,
        features.volume,
    )


def rsi_14(close: pd.Series, *, period: int = RSI_PERIOD) -> pd.Series:
    values = pd.to_numeric(close, errors="coerce").astype(float)
    if values.empty:
        return values
    return pd.Series(
        _wilder_rsi(values.to_numpy(dtype=float), period),
        index=values.index,
        dtype=float,
    )


def relative_volume_10d(volume: pd.Series, *, window: int = RVOL_WINDOW) -> pd.Series:
    values = pd.to_numeric(volume, errors="coerce").astype(float)
    average = values.rolling(window).mean()
    return values / average.where(average > 0)


def perf_y(
    close: pd.Series,
    volume: pd.Series | None = None,
    *,
    lookback: int = PERF_Y_LOOKBACK,
) -> pd.Series:
    values = pd.to_numeric(close, errors="coerce").astype(float)
    raw = (values / values.shift(lookback) - 1.0) * 100.0
    return raw.where(tradeable_window(values, volume, lookback=lookback))


@price_score(
    "rsi_14",
    required_lookback=RSI_PERIOD,
    description="Wilder RSI(14) on bars, 0-100, replacing the TradingView RSI column",
    aux_column="rsi_14",
)
def score_rsi_14(features: BarFeatures) -> pd.Series:
    return rsi_14(features.close)


@price_score(
    "relative_volume_10d",
    required_lookback=RVOL_WINDOW,
    description="Volume over its trailing 10-session average, as a ratio",
    aux_column="rvol_10d",
)
def score_relative_volume_10d(features: BarFeatures) -> pd.Series:
    if features.volume is None:
        return pd.Series(np.nan, index=features.close.index, dtype=float)
    return relative_volume_10d(features.volume)


@price_score(
    "perf_y",
    required_lookback=PERF_Y_LOOKBACK,
    description="Trailing 252-session return in percent, replacing Perf.Y",
    aux_column="perf_y",
)
def score_perf_y(features: BarFeatures) -> pd.Series:
    return perf_y(features.close, features.volume)


__all__ = [
    "HA_STREAK_MIN",
    "MIN_TRADEABLE_PRICE",
    "MIN_TRADED_FRACTION",
    "MOMENTUM_LOOKBACK",
    "MOMENTUM_SKIP",
    "PERF_Y_LOOKBACK",
    "RSI_PERIOD",
    "RVOL_WINDOW",
    "ha_momentum",
    "momentum_12_1",
    "perf_y",
    "relative_volume_10d",
    "rsi_14",
    "score_ha_momentum",
    "score_momentum_12_1",
    "score_perf_y",
    "score_relative_volume_10d",
    "score_rsi_14",
    "tradeable_momentum_window",
]
