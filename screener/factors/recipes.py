from __future__ import annotations

import numpy as np
import pandas as pd

from screener.factors import BarFeatures, price_score
from screener.indicators.plugins.heikin_ashi import heikin_ashi_ohlc
from screener.indicators.plugins.rsi import rsi as _wilder_rsi
from screener.tradeable import (
    MIN_TRADEABLE_PRICE,
    MIN_TRADED_FRACTION,
    tradeable_span,
    tradeable_window,
)

MOMENTUM_LOOKBACK = 252
MOMENTUM_SKIP = 21

HA_STREAK_MIN = 3

RSI_PERIOD = 14
RVOL_WINDOW = 10
PERF_Y_LOOKBACK = 252
#: The 52-week high window: one year of trading sessions.
HIGH_52W_LOOKBACK = 252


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


def dist_from_52w_high(
    close: pd.Series,
    volume: pd.Series | None = None,
    *,
    lookback: int = HIGH_52W_LOOKBACK,
) -> pd.Series:
    """Percent below the trailing ``lookback``-session closing high, ``<= 0``.

    ``(close[t] / max(close[t-lookback+1 : t]) - 1) * 100``: 0 means the name
    closes at its own one-year high, -25 means it sits 25% below it. Larger is
    nearer the high, so a descending rank selects the names closest to their
    high - the George-Hwang (2004) 52-week high factor.

    The rolling max reads *every* close in the window, so the tradeability gate
    is :func:`screener.tradeable.tradeable_span` rather than ``tradeable_window``
    - one stub quote anywhere inside the window would set a fake high and make a
    real stock look depressed. NaN means ineligible and is never filled.
    """
    values = pd.to_numeric(close, errors="coerce").astype(float)
    high = values.rolling(int(lookback), min_periods=int(lookback)).max()
    distance = (values / high.where(high > 0) - 1.0) * 100.0
    return distance.where(tradeable_span(values, volume, window=lookback))


@price_score(
    "dist_from_52w_high",
    required_lookback=HIGH_52W_LOOKBACK,
    description=(
        "Percent below the trailing 252-session closing high, <= 0: the "
        "George-Hwang 52-week high factor (0 = at the high)"
    ),
    aux_column="dist_from_52w_high",
    # Every real close gives a value in (-100, 0], so the floor only rules out
    # the NaN of an untradeable window - there is no level a name must clear to
    # be ranked, which is the point of a pure cross-sectional sort.
    eligible_above=-100.0,
)
def score_dist_from_52w_high(features: BarFeatures) -> pd.Series:
    return dist_from_52w_high(features.close, features.volume)


__all__ = [
    "HA_STREAK_MIN",
    "HIGH_52W_LOOKBACK",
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
    "dist_from_52w_high",
    "relative_volume_10d",
    "rsi_14",
    "score_ha_momentum",
    "score_momentum_12_1",
    "score_perf_y",
    "score_dist_from_52w_high",
    "score_relative_volume_10d",
    "score_rsi_14",
    "tradeable_momentum_window",
]
