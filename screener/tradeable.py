from __future__ import annotations

import pandas as pd

MIN_TRADEABLE_PRICE = 0.01

MIN_TRADED_FRACTION = 0.5


def _numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").astype(float)


def _traded_fraction_ok(
    volume: pd.Series | None,
    *,
    span: int,
    skip: int,
) -> pd.Series | None:
    if volume is None:
        return None
    traded = (_numeric(volume) > 0).astype(float)
    fraction = traded.shift(skip).rolling(max(int(span), 1)).mean()
    return fraction >= MIN_TRADED_FRACTION


def tradeable_window(
    close: pd.Series,
    volume: pd.Series | None = None,
    *,
    lookback: int,
    skip: int = 0,
) -> pd.Series:
    prices = _numeric(close)
    eligible = (prices.shift(skip) >= MIN_TRADEABLE_PRICE) & (
        prices.shift(lookback) >= MIN_TRADEABLE_PRICE
    )
    traded = _traded_fraction_ok(volume, span=int(lookback) - int(skip), skip=int(skip))
    if traded is None:
        return eligible
    return eligible & traded


def tradeable_span(
    close: pd.Series,
    volume: pd.Series | None = None,
    *,
    window: int,
) -> pd.Series:
    prices = _numeric(close)
    span = max(int(window), 1)
    eligible = prices.rolling(span).min() >= MIN_TRADEABLE_PRICE
    traded = _traded_fraction_ok(volume, span=span, skip=0)
    if traded is None:
        return eligible
    return eligible & traded


__all__ = [
    "MIN_TRADEABLE_PRICE",
    "MIN_TRADED_FRACTION",
    "tradeable_span",
    "tradeable_window",
]
