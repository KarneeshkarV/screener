from __future__ import annotations

from typing import Literal, cast, overload

import numpy as np
import pandas as pd


@overload
def _restore(
    template: pd.Series, values: np.ndarray, *, name: str | None = None
) -> pd.Series: ...


@overload
def _restore(
    template: pd.DataFrame, values: np.ndarray, *, name: str | None = None
) -> pd.DataFrame: ...


def _restore(
    template: pd.Series | pd.DataFrame,
    values: np.ndarray,
    *,
    name: str | None = None,
) -> pd.Series | pd.DataFrame:
    if isinstance(template, pd.Series):
        return pd.Series(values, index=template.index, name=name or template.name)
    return pd.DataFrame(values, index=template.index, columns=template.columns)


@overload
def true_range(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    *,
    first_bar: Literal["high_low", "nan"] = "high_low",
) -> pd.Series: ...


@overload
def true_range(
    high: pd.DataFrame,
    low: pd.DataFrame,
    close: pd.DataFrame,
    *,
    first_bar: Literal["high_low", "nan"] = "high_low",
) -> pd.DataFrame: ...


def true_range(
    high: pd.Series | pd.DataFrame,
    low: pd.Series | pd.DataFrame,
    close: pd.Series | pd.DataFrame,
    *,
    first_bar: Literal["high_low", "nan"] = "high_low",
) -> pd.Series | pd.DataFrame:
    prev_close = close.shift(1)
    ranges = np.stack(
        [
            (high - low).abs().to_numpy(dtype=float),
            (high - prev_close).abs().to_numpy(dtype=float),
            (low - prev_close).abs().to_numpy(dtype=float),
        ]
    )
    values = (
        np.fmax.reduce(ranges) if first_bar == "high_low" else np.maximum.reduce(ranges)
    )
    return _restore(close, values, name="true_range")


@overload
def _wilder_rma(values: pd.Series, period: int) -> pd.Series: ...


@overload
def _wilder_rma(values: pd.DataFrame, period: int) -> pd.DataFrame: ...


def _wilder_rma(
    values: pd.Series | pd.DataFrame, period: int
) -> pd.Series | pd.DataFrame:
    array = values.to_numpy(dtype=float)
    observed = ~np.isnan(array)
    count = np.cumsum(observed, axis=0)
    seeded = np.where(count > period, array, np.nan)
    np.copyto(
        seeded,
        np.nancumsum(array, axis=0) / period,
        where=observed & (count == period),
    )
    return _restore(values, seeded).ewm(alpha=1.0 / period, adjust=False).mean()


@overload
def wilder_rsi(
    close: pd.Series, period: int = 14, *, min_periods: int = 0
) -> pd.Series: ...


@overload
def wilder_rsi(
    close: pd.DataFrame, period: int = 14, *, min_periods: int = 0
) -> pd.DataFrame: ...


def wilder_rsi(
    close: pd.Series | pd.DataFrame,
    period: int = 14,
    *,
    min_periods: int = 0,
) -> pd.Series | pd.DataFrame:
    delta = close.diff()
    gains = delta.clip(lower=0.0)
    losses = -delta.clip(upper=0.0)
    avg_gain = _wilder_rma(gains, period)
    avg_loss = _wilder_rma(losses, period)
    if min_periods > 0:
        enough = (delta.notna().cumsum() >= min_periods).to_numpy()
        avg_gain = avg_gain.where(enough)
        avg_loss = avg_loss.where(enough)
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    result = 100.0 - (100.0 / (1.0 + rs))
    # Pine ``down == 0 ? 100``: a window with no losses is 100, flat or not.
    condition = ~((avg_loss == 0.0) & avg_gain.notna())
    if isinstance(result, pd.Series):
        return result.where(cast(pd.Series, condition), 100.0)
    return result.where(cast(pd.DataFrame, condition), 100.0)


@overload
def wilder_atr(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    period: int = 14,
    *,
    min_periods: int = 0,
    first_bar: Literal["high_low", "nan"] = "high_low",
) -> pd.Series: ...


@overload
def wilder_atr(
    high: pd.DataFrame,
    low: pd.DataFrame,
    close: pd.DataFrame,
    period: int = 14,
    *,
    min_periods: int = 0,
    first_bar: Literal["high_low", "nan"] = "high_low",
) -> pd.DataFrame: ...


def wilder_atr(
    high: pd.Series | pd.DataFrame,
    low: pd.Series | pd.DataFrame,
    close: pd.Series | pd.DataFrame,
    period: int = 14,
    *,
    min_periods: int = 0,
    first_bar: Literal["high_low", "nan"] = "high_low",
) -> pd.Series | pd.DataFrame:
    ranges: pd.Series | pd.DataFrame
    if (
        isinstance(high, pd.Series)
        and isinstance(low, pd.Series)
        and isinstance(close, pd.Series)
    ):
        ranges = true_range(high, low, close, first_bar=first_bar)
    else:
        ranges = true_range(
            cast(pd.DataFrame, high),
            cast(pd.DataFrame, low),
            cast(pd.DataFrame, close),
            first_bar=first_bar,
        )
    smoothed = _wilder_rma(ranges, period)
    if min_periods > 0:
        enough = (ranges.notna().cumsum() >= min_periods).to_numpy()
        smoothed = smoothed.where(enough)
    return smoothed


def on_balance_volume(close: pd.DataFrame, volume: pd.DataFrame) -> pd.DataFrame:
    differences = close.diff().to_numpy(dtype=float)
    volumes = volume.to_numpy(dtype=float)
    direction = np.where(differences > 0.0, 1.0, np.where(differences < 0.0, -1.0, 0.0))
    flow = direction * volumes
    flow[~np.isfinite(flow)] = 0.0
    return pd.DataFrame(
        np.cumsum(flow, axis=0), index=close.index, columns=close.columns
    )


__all__ = ["on_balance_volume", "true_range", "wilder_atr", "wilder_rsi"]
