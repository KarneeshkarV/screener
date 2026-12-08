from __future__ import annotations

import math

import pandas as pd


def numeric(df: pd.DataFrame, column: str) -> pd.Series:
    if column not in df.columns:
        return pd.Series(float("nan"), index=df.index, dtype=float)
    return pd.to_numeric(df[column], errors="coerce")


def percentile(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").rank(pct=True).fillna(0)


def log_percentile(series: pd.Series) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce").clip(lower=0)
    return percentile(values.add(1).map(math.log))


def inv_percentile(
    series: pd.Series,
    *,
    positive_only: bool = False,
    lower_bound: float | None = None,
) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce")
    if positive_only:
        values = values.where(values > 0)
    if lower_bound is not None:
        values = values.where(values >= lower_bound)
    return values.rank(ascending=False, pct=True).fillna(0)


def clip_scale(
    series: pd.Series,
    *,
    low: float,
    high: float,
) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce")
    span = high - low
    if span <= 0:
        raise ValueError("clip_scale requires high > low")
    return ((values.clip(lower=low, upper=high) - low) / span).fillna(0)


def rsi_quality(
    rsi: pd.Series, *, center: float = 60.0, half_width: float = 40.0
) -> pd.Series:
    values = pd.to_numeric(rsi, errors="coerce")
    return (1 - ((values - center).abs() / half_width)).clip(lower=0, upper=1).fillna(0)


def momentum_change(change: pd.Series) -> pd.Series:
    values = pd.to_numeric(change, errors="coerce")
    return ((values.clip(lower=-5, upper=10) + 5) / 15).fillna(0)


def rvol_surge(rvol: pd.Series, change: pd.Series) -> pd.Series:
    values = pd.to_numeric(rvol, errors="coerce")
    ranked = values.rank(pct=True)
    return ranked.where(values.notna(), momentum_change(change)).fillna(0)


def overextension_penalty(
    close: pd.Series,
    ema20: pd.Series,
    *,
    start: float = 0.12,
    span: float = 0.25,
) -> pd.Series:
    extension = ((close - ema20) / ema20).fillna(0)
    return ((extension - start).clip(lower=0) / span).clip(upper=1)


def liquidity_from_dollar_volume(volume: pd.Series, close: pd.Series) -> pd.Series:
    return log_percentile(pd.to_numeric(volume, errors="coerce") * close)


def trend_stack_strength(
    close: pd.Series,
    ema5: pd.Series,
    ema20: pd.Series,
    ema100: pd.Series,
    ema200: pd.Series,
) -> pd.Series:
    trend_spread = (
        ((ema5 - ema20) / close)
        + ((ema20 - ema100) / close)
        + ((ema100 - ema200) / close)
    ).clip(lower=0, upper=0.35)
    return percentile(trend_spread)


def proximity_to_high(close: pd.Series, high_52w: pd.Series) -> pd.Series:
    ratio = (close / high_52w.where(high_52w != 0)).clip(lower=0, upper=1)
    return ratio.fillna(0)


def above_flag(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    a = pd.to_numeric(numerator, errors="coerce")
    b = pd.to_numeric(denominator, errors="coerce")
    return (a > b).astype(float).fillna(0.0)


__all__ = [
    "above_flag",
    "clip_scale",
    "inv_percentile",
    "liquidity_from_dollar_volume",
    "log_percentile",
    "momentum_change",
    "numeric",
    "overextension_penalty",
    "percentile",
    "proximity_to_high",
    "rsi_quality",
    "rvol_surge",
    "trend_stack_strength",
]
