from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, cast

import pandas as pd

from screener.tradeable import tradeable_window

RS_RATIO_WINDOW = 55
RS_RANK_WINDOW = 252
RS_SPREAD_WINDOW = 63


def relative_strength_ratio(
    stock_close: pd.Series,
    benchmark_close: pd.Series,
    *,
    stock_volume: pd.Series | None = None,
    window: int = RS_RATIO_WINDOW,
) -> pd.Series:
    aligned = pd.concat(
        [stock_close.astype(float), benchmark_close.astype(float)],
        axis=1,
        join="inner",
    ).dropna()
    aligned.columns = ["stock", "benchmark"]
    stock_ret = aligned["stock"] / aligned["stock"].shift(window)
    bench_ret = aligned["benchmark"] / aligned["benchmark"].shift(window)
    rs = ((stock_ret / bench_ret) - 1.0) * 100.0
    volume = None if stock_volume is None else stock_volume.reindex(aligned.index)
    rs = rs.where(tradeable_window(aligned["stock"], volume, lookback=window))
    rs.name = f"rs_{window}"
    return rs


def relative_strength_rank(
    closes_by_symbol: Mapping[str, pd.Series],
    *,
    volumes_by_symbol: Mapping[str, pd.Series] | None = None,
    window: int = RS_RANK_WINDOW,
    mask_rank_reference: Callable[[pd.DataFrame], pd.DataFrame] | None = None,
) -> pd.DataFrame:
    returns: dict[str, pd.Series] = {}
    for symbol, close in closes_by_symbol.items():
        if close is None or close.empty:
            continue
        values = close.astype(float)
        raw = values / values.shift(window) - 1.0
        volume = None if volumes_by_symbol is None else volumes_by_symbol.get(symbol)
        if volume is not None:
            volume = volume.reindex(values.index)
        returns[symbol] = raw.where(tradeable_window(values, volume, lookback=window))
    if not returns:
        return pd.DataFrame()
    reference = pd.DataFrame(returns)
    if mask_rank_reference is not None:
        reference = mask_rank_reference(reference)
    return reference.rank(axis=1, pct=True) * 100.0


def relative_strength_spread(
    stock_close: pd.Series,
    benchmark_close: pd.Series | None,
    *,
    stock_volume: pd.Series | None = None,
    window: int = RS_SPREAD_WINDOW,
) -> float | None:
    if benchmark_close is None or benchmark_close.empty:
        return None
    aligned = pd.concat(
        [stock_close.astype(float), benchmark_close.astype(float)],
        axis=1,
        join="inner",
    ).dropna()
    if len(aligned) <= window:
        return None
    volume = None if stock_volume is None else stock_volume.reindex(aligned.index)
    gate = tradeable_window(aligned.iloc[:, 0], volume, lookback=window)
    if not bool(gate.iloc[-1]):
        return None
    stock_ret = (aligned.iloc[-1, 0] / aligned.iloc[-1 - window, 0] - 1.0) * 100.0
    bench_ret = (aligned.iloc[-1, 1] / aligned.iloc[-1 - window, 1] - 1.0) * 100.0
    return float(cast(Any, stock_ret - bench_ret))
