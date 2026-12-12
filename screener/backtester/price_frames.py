from __future__ import annotations

from datetime import date
from typing import Literal

import pandas as pd

OHLCV_COLUMNS = ["open", "high", "low", "close", "volume"]
CORPORATE_ACTION_COLUMNS = ["dividend", "split_factor", "stock_splits"]


def naive_normalized_index(index: pd.Index, interval: str = "1d") -> pd.DatetimeIndex:
    """Return the canonical tz-naive daily or UTC-intraday index.

    The result never carries a ``freq``. Under pandas 3 ``normalize`` *infers*
    one from the values, so an index that had none acquired ``BusinessDay`` or
    ``Day`` purely from the shape of the data it happened to hold. No price
    source supplies that, nothing in the codebase reads it, and it is not
    stored in the parquet cache - so leaving it on made a frame's identity
    depend on which path it was read through.
    """
    if not isinstance(index, pd.DatetimeIndex):
        index = pd.to_datetime(index)
    if index.tz is not None:
        if interval == "1d":
            index = index.tz_localize(None)
        else:
            index = index.tz_convert("UTC").tz_localize(None)
    if interval == "1d":
        index = index.normalize()
    return drop_index_freq(index)


def drop_index_freq(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    if index.freq is None:
        return index
    return pd.DatetimeIndex(index.to_numpy(copy=False), name=index.name)


def empty_ohlcv_frame() -> pd.DataFrame:
    return pd.DataFrame(
        columns=OHLCV_COLUMNS,
        index=pd.DatetimeIndex([], dtype="datetime64[ns]"),
    )


def _cumulative_split_multiplier(splits: pd.Series) -> pd.Series:
    return (
        splits.fillna(0.0)
        .astype(float)
        .where(lambda values: values.gt(0), 1.0)[::-1]
        .cumprod()[::-1]
        .shift(-1)
        .fillna(1.0)
        .astype(float)
    )


def normalize_price_frame(
    df: pd.DataFrame,
    interval: str = "1d",
    *,
    source_adjustment: Literal["unadjusted", "splits", "full"] = "splits",
    defer_split_reconstruction: bool = False,
) -> pd.DataFrame:
    if df is None or df.empty:
        return empty_ohlcv_frame()
    if isinstance(df.columns, pd.MultiIndex):
        df = df.droplevel(-1, axis=1)
    rename = {column: column.lower().replace(" ", "_") for column in df.columns}
    df = df.rename(columns=rename)
    df.index = naive_normalized_index(df.index, interval)
    df = df[~df.index.duplicated(keep="last")].sort_index()
    out = df[[column for column in OHLCV_COLUMNS if column in df.columns]].copy()
    if "raw_close" in df.columns:
        out["raw_close"] = pd.to_numeric(df["raw_close"], errors="coerce").astype(float)
    if "adj_close" in df.columns and "close" in out.columns and "volume" in out.columns:
        out["dollar_volume"] = out["close"] * out["volume"]
    if "adj_close" in df.columns:
        out["adj_close"] = df["adj_close"]
    if "dividends" in df.columns:
        out["dividend"] = df["dividends"].fillna(0.0).astype(float)
    elif "dividend" in df.columns:
        out["dividend"] = df["dividend"].fillna(0.0).astype(float)
    if "stock_splits" in df.columns:
        splits = df["stock_splits"].fillna(0.0).astype(float)
        factor = (
            1.0 if defer_split_reconstruction else _cumulative_split_multiplier(splits)
        )
        split_factor = factor if source_adjustment == "unadjusted" else 1.0
        out["split_factor"] = split_factor
        out["raw_split_factor"] = factor
        out["stock_splits"] = splits
        if (
            "close" in out.columns
            and "raw_close" not in out.columns
            and source_adjustment != "full"
        ):
            # Yahoo adjusts Close even with auto_adjust=False. Undo only
            # splits for the exchange price, not for signals or turnover.
            out["raw_close"] = out["close"].astype(float)
            if source_adjustment == "splits":
                out["raw_close"] *= factor
    elif (
        "adj_close" in df.columns
        and "close" in out.columns
        and "raw_close" not in out.columns
        and source_adjustment != "full"
    ):
        out["raw_close"] = out["close"].astype(float)
    return drop_incomplete_bars(out)


def drop_incomplete_bars(frame: pd.DataFrame) -> pd.DataFrame:
    price_columns = [column for column in OHLCV_COLUMNS if column in frame.columns]
    if not price_columns:
        return frame
    kept = frame.dropna(subset=price_columns)
    if len(kept) != len(frame) and "volume" in price_columns:
        ohlc = [column for column in price_columns if column != "volume"]
        volume_only = frame[ohlc].notna().all(axis=1) & frame["volume"].isna()
        if volume_only.any():
            from screener.logging_config import get_logger

            get_logger(__name__).warning(
                "price_bars_dropped_for_missing_volume",
                count=int(volume_only.sum()),
                first=str(frame.index[volume_only][0]),
                last=str(frame.index[volume_only][-1]),
            )
    return kept


def restore_cached_split_prices(frame: pd.DataFrame) -> pd.DataFrame:
    """Restore trade-date closes for v4 Yahoo frames, including frozen replays."""
    if frame.empty or not {
        "stock_splits",
        "raw_split_factor",
        "raw_close",
        "split_factor",
    }.issubset(frame):
        return frame
    if (
        not frame["split_factor"].eq(1).all()
        or not frame["raw_split_factor"].eq(1).all()
    ):
        return frame
    splits = frame["stock_splits"]
    if not splits.gt(0).any():
        return frame
    factor = _cumulative_split_multiplier(splits)
    # Explicit nominal prices take precedence over a reconstructed price.
    provider_close = frame["close"]
    if "dollar_volume" in frame and "volume" in frame:
        provider_close = (
            frame.dollar_volume / frame.volume.where(frame.volume > 0)
        ).fillna(provider_close)
    same_units = (
        frame.raw_close - provider_close
    ).abs() <= provider_close.abs() * 1e-10
    factor = factor.where(same_units, 1.0)
    return frame.assign(raw_close=frame.raw_close * factor, raw_split_factor=factor)


def apply_full_price_adjustment(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty or "adj_close" not in frame.columns:
        return frame
    raw_close = frame["close"].replace(0.0, float("nan"))
    factor = (frame["adj_close"] / raw_close).astype(float)
    adjusted = frame.copy()
    if "raw_close" not in adjusted.columns:
        adjusted["raw_close"] = frame["close"].astype(float)
    for column in ("open", "high", "low", "close"):
        adjusted[column] = adjusted[column] * factor
    return adjusted[factor.notna().to_numpy()]


def apply_splits_only_adjustment(
    bars_by_ticker: dict[str, pd.DataFrame],
) -> dict[str, pd.DataFrame]:
    adjusted_by_ticker: dict[str, pd.DataFrame] = {}
    for ticker, frame in bars_by_ticker.items():
        if frame is None or frame.empty or "split_factor" not in frame.columns:
            adjusted_by_ticker[ticker] = frame
            continue
        factor = frame["split_factor"].astype(float)
        if bool((factor == 1.0).all()):
            adjusted_by_ticker[ticker] = frame
            continue
        adjusted = frame.copy()
        if "raw_close" not in adjusted.columns and "close" in adjusted.columns:
            adjusted["raw_close"] = adjusted["close"].astype(float)
        if "raw_split_factor" not in adjusted.columns:
            adjusted["raw_split_factor"] = factor
        for column in ("open", "high", "low", "close", "dividend"):
            if column in adjusted.columns:
                adjusted[column] = adjusted[column].astype(float) / factor
        if "volume" in adjusted.columns:
            adjusted["volume"] = adjusted["volume"].astype(float) * factor
        adjusted["split_factor"] = 1.0
        adjusted_by_ticker[ticker] = adjusted
    return adjusted_by_ticker


def warn_unadjustable_fmp_frames(
    bars_by_ticker: dict[str, pd.DataFrame],
) -> dict[str, pd.DataFrame]:
    unadjusted = [
        ticker
        for ticker, frame in bars_by_ticker.items()
        if frame is not None and not frame.empty and "split_factor" not in frame.columns
    ]
    if unadjusted:
        from screener.logging_config import get_logger

        get_logger(__name__).warning(
            "fmp_unadjusted_in_splits_only",
            reason=(
                "FMP frames lack a Stock Splits column; splits cannot be "
                "reliably recovered from adj_close (splits+dividends are "
                "conflated), so these tickers are left split-unadjusted"
            ),
            tickers=unadjusted[:20],
            count=len(unadjusted),
        )
    return bars_by_ticker


RESCALE_TOLERANCE = 0.01

REBASE_TOLERANCE = 1e-5

REBASE_UNSETTLED_BARS = 2

RESCALE_MIN_OVERLAP = 2


SEAM_RATIO = 4.0


def has_price_seam(frame: pd.DataFrame | None) -> bool:
    if frame is None or frame.empty or "close" not in frame.columns:
        return False
    close = pd.to_numeric(frame["close"], errors="coerce").astype(float)
    close = close[close > 0]
    if len(close) < 2:
        return False
    ratio = close / close.shift()
    ratio = ratio.replace([float("inf"), float("-inf")], pd.NA).dropna()
    if ratio.empty:
        return False
    return bool((ratio >= SEAM_RATIO).any() or (ratio <= 1.0 / SEAM_RATIO).any())


def overlap_rescaled(
    existing: pd.DataFrame | None,
    new: pd.DataFrame,
    interval: str = "1d",
    *,
    tolerance: float = RESCALE_TOLERANCE,
) -> bool:
    if existing is None or existing.empty or new is None or new.empty:
        return False
    if "close" not in existing.columns or "close" not in new.columns:
        return False
    old_close = pd.to_numeric(existing["close"], errors="coerce").astype(float)
    new_close = pd.to_numeric(new["close"], errors="coerce").astype(float)
    old_close.index = naive_normalized_index(old_close.index, interval)
    new_close.index = naive_normalized_index(new_close.index, interval)
    old_close = old_close[~old_close.index.duplicated(keep="last")]
    new_close = new_close[~new_close.index.duplicated(keep="last")]
    shared = old_close.index.intersection(new_close.index)
    if len(shared) < RESCALE_MIN_OVERLAP:
        return False
    old_shared = old_close.reindex(shared)
    new_shared = new_close.reindex(shared)
    usable = old_shared.notna() & new_shared.notna() & (old_shared > 0)
    if int(usable.sum()) < RESCALE_MIN_OVERLAP:
        return False
    ratio = (new_shared[usable] / old_shared[usable]).abs()
    return bool((ratio - 1.0).abs().max() > tolerance)


def overlap_rebased(
    existing: pd.DataFrame | None, new: pd.DataFrame, interval: str = "1d"
) -> bool:
    if interval != "1d" or existing is None or len(existing) <= REBASE_UNSETTLED_BARS:
        return False
    settled = existing.iloc[:-REBASE_UNSETTLED_BARS]
    return overlap_rescaled(settled, new, interval, tolerance=REBASE_TOLERANCE)


def cache_merge_needs_full_download(
    existing: pd.DataFrame | None, new: pd.DataFrame
) -> bool:
    if existing is None or existing.empty or new.empty:
        return False
    if existing.index.difference(new.index).empty:
        return False
    shared = existing.index.intersection(new.index)
    old = existing["close"].reindex(shared)
    fresh = new["close"].reindex(shared)
    usable = old.notna() & fresh.notna() & (old > 0) & (fresh > 0)
    return int(usable.sum()) < RESCALE_MIN_OVERLAP


def merge_price_frames(
    existing: pd.DataFrame | None, new: pd.DataFrame, interval: str = "1d"
) -> pd.DataFrame:
    if existing is None or existing.empty:
        merged = new.copy()
    elif new.empty:
        merged = existing.copy()
    else:
        merged = pd.concat([existing, new], axis=0)
    if merged.empty:
        return merged
    merged.index = naive_normalized_index(merged.index, interval)
    return merged[~merged.index.duplicated(keep="last")].sort_index()


def inclusive_fetch_bounds(
    start: date, end: date, interval: str = "1d"
) -> tuple[pd.Timestamp, pd.Timestamp]:
    start_timestamp = pd.Timestamp(start)
    end_timestamp = pd.Timestamp(end)
    if interval != "1d" and end_timestamp == end_timestamp.normalize():
        end_timestamp += pd.Timedelta(days=1) - pd.Timedelta(1, "ns")
    return start_timestamp, end_timestamp


def _snapped(index: pd.DatetimeIndex, bound: pd.Timestamp, side: str) -> pd.Timestamp:
    if bound.unit == index.unit:
        return bound
    try:
        converted = bound.as_unit(index.unit)
        lossless = converted == bound
    except (TypeError, ValueError, OverflowError):
        converted = None
        lossless = False
    if converted is not None and lossless:
        return converted
    snapped = bound.ceil(index.unit) if side == "left" else bound.floor(index.unit)
    return snapped.as_unit(index.unit)


def _range_bounds(
    index: pd.Index, start: pd.Timestamp, end: pd.Timestamp
) -> tuple[int, int] | None:
    if not isinstance(index, pd.DatetimeIndex) or not index.is_monotonic_increasing:
        return None
    return (
        int(index.searchsorted(_snapped(index, start, "left"), side="left")),
        int(index.searchsorted(_snapped(index, end, "right"), side="right")),
    )


def range_slice(
    frame: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp
) -> pd.DataFrame:
    bounds = _range_bounds(frame.index, start, end)
    if bounds is None:
        return frame.loc[(frame.index >= start) & (frame.index <= end)]
    first, last = bounds
    return frame.iloc[first:last]


def frame_has_range(
    frame: pd.DataFrame,
    start: pd.Timestamp,
    end: pd.Timestamp,
    interval: str = "1d",
) -> bool:
    del interval
    if frame is None or frame.empty:
        return False
    bounds = _range_bounds(frame.index, start, end)
    if bounds is None:
        in_range = frame.loc[(frame.index >= start) & (frame.index <= end)]
        if in_range.empty:
            return False
        first_bar = in_range.index.min()
        last_bar = in_range.index.max()
    else:
        first, last = bounds
        if last <= first:
            return False
        first_bar = frame.index[first]
        last_bar = frame.index[last - 1]
    return bool(
        first_bar <= start + pd.Timedelta(days=3)
        and last_bar >= end - pd.Timedelta(days=3)
    )


def split_yfinance_download(
    raw: pd.DataFrame, tickers: list[str], interval: str = "1d"
) -> dict[str, pd.DataFrame]:
    if raw is None or raw.empty:
        return {ticker: empty_ohlcv_frame() for ticker in tickers}

    def cache_frame(frame: pd.DataFrame) -> pd.DataFrame:
        # Keep the v4 cache in Yahoo units. A download can be only one
        # fragment of a split history. Convert after merging, before slicing.
        return normalize_price_frame(frame, interval, defer_split_reconstruction=True)

    if not isinstance(raw.columns, pd.MultiIndex):
        ticker = tickers[0] if tickers else ""
        return {ticker: cache_frame(raw)}

    frames: dict[str, pd.DataFrame] = {}
    level_values = [
        set(raw.columns.get_level_values(level)) for level in range(raw.columns.nlevels)
    ]
    for ticker in tickers:
        frame = pd.DataFrame()
        for level, values in enumerate(level_values):
            if ticker not in values:
                continue
            selected = raw.xs(ticker, level=level, axis=1, drop_level=True)
            frame = selected.to_frame() if isinstance(selected, pd.Series) else selected
            break
        frames[ticker] = cache_frame(frame)
    return frames


__all__ = [
    "CORPORATE_ACTION_COLUMNS",
    "OHLCV_COLUMNS",
    "apply_splits_only_adjustment",
    "cache_merge_needs_full_download",
    "empty_ohlcv_frame",
    "frame_has_range",
    "has_price_seam",
    "overlap_rebased",
    "overlap_rescaled",
    "inclusive_fetch_bounds",
    "merge_price_frames",
    "naive_normalized_index",
    "normalize_price_frame",
    "range_slice",
    "split_yfinance_download",
    "warn_unadjustable_fmp_frames",
]
