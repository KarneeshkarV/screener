from __future__ import annotations

import json
import os
import tempfile
import time
from datetime import date
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pcompute
import pyarrow.parquet as pq

from screener.backtester.price_frames import (
    OHLCV_COLUMNS,
    drop_index_freq,
    naive_normalized_index,
)
from screener.cache import CACHE_AREA_DEFAULTS, write_json

CACHE_DIR = CACHE_AREA_DEFAULTS["prices"]
FMP_CACHE_DIR = CACHE_AREA_DEFAULTS["fmp_prices"]
PRICE_TAIL_TTL_SECONDS = 60 * 60
EMPTY_HISTORY_TTL_SECONDS = 24 * 60 * 60
COVERAGE_TTL_SECONDS = 7 * 24 * 60 * 60

COVERAGE_TOLERANCE = pd.Timedelta(days=3)
REPLACEMENT_MIN_BAR_RATIO = 0.9
# Version 1 bounds could come from a truncated reply, so they are not trusted.
COVERAGE_VERSION = 2


def cache_path(ticker: str, cache_dir: Path = CACHE_DIR) -> Path:
    safe = ticker.replace("/", "_").replace(":", "_")
    return cache_dir / f"{safe}.parquet"


_TICKS_PER_DAY = {
    "s": 86_400,
    "ms": 86_400_000,
    "us": 86_400_000_000,
    "ns": 86_400_000_000_000,
}


def _canonical_index(index: pd.Index, interval: str) -> pd.Index:
    if not isinstance(index, pd.DatetimeIndex) or index.tz is not None:
        return naive_normalized_index(index, interval)
    if interval != "1d":
        return index
    index = drop_index_freq(index)
    ticks = _TICKS_PER_DAY.get(index.unit)
    if ticks is None:
        return index.normalize()
    values = index.to_numpy().view("i8")
    if values.size and (values % ticks).any():
        return index.normalize()
    return index


def _has_missing(table: pa.Table, columns: list[str]) -> bool:
    names = table.column_names
    for column in columns:
        if column not in names:
            continue
        values = table.column(names.index(column))
        if values.null_count:
            return True
        if (
            pa.types.is_floating(values.type)
            and pcompute.any(pcompute.is_nan(values)).as_py()
        ):
            return True
    return False


def _frame_from_table(table: pa.Table) -> pd.DataFrame:
    metadata = (table.schema.metadata or {}).get(b"pandas")
    if metadata is None:
        return cast(pd.DataFrame, table.to_pandas())
    try:
        described = json.loads(metadata)
        index_columns = described["index_columns"]
        column_indexes = described.get("column_indexes") or [{}]
        column_metadata = described["columns"]
    except (ValueError, KeyError, TypeError):
        return cast(pd.DataFrame, table.to_pandas())
    if len(index_columns) != 1 or len(column_indexes) != 1:
        return cast(pd.DataFrame, table.to_pandas())
    index_name = index_columns[0]
    if not isinstance(index_name, str) or index_name not in table.column_names:
        return cast(pd.DataFrame, table.to_pandas())

    # Arrow buffers alone do not retain time zones, extension dtypes, or
    # non-string column labels. Let pandas restore these from its metadata.
    if column_indexes[0].get("pandas_type") != "unicode":
        return cast(pd.DataFrame, table.to_pandas())
    index_metadata = next(
        (column for column in column_metadata if column["field_name"] == index_name),
        None,
    )
    if index_metadata is None or index_metadata.get("pandas_type") != "datetime":
        return cast(pd.DataFrame, table.to_pandas())
    for column in column_metadata:
        if column["field_name"] == index_name:
            continue
        try:
            dtype = np.dtype(column["numpy_type"])
        except (TypeError, ValueError):
            return cast(pd.DataFrame, table.to_pandas())
        if dtype.kind not in "fi":
            return cast(pd.DataFrame, table.to_pandas())

    index: np.ndarray | None = None
    columns: dict[str, np.ndarray] = {}
    for field, column in zip(table.schema, table.columns):
        values = column.to_numpy(zero_copy_only=False)
        if field.name == index_name:
            index = values
        elif pa.types.is_floating(field.type) or pa.types.is_integer(field.type):
            columns[field.name] = values
        else:
            return cast(pd.DataFrame, table.to_pandas())
    if index is None or index.dtype.kind != "M":
        return cast(pd.DataFrame, table.to_pandas())

    frame = pd.DataFrame(columns, copy=False)
    restored = index_metadata["name"]
    if restored == "__index_level_0__":
        restored = None
    frame.index = pd.DatetimeIndex(index, name=restored)
    frame.columns.name = column_indexes[0].get("name")
    return frame


def read_cached_table(ticker: str, cache_dir: Path = CACHE_DIR) -> pa.Table | None:
    path = cache_path(ticker, cache_dir)
    if not path.exists():
        return None
    try:
        return pq.read_table(path, use_threads=False)
    except (OSError, ValueError, pa.ArrowException):
        return None


def frame_from_cached_table(
    table: pa.Table | None, interval: str = "1d"
) -> pd.DataFrame | None:
    if table is None:
        return None
    try:
        missing = _has_missing(table, OHLCV_COLUMNS)
        frame = _frame_from_table(table)
        frame.index = _canonical_index(frame.index, interval)
        price_columns = [column for column in OHLCV_COLUMNS if column in frame.columns]
        if price_columns and missing:
            return frame.dropna(subset=price_columns)
        return frame
    except (OSError, pd.errors.ParserError, ValueError, pa.ArrowException):
        return None


def load_cached_frame(
    ticker: str, cache_dir: Path = CACHE_DIR, interval: str = "1d"
) -> pd.DataFrame | None:
    return frame_from_cached_table(read_cached_table(ticker, cache_dir), interval)


def save_cached_frame(
    ticker: str, frame: pd.DataFrame, cache_dir: Path = CACHE_DIR
) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    destination = cache_path(ticker, cache_dir)
    descriptor = -1
    temporary: Path | None = None
    try:
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{destination.name}.", suffix=".tmp", dir=cache_dir
        )
        temporary = Path(temporary_name)
        os.close(descriptor)
        descriptor = -1
        frame.to_parquet(temporary)
        os.replace(temporary, destination)
    except (OSError, ValueError):
        return
    finally:
        if descriptor >= 0:
            os.close(descriptor)
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def empty_history_path(ticker: str, cache_dir: Path = CACHE_DIR) -> Path:
    return cache_path(ticker, cache_dir).with_suffix(".empty.json")


def record_empty_history(
    ticker: str,
    first: pd.Timestamp,
    last: pd.Timestamp,
    cache_dir: Path = CACHE_DIR,
) -> None:
    destination = empty_history_path(ticker, cache_dir)
    try:
        write_json(destination, {"first": first.isoformat(), "last": last.isoformat()})
    except (OSError, ValueError):
        return


def clear_empty_history(ticker: str, cache_dir: Path = CACHE_DIR) -> None:
    try:
        empty_history_path(ticker, cache_dir).unlink(missing_ok=True)
    except OSError:
        return


def has_empty_history(
    ticker: str,
    first: pd.Timestamp,
    last: pd.Timestamp,
    cache_dir: Path = CACHE_DIR,
) -> bool:
    path = empty_history_path(ticker, cache_dir)
    try:
        ttl_seconds = float(
            os.environ.get(
                "SCREENER_EMPTY_HISTORY_TTL_SECONDS", EMPTY_HISTORY_TTL_SECONDS
            )
        )
    except ValueError:
        ttl_seconds = EMPTY_HISTORY_TTL_SECONDS
    try:
        if time.time() - path.stat().st_mtime > max(0.0, ttl_seconds):
            return False
        marker = json.loads(path.read_text())
        recorded_first = pd.Timestamp(marker["first"])
        recorded_last = pd.Timestamp(marker["last"])
    except (OSError, ValueError, KeyError, TypeError):
        return False
    return recorded_first <= first and recorded_last >= last


def drop_contradicted_markers(
    ticker: str, stored: pd.DataFrame, cache_dir: Path = CACHE_DIR
) -> None:
    """Forget markers that call a window empty although the cache has bars in it."""
    try:
        marker = json.loads(empty_history_path(ticker, cache_dir).read_text())
        first, last = pd.Timestamp(marker["first"]), pd.Timestamp(marker["last"])
    except (OSError, ValueError, KeyError, TypeError):
        return
    if ((stored.index >= first) & (stored.index <= last)).any():
        clear_empty_history(ticker, cache_dir)
        clear_coverage(ticker, cache_dir)


def reply_covers(reply: pd.DataFrame, known: pd.DataFrame) -> bool:
    """Whether a vendor reply spans the bars the cache already holds."""
    if known.empty:
        return True
    if reply.empty:
        return False
    return bool(
        reply.index.min() <= known.index.min() + COVERAGE_TOLERANCE
        and reply.index.max() >= known.index.max() - COVERAGE_TOLERANCE
    )


def reply_replaces(reply: pd.DataFrame, known: pd.DataFrame | None) -> bool:
    """Whether a vendor reply is complete enough to overwrite the cached bars."""
    if known is None or known.empty:
        return True
    return reply_covers(reply, known) and len(reply) >= REPLACEMENT_MIN_BAR_RATIO * len(
        known
    )


def coverage_path(ticker: str, cache_dir: Path = CACHE_DIR) -> Path:
    return cache_path(ticker, cache_dir).with_suffix(".coverage.json")


def _read_coverage(path: Path) -> dict[str, Any]:
    try:
        marker = json.loads(path.read_text())
    except (OSError, ValueError):
        return {}
    if not isinstance(marker, dict) or marker.get("version") != COVERAGE_VERSION:
        return {}
    return marker


def _coverage_bound(marker: dict[str, Any], key: str) -> pd.Timestamp | None:
    raw = marker.get(key)
    if not raw:
        return None
    try:
        return pd.Timestamp(raw)
    except (ValueError, TypeError):
        return None


def load_coverage(
    ticker: str, cache_dir: Path = CACHE_DIR
) -> tuple[pd.Timestamp | None, pd.Timestamp | None]:
    path = coverage_path(ticker, cache_dir)
    marker = _read_coverage(path)
    if not marker:
        return None, None
    try:
        ttl_seconds = float(
            os.environ.get("SCREENER_COVERAGE_TTL_SECONDS", COVERAGE_TTL_SECONDS)
        )
    except ValueError:
        ttl_seconds = COVERAGE_TTL_SECONDS
    try:
        age = time.time() - path.stat().st_mtime
    except OSError:
        return None, None
    if age > max(0.0, ttl_seconds):
        return None, None
    return _coverage_bound(marker, "first"), _coverage_bound(marker, "last")


def clear_coverage(ticker: str, cache_dir: Path = CACHE_DIR) -> None:
    try:
        coverage_path(ticker, cache_dir).unlink(missing_ok=True)
    except OSError:
        return


def record_coverage(
    ticker: str,
    requested_first: pd.Timestamp,
    requested_last: pd.Timestamp,
    first_bar: pd.Timestamp,
    last_bar: pd.Timestamp,
    cache_dir: Path = CACHE_DIR,
) -> None:
    path = coverage_path(ticker, cache_dir)
    marker = _read_coverage(path)
    first = _coverage_bound(marker, "first")
    last = _coverage_bound(marker, "last")

    if first_bar > requested_first + COVERAGE_TOLERANCE:
        first = first_bar
    elif first is not None and requested_first < first:
        first = None

    if last_bar < requested_last - COVERAGE_TOLERANCE:
        last = last_bar
    elif last is not None and requested_last > last:
        last = None

    if first is None and last is None:
        clear_coverage(ticker, cache_dir)
        return
    payload: dict[str, Any] = {"version": COVERAGE_VERSION}
    for key, value in (("first", first), ("last", last)):
        if value is not None:
            payload[key] = value.isoformat()
    try:
        write_json(path, payload)
    except (OSError, ValueError):
        return


def scale_verified_path(ticker: str, cache_dir: Path = CACHE_DIR) -> Path:
    return cache_path(ticker, cache_dir).with_suffix(".scale.json")


def has_scale_verified(ticker: str, cache_dir: Path = CACHE_DIR) -> bool:
    return scale_verified_path(ticker, cache_dir).exists()


def record_scale_verified(ticker: str, cache_dir: Path = CACHE_DIR) -> None:
    path = scale_verified_path(ticker, cache_dir)
    try:
        write_json(path, {"verified": pd.Timestamp.now("UTC").isoformat()})
    except (OSError, ValueError):
        return


def needs_tail_refresh(path: Path, end: pd.Timestamp) -> bool:
    if abs((end.date() - date.today()).days) > 2:
        return False
    try:
        ttl_seconds = float(
            os.environ.get("SCREENER_PRICE_TAIL_TTL_SECONDS", PRICE_TAIL_TTL_SECONDS)
        )
    except ValueError:
        ttl_seconds = PRICE_TAIL_TTL_SECONDS
    try:
        return time.time() - path.stat().st_mtime > max(0.0, ttl_seconds)
    except OSError:
        return False


__all__ = [
    "CACHE_DIR",
    "has_scale_verified",
    "record_scale_verified",
    "scale_verified_path",
    "COVERAGE_TOLERANCE",
    "COVERAGE_TTL_SECONDS",
    "EMPTY_HISTORY_TTL_SECONDS",
    "FMP_CACHE_DIR",
    "PRICE_TAIL_TTL_SECONDS",
    "cache_path",
    "clear_coverage",
    "clear_empty_history",
    "coverage_path",
    "drop_contradicted_markers",
    "reply_covers",
    "reply_replaces",
    "empty_history_path",
    "has_empty_history",
    "frame_from_cached_table",
    "load_cached_frame",
    "read_cached_table",
    "load_coverage",
    "needs_tail_refresh",
    "record_coverage",
    "record_empty_history",
    "save_cached_frame",
]
