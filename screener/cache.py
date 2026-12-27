from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import logging
import os
import tempfile
import time
import uuid
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from numbers import Number
from pathlib import Path
from typing import Any, TypeVar, cast

import pandas as pd

CACHE_ROOT = Path.home() / ".screener" / "cache"
_DEFAULT_CACHE_ROOT = CACHE_ROOT
PANEL_ROOT = Path.home() / ".screener" / "panels"
_DEFAULT_PANEL_ROOT = PANEL_ROOT
T = TypeVar("T")


@dataclass(frozen=True)
class CacheArea:
    name: str
    description: str


_CACHE_AREA_OVERRIDES: dict[str, Path] = {}

SCREENER_HOME = Path.home() / ".screener"

# Default directory for each cache area. Owners import their path from here,
# so this seam never imports the features that use it.
CACHE_AREA_DEFAULTS: dict[str, Path] = {
    "prices": SCREENER_HOME / "prices",
    "fmp_prices": SCREENER_HOME / "fmp_prices",
    "universes": SCREENER_HOME / "universes",
    "bhavcopy": SCREENER_HOME / "bhavcopy",
    "nse_bhavcopy": SCREENER_HOME / "nse_bhavcopy",
}

_CACHE_AREAS: dict[str, CacheArea] = {
    "prices": CacheArea("prices", "yfinance OHLCV parquet cache"),
    "fmp_prices": CacheArea("fmp_prices", "FMP OHLCV parquet cache"),
    "universes": CacheArea("universes", "index universe membership cache"),
    "scanner": CacheArea("scanner", "TradingView scanner and provider cache"),
    "panels": CacheArea("panels", "accumulating microstructure panels"),
    "bhavcopy": CacheArea("bhavcopy", "delivery bhavcopy cache"),
    "nse_bhavcopy": CacheArea("nse_bhavcopy", "operator NSE bhavcopy cache"),
}


def cache_area_path(name: str) -> Path:
    if name in _CACHE_AREA_OVERRIDES:
        return _CACHE_AREA_OVERRIDES[name]
    if name == "scanner":
        return CACHE_ROOT
    if name == "panels":
        return PANEL_ROOT
    try:
        return CACHE_AREA_DEFAULTS[name]
    except KeyError:
        known = ", ".join(sorted(_CACHE_AREAS))
        raise KeyError(f"unknown cache area {name!r}; known areas: {known}") from None


def set_cache_area_path(name: str, path: Path) -> None:
    if name not in _CACHE_AREAS:
        known = ", ".join(sorted(_CACHE_AREAS))
        raise KeyError(f"unknown cache area {name!r}; known areas: {known}")
    _CACHE_AREA_OVERRIDES[name] = Path(path)
    if name == "scanner":
        global CACHE_ROOT
        CACHE_ROOT = Path(path)
    elif name == "panels":
        global PANEL_ROOT
        PANEL_ROOT = Path(path)


def reset_cache_area_paths() -> None:
    global CACHE_ROOT, PANEL_ROOT
    _CACHE_AREA_OVERRIDES.clear()
    CACHE_ROOT = _DEFAULT_CACHE_ROOT
    PANEL_ROOT = _DEFAULT_PANEL_ROOT


def known_cache_dirs() -> dict[str, Path]:
    return {name: cache_area_path(name) for name in _CACHE_AREAS}


def stable_key(*parts: Any) -> str:
    payload = json.dumps(parts, sort_keys=True, default=repr, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def parse_ttl(
    value: str | float | None, *, default: float | None = None
) -> float | None:
    if value is None:
        return default
    if isinstance(value, (int, float)):
        return float(value)
    raw = str(value).strip().lower()
    if raw in {"", "none", "off", "disabled"}:
        return None
    suffix = raw[-1]
    multiplier = {"s": 1, "m": 60, "h": 3600, "d": 86400}.get(suffix)
    if multiplier is None:
        return float(raw)
    return float(raw[:-1]) * multiplier


def is_fresh(
    path: Path, ttl_seconds: float | None, *, now: float | None = None
) -> bool:
    if ttl_seconds is None or not path.exists():
        return False
    if ttl_seconds < 0:
        return True
    current = time.time() if now is None else now
    return current - path.stat().st_mtime <= ttl_seconds


def all_fresh(paths: Iterable[Path], ttl_seconds: float | None) -> bool:
    now = time.time()
    return all(is_fresh(path, ttl_seconds, now=now) for path in paths)


def cache_path(namespace: str, key: str, suffix: str) -> Path:
    return cache_area_path("scanner") / namespace / f"{key}.{suffix.lstrip('.')}"


def read_json(path: Path, default: T | None = None) -> Any | T | None:
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return default


@contextlib.contextmanager
def _atomic_cache_write(path: Path) -> Iterator[Path]:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
    )
    os.close(fd)
    tmp = Path(temporary)
    try:
        yield tmp
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def write_text(path: Path, text: str) -> None:
    with _atomic_cache_write(path) as tmp:
        tmp.write_text(text)


def write_json(path: Path, value: Any) -> None:
    with _atomic_cache_write(path) as tmp:
        tmp.write_text(json.dumps(value, sort_keys=True, default=str))


def read_frame(path: Path) -> pd.DataFrame | None:
    try:
        return pd.read_parquet(path)
    except (OSError, pd.errors.ParserError, ValueError):
        return None


def write_frame(path: Path, frame: pd.DataFrame) -> None:
    with _atomic_cache_write(path) as tmp:
        frame.to_parquet(tmp)


def panel_path(name: str) -> Path:
    return cache_area_path("panels") / f"{name}.parquet"


def _normalize_panel_keys(
    path: Path, existing: pd.DataFrame | None, rows: pd.DataFrame, keys: list[str]
) -> tuple[pd.DataFrame | None, pd.DataFrame]:
    out_existing = existing.copy() if existing is not None else None
    out_rows = rows.copy()
    for frame in (out_existing, out_rows):
        if frame is None or frame.empty:
            continue
        for key in keys:
            if key not in frame or frame[key].isna().any():
                raise ValueError(f"Missing panel key {key} in {path}")
            if key.lower() not in {"as_of", "date", "day"}:
                continue
            values = frame[key]
            # Integers would be interpreted as nanoseconds since the epoch.
            if not pd.api.types.is_datetime64_any_dtype(values) and any(
                isinstance(value, Number) for value in values
            ):
                raise ValueError(f"Ambiguous numeric panel date in {key} of {path}")
            parsed = pd.to_datetime(values, format="mixed", errors="coerce")
            if parsed.isna().any():
                raise ValueError(f"Invalid panel date in {key} of {path}")
            frame[key] = parsed.dt.normalize()
    return out_existing, out_rows


@contextlib.contextmanager
def _file_lock(path: Path) -> Iterator[None]:
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.with_suffix(path.suffix + ".lock")
    fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        with contextlib.suppress(OSError):
            fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


def _read_panel_for_append(path: Path) -> pd.DataFrame | None:
    try:
        stream = path.open("rb")
    except FileNotFoundError:
        return None
    with stream:
        try:
            return pd.read_parquet(stream)
        except (OSError, ValueError) as exc:
            raise OSError(f"Cannot read panel {path}: {exc}") from exc


def append_panel_snapshot(
    name: str,
    rows: pd.DataFrame,
    *,
    dedupe_keys: list[str],
    transform: Callable[[pd.DataFrame], pd.DataFrame] | None = None,
) -> pd.DataFrame:
    path = panel_path(name)
    with _file_lock(path):
        existing = _read_panel_for_append(path)
        if rows is None or rows.empty:
            return existing if existing is not None else pd.DataFrame()
        existing, rows = _normalize_panel_keys(path, existing, rows, dedupe_keys)
        merged = (
            pd.concat([existing, rows], ignore_index=True)
            if existing is not None and not existing.empty
            else rows.copy()
        )
        merged = merged.drop_duplicates(subset=dedupe_keys, keep="last")
        merged = merged.sort_values(dedupe_keys).reset_index(drop=True)
        if transform is not None:
            merged = transform(merged)
        write_frame(path, merged)
    return merged


def cached_json_call(
    namespace: str,
    key_parts: Any,
    *,
    ttl_seconds: float | None,
    refresh: bool,
    fetch: Callable[[], T],
    best_effort_write: bool = False,
) -> T:
    path = cache_path(namespace, stable_key(key_parts), "json")
    if not refresh and is_fresh(path, ttl_seconds):
        cache_miss = object()
        cached = read_json(path, default=cache_miss)
        if cached is not cache_miss:
            return cast(T, cached)
    value = fetch()
    try:
        write_json(path, value)
    except OSError as exc:
        if not best_effort_write:
            raise
        logging.getLogger(__name__).warning("Cannot cache %s: %s", namespace, exc)
    return value


def cached_frame_call(
    namespace: str,
    key_parts: Any,
    *,
    ttl_seconds: float | None,
    refresh: bool,
    fetch: Callable[[], pd.DataFrame],
) -> pd.DataFrame:
    path = cache_path(namespace, stable_key(key_parts), "parquet")
    if not refresh and is_fresh(path, ttl_seconds):
        cached = read_frame(path)
        if cached is not None:
            return cached
    frame = fetch()
    write_frame(path, frame)
    return frame


FrameWithMeta = tuple[pd.DataFrame, dict[str, Any]]

_GENERATION_KEY = "_screener_cache_generation"


def frame_meta_paths(namespace: str, key_parts: Any) -> tuple[Path, Path]:
    key = stable_key(key_parts)
    return cache_path(namespace, key, "parquet"), cache_path(namespace, key, "json")


def read_frame_meta(namespace: str, key_parts: Any) -> FrameWithMeta | None:
    frame_path, meta_path = frame_meta_paths(namespace, key_parts)
    frame = read_frame(frame_path)
    if frame is None:
        return None
    missing = object()
    meta = read_json(meta_path, default=missing)
    if meta is missing or not isinstance(meta, dict):
        return None
    meta = dict(meta)
    if frame.attrs.pop(_GENERATION_KEY, None) != meta.pop(_GENERATION_KEY, None):
        return None
    return frame, cast(dict[str, Any], meta)


def cached_frame_meta_call(
    namespace: str,
    key_parts: Any,
    *,
    ttl_seconds: float | None,
    refresh: bool,
    fetch: Callable[[], FrameWithMeta],
) -> FrameWithMeta:
    frame_path, meta_path = frame_meta_paths(namespace, key_parts)
    if not refresh and all_fresh((frame_path, meta_path), ttl_seconds):
        cached = read_frame_meta(namespace, key_parts)
        if cached is not None:
            return cached
    frame, meta = fetch()
    generation = uuid.uuid4().hex
    stored = frame.copy(deep=False)
    stored.attrs = {**frame.attrs, _GENERATION_KEY: generation}
    write_frame(frame_path, stored)
    write_json(meta_path, {**meta, _GENERATION_KEY: generation})
    return frame, meta
