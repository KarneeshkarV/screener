from __future__ import annotations

import ast
import contextlib
import io
import logging
import os
import queue
import threading
import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime
from pathlib import Path
from typing import Protocol, TypeVar, cast
from zoneinfo import ZoneInfo

import pandas as pd
import requests
from requests.adapters import HTTPAdapter

from screener import _optional
from screener.backtester.sessions import drop_incomplete_sessions, session_for
from screener.backtester.price_cache import (
    CACHE_DIR,
    FMP_CACHE_DIR,
)
from screener.backtester.price_cache import (
    PRICE_TAIL_TTL_SECONDS as PRICE_TAIL_TTL_SECONDS,
)
from screener.backtester.price_cache import (
    cache_path as _cache_path,
)
from screener.backtester.price_cache import (
    clear_coverage as _clear_coverage,
)
from screener.backtester.price_cache import (
    clear_empty_history as _clear_empty_history,
)
from screener.backtester.price_cache import (
    drop_contradicted_markers as _drop_contradicted_markers,
)
from screener.backtester.price_cache import (
    has_empty_history as _has_empty_history,
)
from screener.backtester.price_cache import (
    has_scale_verified as _has_scale_verified,
)
from screener.backtester.price_cache import (
    frame_from_cached_table as _frame_from_cached_table,
)
from screener.backtester.price_cache import (
    load_cached_frame as _load_cached,
)
from screener.backtester.price_cache import (
    read_cached_table as _read_cached_table,
)
from screener.backtester.price_cache import (
    load_coverage as _load_coverage,
)
from screener.backtester.price_cache import (
    needs_tail_refresh as _needs_tail_refresh,
)
from screener.backtester.price_cache import (
    record_coverage as _record_coverage,
)
from screener.backtester.price_cache import (
    record_empty_history as _record_empty_history,
)
from screener.backtester.price_cache import (
    record_scale_verified as _record_scale_verified,
)
from screener.backtester.price_cache import (
    save_cached_frame as _save_cache,
)
from screener.backtester.price_cache import (
    reply_covers as _reply_covers,
)
from screener.backtester.price_cache import (
    reply_replaces as _reply_replaces,
)
from screener.backtester.price_frames import (
    CORPORATE_ACTION_COLUMNS as CORPORATE_ACTION_COLUMNS,
)
from screener.backtester.price_frames import (
    OHLCV_COLUMNS,
    restore_cached_split_prices,
    cache_merge_needs_full_download,
    drop_incomplete_bars,
    naive_normalized_index,
    normalize_price_frame,
)
from screener.backtester.price_frames import (
    apply_splits_only_adjustment as apply_splits_only_adjustment,
)
from screener.backtester.price_frames import apply_full_price_adjustment
from screener.backtester.price_frames import (
    empty_ohlcv_frame as _empty_ohlcv_frame,
)
from screener.backtester.price_frames import (
    frame_has_range as _has_range,
    range_slice as _range_slice,
)
from screener.backtester.price_frames import (
    inclusive_fetch_bounds as _inclusive_fetch_bounds,
)
from screener.backtester.price_frames import (
    merge_price_frames as _merge_cached,
)
from screener.backtester.price_frames import (
    has_price_seam as _has_price_seam,
)
from screener.backtester.price_frames import (
    overlap_rebased as _overlap_rebased,
)
from screener.backtester.price_frames import (
    overlap_rescaled as _overlap_rescaled,
)
from screener.backtester.price_frames import (
    split_yfinance_download as _split_download,
)
from screener.backtester.price_frames import (
    warn_unadjustable_fmp_frames as warn_unadjustable_fmp_frames,
)

from screener.config import load_env_file as load_env_file
from screener.fmp import FMP_V3_BASE_URL, FmpClient, resolve_api_key
from screener.logging_config import suppressed_yfinance_errors
from screener.providers import StaleDataError
from screener.resilience import call_with_resilience

from screener.symbols import tv_to_yf as tv_to_yf

_naive_normalized_index = naive_normalized_index
_normalize_frame = normalize_price_frame
_YFINANCE_CONFIGURED = False
T = TypeVar("T")

YFINANCE_TIMEOUT_SECONDS = 5


def call_yfinance_with_timeout(func: Callable[[], T]) -> T:
    results: queue.Queue[tuple[bool, object]] = queue.Queue(maxsize=1)

    def run() -> None:
        try:
            results.put((True, func()))
        except BaseException as exc:
            results.put((False, exc))

    threading.Thread(target=run, daemon=True, name="yfinance-fetch").start()
    try:
        succeeded, value = results.get(timeout=YFINANCE_TIMEOUT_SECONDS)
    except queue.Empty as exc:
        raise TimeoutError(
            f"yfinance request exceeded {YFINANCE_TIMEOUT_SECONDS}s"
        ) from exc
    if succeeded:
        return cast(T, value)
    raise cast(BaseException, value)


def _configure_yfinance() -> None:
    global _YFINANCE_CONFIGURED
    if _YFINANCE_CONFIGURED:
        return
    try:
        yf = _optional.load("yfinance")

        if os.path.isdir("/dev/shm"):
            yf.set_tz_cache_location("/dev/shm/screener-yftz")
    except Exception as exc:
        from screener.logging_config import get_logger

        get_logger(__name__).warning(
            "yfinance_configure_failed",
            error=repr(exc),
        )
    finally:
        _YFINANCE_CONFIGURED = True


class PriceFetcher(Protocol):
    def fetch(
        self, tickers: Iterable[str], start: date, end: date
    ) -> dict[str, pd.DataFrame]:
        """Return dict of yf-style ticker → OHLCV DataFrame indexed by date.

        Frames must have lowercase columns: open, high, low, close, volume.
        ``adj_close`` is optional; absent means ``close`` is already adjusted.
        ``split_factor`` means the pending adjustment to OHLC, volume, and
        dividends. Use 1.0 when the provider already adjusts splits, and retain
        split events separately as ``stock_splits``. Never infer this contract
        from return magnitudes.
        """


def _strict_refresh_stale_data_error(
    leftover: Sequence[tuple[str, pd.DataFrame]],
    *,
    as_of: pd.Timestamp,
    rate_limited: Iterable[str] = (),
    unserved: Iterable[str] = (),
) -> StaleDataError:
    causes = dict.fromkeys(unserved, "; yfinance served no bars on every attempt")
    causes.update(dict.fromkeys(rate_limited, "; yfinance rate limited every attempt"))
    as_of_ts = pd.Timestamp(as_of)
    if as_of_ts.tz is not None:
        as_of_ts = as_of_ts.tz_convert("UTC").tz_localize(None)
    clauses: list[str] = []
    for ticker, cached in leftover:
        last_bar = pd.Timestamp(cached.index.max())
        if last_bar.tz is not None:
            last_bar = last_bar.tz_convert("UTC").tz_localize(None)
        age_days = int((as_of_ts.normalize() - last_bar.normalize()).days)
        cause = causes.get(ticker, "")
        clauses.append(
            f"{ticker} (newest bar {last_bar.date()}, "
            f"{age_days} calendar days old{cause})"
        )
    return StaleDataError(
        "strict refresh could not refresh bars for " + ", ".join(clauses)
    )


def _covered_window(
    start: pd.Timestamp,
    end: pd.Timestamp,
    coverage: tuple[pd.Timestamp | None, pd.Timestamp | None],
) -> tuple[pd.Timestamp, pd.Timestamp]:
    first, last = coverage
    if first is not None and first > start:
        start = first
    if last is not None and last < end:
        end = max(last, start)
    return start, end


def _last_complete_session(ticker: str) -> pd.Timestamp:
    return pd.Timestamp(session_for(ticker).last_complete_date())


def _vendor_requested_last(ticker: str, requested_last: pd.Timestamp) -> pd.Timestamp:
    return min(requested_last, _last_complete_session(ticker))


def _missing_final_sessions(
    ticker: str, cached: pd.DataFrame, end: pd.Timestamp, path: Path
) -> bool:
    session = session_for(ticker)
    newest = pd.offsets.BDay().rollback(
        min(end.normalize(), _last_complete_session(ticker))
    )
    if newest <= cached.index.max().normalize():
        return False
    closed = datetime.combine(
        newest.date(), session.close, tzinfo=ZoneInfo(session.timezone)
    )
    try:
        return path.stat().st_mtime < closed.timestamp()
    except OSError:
        return False


#: Text yfinance puts in the error it records for a throttled symbol. The
#: library catches the exception per symbol and serves an empty frame in its
#: place, so this text is the only trace a throttled request leaves.
_YFINANCE_RATE_LIMIT_MARKERS = ("Too Many Requests", "Rate limited", "YFRateLimitError")

YFINANCE_RETRY_DELAYS = (2.0, 4.0, 8.0)

YFINANCE_RETRY_BATCH = 10


def _retry_sleep(seconds: float) -> None:
    time.sleep(seconds)


class _YfinanceRateLimitLog(logging.Filter):
    """Collects the symbols yfinance reports as rate limited.

    ``yf.download`` logs each failure group on the ``yfinance`` logger as
    ``"['A.NS', 'B.NS']: YFRateLimitError(...)"``. The filter reads the symbol
    list out of that record and passes the record on unchanged, so it must sit
    ahead of :func:`~screener.logging_config.suppressed_yfinance_errors`,
    whose filter drops it.

    yfinance logs the record in the thread that called ``yf.download``, so the
    symbols are kept per thread. A worker then reads only what its own download
    reported, and a 429 on one request is not blamed on another request for
    the same symbol, such as another intraday chunk.
    """

    def __init__(self) -> None:
        super().__init__()
        self._symbols: dict[int, set[str]] = {}
        self._lock = threading.Lock()

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            message = record.getMessage()
        except Exception:
            return True
        if not message.startswith("[") or not any(
            marker in message for marker in _YFINANCE_RATE_LIMIT_MARKERS
        ):
            return True
        head, _sep, _err = message.partition("]: ")
        try:
            symbols = ast.literal_eval(head + "]")
        except (SyntaxError, ValueError):
            return True
        if isinstance(symbols, list):
            with self._lock:
                self._symbols.setdefault(threading.get_ident(), set()).update(
                    str(symbol).upper() for symbol in symbols
                )
        return True

    def take(self) -> set[str]:
        with self._lock:
            return self._symbols.pop(threading.get_ident(), set())


@contextlib.contextmanager
def _yfinance_rate_limit_log() -> Iterator[_YfinanceRateLimitLog]:
    logger = logging.getLogger("yfinance")
    capture = _YfinanceRateLimitLog()
    # ``Logger.error`` returns before any filter runs when the level is above
    # ERROR, so a quiet ``--log-level`` would hide every throttled symbol. The
    # suppressor still drops the records, so nothing more is printed.
    level = logger.level
    if logger.getEffectiveLevel() > logging.ERROR:
        logger.setLevel(logging.ERROR)
    logger.filters.insert(0, capture)
    try:
        yield capture
    finally:
        logger.removeFilter(capture)
        logger.setLevel(level)


def _warn_incomplete_replies(provider: str, tickers: Iterable[str]) -> None:
    names = sorted(tickers)
    if not names:
        return
    from screener.logging_config import get_logger

    get_logger(__name__).warning(
        "price_reply_incomplete",
        provider=provider,
        count=len(names),
        tickers=names[:20],
        reason=(
            "the reply omits bars that the cache already holds; the cached "
            "bars are kept and the next run asks again"
        ),
    )


def _clear_rescaled_coverage(ticker: str, cache_key: str, cache_dir: Path) -> None:
    from screener.logging_config import get_logger

    _clear_coverage(cache_key, cache_dir)
    get_logger(__name__).warning(
        "price_cache_rescaled",
        ticker=ticker,
        reason=(
            "Cached and fresh prices differ in scale or lack enough overlap to compare. "
            "Only a complete reply can replace the cached history."
        ),
    )


def _repair_window(
    first: pd.DataFrame | None,
    retry: pd.DataFrame,
    stored: pd.DataFrame | None,
    start: pd.Timestamp,
    end: pd.Timestamp,
    interval: str,
    *,
    servable_from: pd.Timestamp | None = None,
) -> pd.DataFrame | None:
    """Serve one complete window without stitching prices from different scales."""
    known = _range_slice(stored, start, end) if stored is not None else None
    # The vendor limit relaxes the date boundary, never the set of known bars.
    available_start = max(start, servable_from) if servable_from is not None else start
    for candidate, other in ((retry, first), (first, retry)):
        if candidate is None or not _has_range(
            candidate, available_start, end, interval
        ):
            continue
        seen = _range_slice(other, start, end) if other is not None else None
        if _reply_replaces(candidate, known, observed=seen):
            return candidate
    return None


def _yahoo_window(
    ticker: str, frame: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp
) -> pd.DataFrame:
    """Undo Yahoo splits for Indian whole-share orders before clipping events."""
    if ticker.endswith((".NS", ".BO")):
        frame = restore_cached_split_prices(frame)
    return _range_slice(frame, start, end)


class YFinancePriceFetcher:
    def __init__(
        self,
        cache_dir: Path | None = None,
        auto_adjust: bool = True,
        batch_size: int = 25,
        refresh: bool = False,
        max_workers: int = 32,
        interval: str = "1d",
        strict: bool = False,
    ) -> None:
        self.cache_dir = cache_dir or CACHE_DIR
        self.auto_adjust = bool(auto_adjust)
        self.batch_size = max(1, int(batch_size))
        self.refresh = bool(refresh)
        self.max_workers = max(1, int(max_workers))
        self.interval = str(interval)
        self.strict = bool(strict)

    def _cache_key(self, ticker: str) -> str:
        base = ticker if self.interval == "1d" else f"{ticker}__{self.interval}"
        return (
            f"{base}__full_turnover_v4"
            if self.auto_adjust
            else f"{base}__raw_split_contract_v4"
        )

    _INTRADAY_CAP_DAYS = {
        "1m": 30,
        "5m": 60,
        "15m": 60,
        "30m": 60,
        "1h": 730,
    }

    _INTRADAY_REQUEST_SPAN_DAYS = {
        "1m": 7,
        "5m": 60,
        "15m": 60,
        "30m": 60,
        "1h": 730,
    }

    def _intraday_chunks(
        self, fetch_start: pd.Timestamp, fetch_end: pd.Timestamp
    ) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
        cap = self._INTRADAY_CAP_DAYS.get(self.interval)
        span_days = self._INTRADAY_REQUEST_SPAN_DAYS.get(self.interval)
        if cap is None or span_days is None:
            return [(fetch_start, fetch_end)]
        cap_start = pd.Timestamp.now().normalize() - pd.Timedelta(days=cap)
        if fetch_start < cap_start:
            from screener.logging_config import get_logger

            get_logger(__name__).warning(
                "yfinance_intraday_history_cap",
                interval=self.interval,
                requested_start=str(fetch_start.date()),
                clamped_start=str(cap_start.date()),
                reason="requested start predates yfinance intraday availability",
            )
            fetch_start = cap_start
        if fetch_start > fetch_end:
            return []

        chunks: list[tuple[pd.Timestamp, pd.Timestamp]] = []
        chunk_start = fetch_start
        while chunk_start <= fetch_end:
            chunk_end = min(
                fetch_end,
                chunk_start.normalize()
                + pd.Timedelta(days=span_days)
                - pd.Timedelta(1, "ns"),
            )
            chunks.append((chunk_start, chunk_end))
            chunk_start = chunk_end.normalize() + pd.Timedelta(days=1)
        return chunks

    CACHE_READ_WORKERS = 8

    def _load_cache_entries(
        self, cache_keys: dict[str, str]
    ) -> dict[str, pd.DataFrame | None]:
        if len(cache_keys) < 2:
            return {
                ticker: _load_cached(key, self.cache_dir, self.interval)
                for ticker, key in cache_keys.items()
            }
        with ThreadPoolExecutor(
            max_workers=min(self.CACHE_READ_WORKERS, len(cache_keys))
        ) as pool:
            tables = list(
                pool.map(
                    lambda key: _read_cached_table(key, self.cache_dir),
                    cache_keys.values(),
                )
            )
        return {
            ticker: _frame_from_cached_table(table, self.interval)
            for ticker, table in zip(cache_keys, tables)
        }

    def _complete(self, ticker: str, frame: pd.DataFrame | None) -> pd.DataFrame | None:
        return drop_incomplete_sessions(frame, ticker, interval=self.interval)

    def fetch(
        self, tickers: Iterable[str], start: date, end: date
    ) -> dict[str, pd.DataFrame]:
        tickers = [t for t in tickers if t]
        results, rescaled, failures = self._fetch_pass(tickers, start, end, {})
        if rescaled:
            refetched, _, retry_failures = self._fetch_pass(
                sorted(rescaled), start, end, rescaled
            )
            results.update(refetched)
            failures.extend(retry_failures)
        if failures:
            raise StaleDataError("\n".join(failures))
        if self.interval == "1d":
            from screener.backtester.nse_prices import (
                apply_nse_exchange_prices,
                drop_false_nse_sessions,
            )

            archive = self.cache_dir.parent / "india_pit" / "bhav.parquet"
            drop_false_nse_sessions(results, archive)
            apply_nse_exchange_prices(results, archive)
        return results

    def _fetch_pass(
        self,
        tickers: list[str],
        start: date,
        end: date,
        first_replies: dict[str, pd.DataFrame],
    ) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame], list[str]]:
        results: dict[str, pd.DataFrame] = {}
        start_ts, end_ts = _inclusive_fetch_bounds(start, end, self.interval)
        cached_by_ticker: dict[str, pd.DataFrame] = {}
        missing: dict[str, list[str]] = {}
        window_by_cause: dict[str, tuple[pd.Timestamp, pd.Timestamp]] = {}
        window_by_ticker: dict[str, tuple[pd.Timestamp, pd.Timestamp]] = {}
        tail_refresh_tickers: set[str] = set()
        replace_whole = set(first_replies)

        def want(
            cause: str, ticker: str, first: pd.Timestamp, last: pd.Timestamp
        ) -> None:
            missing.setdefault(cause, []).append(ticker)
            window_by_ticker[ticker] = (first, last)
            known = window_by_cause.get(cause)
            window_by_cause[cause] = (
                (first, last)
                if known is None
                else (min(known[0], first), max(known[1], last))
            )

        cache_keys = {ticker: self._cache_key(ticker) for ticker in tickers}
        stored_by_ticker = {
            ticker: self._complete(ticker, frame)
            for ticker, frame in self._load_cache_entries(cache_keys).items()
        }

        for ticker in tickers:
            cache_key = cache_keys[ticker]
            stored = stored_by_ticker[ticker]
            if stored is not None and not stored.empty:
                cached_by_ticker[ticker] = stored
                _drop_contradicted_markers(cache_key, stored, self.cache_dir)
            distrust_cache = self.refresh or ticker in first_replies
            if (
                not distrust_cache
                and stored is not None
                and not _has_scale_verified(cache_key, self.cache_dir)
            ):
                if _has_price_seam(stored):
                    from screener.logging_config import get_logger

                    get_logger(__name__).warning(
                        "price_cache_seam_repair",
                        ticker=ticker,
                        reason=(
                            "cached bars contain a session jump large enough to "
                            "be a split stitched in before split detection "
                            "existed; re-downloading the whole window once"
                        ),
                    )
                    distrust_cache = True
                    replace_whole.add(ticker)
                    _clear_coverage(cache_key, self.cache_dir)
                else:
                    _record_scale_verified(cache_key, self.cache_dir)
            cached = None if distrust_cache else stored
            coverage = (
                (None, None)
                if distrust_cache
                else _load_coverage(cache_key, self.cache_dir)
            )
            covered_start, covered_end = _covered_window(start_ts, end_ts, coverage)
            if (
                not distrust_cache
                and cached is not None
                and _has_range(cached, covered_start, covered_end, self.interval)
            ):
                cache_file = _cache_path(cache_key, self.cache_dir)
                vendor_last = coverage[1]
                if _needs_tail_refresh(cache_file, end_ts) and not (
                    vendor_last is not None
                    and vendor_last < end_ts - pd.Timedelta(days=7)
                ):
                    tail_start = cached.index.max() - pd.Timedelta(days=7)
                    want("tail", ticker, tail_start, end_ts)
                    tail_refresh_tickers.add(ticker)
                elif self.interval == "1d" and _missing_final_sessions(
                    ticker, cached, covered_end, cache_file
                ):
                    want(
                        "extend", ticker, cached.index[max(0, len(cached) - 5)], end_ts
                    )
                else:
                    results[ticker] = _yahoo_window(ticker, cached, start_ts, end_ts)
                continue

            fetch_start, fetch_end = start_ts, end_ts
            cause = "full"
            if ticker in replace_whole and stored is not None and not stored.empty:
                cause = "replace"
                fetch_start = min(fetch_start, stored.index.min())
                fetch_end = max(fetch_end, stored.index.max())
            if not distrust_cache and cached is not None and not cached.empty:
                min_cached = cached.index.min()
                max_cached = cached.index.max()
                if min_cached <= start_ts + pd.Timedelta(
                    days=3
                ) and max_cached < end_ts - pd.Timedelta(days=3):
                    fetch_start = cached.index[max(0, len(cached) - 5)]
                    cause = "extend"
                elif max_cached >= end_ts - pd.Timedelta(
                    days=3
                ) and min_cached > start_ts + pd.Timedelta(days=3):
                    fetch_end = cached.index[min(4, len(cached) - 1)]
                    cause = "backfill"
            if not distrust_cache and _has_empty_history(
                cache_key, fetch_start, fetch_end, self.cache_dir
            ):
                results[ticker] = (
                    _yahoo_window(ticker, cached, start_ts, end_ts)
                    if cached is not None and not cached.empty
                    else _empty_ohlcv_frame()
                )
                continue
            want(cause, ticker, fetch_start, fetch_end)

        if not missing:
            return results, {}, []

        _configure_yfinance()
        yf = _optional.load("yfinance")

        jobs: list[tuple[pd.Timestamp, pd.Timestamp, list[str]]] = []
        servable_from: dict[str, pd.Timestamp] = {}
        for cause, group in missing.items():
            fetch_start, fetch_end = window_by_cause[cause]
            windows = [(fetch_start, fetch_end)]
            if self.interval != "1d":
                windows = self._intraday_chunks(fetch_start, fetch_end)
                if windows and windows[0][0] > fetch_start:
                    servable_from.update(dict.fromkeys(group, windows[0][0]))
            for window_start, window_end in windows:
                for i in range(0, len(group), self.batch_size):
                    jobs.append(
                        (window_start, window_end, group[i : i + self.batch_size])
                    )

        Job = tuple[pd.Timestamp, pd.Timestamp, list[str]]

        def download_job(
            job: Job,
        ) -> tuple[Job, dict[str, pd.DataFrame], bool, set[str]]:
            fetch_start, fetch_end, batch = job
            download_end = fetch_end + pd.Timedelta(days=1)
            if self.interval != "1d":
                download_end = fetch_end.normalize() + pd.Timedelta(days=1)
            elif any(name.endswith((".NS", ".BO")) for name in batch):
                # Yahoo rebases even old windows for splits after their end.
                # Fetch the events, but never return later bars to the engine.
                download_end = max(
                    download_end, pd.Timestamp(date.today()) + pd.Timedelta(days=1)
                )
            download_kwargs = dict(
                start=fetch_start,
                # yfinance treats ``end`` as exclusive for both daily and
                # intraday; keep the +1 day so the last requested bar is included.
                end=download_end,
                interval=self.interval,
                auto_adjust=False,
                progress=False,
                # The workers below are the concurrency. yfinance's own threads
                # share one process-wide pool that its first caller sizes, so
                # under them every batch queued behind 16 slots in total, and
                # that pool, not the network, set the pace of a large refresh.
                threads=False,
                group_by="ticker",
                timeout=YFINANCE_TIMEOUT_SECONDS,
            )
            download_kwargs["actions"] = True
            target = " ".join(batch) if len(batch) > 1 else batch[0]
            ok, raw = call_with_resilience(
                "yfinance",
                f"download {len(batch)} ticker(s)",
                lambda: (True, yf.download(target, **download_kwargs)),
                fallback=(False, pd.DataFrame()),
            )
            throttled = throttle_log.take()
            return job, _split_download(raw, batch, self.interval), ok, throttled

        def run_jobs(
            round_jobs: list[Job],
        ) -> list[tuple[Job, dict[str, pd.DataFrame], bool, set[str]]]:
            if not round_jobs:
                return []
            if len(round_jobs) == 1:
                return [download_job(round_jobs[0])]
            with ThreadPoolExecutor(
                max_workers=min(self.max_workers, len(round_jobs))
            ) as pool:
                return list(pool.map(download_job, round_jobs))

        def served_empty(
            ticker: str,
            frame: pd.DataFrame | None,
            window_start: pd.Timestamp,
            window_end: pd.Timestamp,
        ) -> bool:
            if not (self.strict and self.refresh) or (
                frame is not None and not frame.empty
            ):
                return False
            stored_frame = cached_by_ticker.get(ticker)
            return (
                stored_frame is not None
                and not _range_slice(stored_frame, window_start, window_end).empty
            )

        downloads: list[
            tuple[list[str], dict[str, pd.DataFrame], bool, pd.Timestamp]
        ] = []
        rate_limited: set[str] = set()
        unserved: set[str] = set()
        with (
            _yfinance_rate_limit_log() as throttle_log,
            suppressed_yfinance_errors(),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            pending = jobs
            for delay in (None, *YFINANCE_RETRY_DELAYS):
                if delay is not None:
                    _retry_sleep(delay)
                round_downloads = run_jobs(pending)
                pending = []
                rate_limited = set()
                unserved = set()
                for job, split, ok, throttled in round_downloads:
                    window_start, window_end, batch = job
                    downloads.append((batch, split, ok, window_start))
                    again = []
                    for t in batch:
                        if t.upper() in throttled:
                            rate_limited.add(t)
                            again.append(t)
                        elif ok and served_empty(
                            t, split.get(t), window_start, window_end
                        ):
                            unserved.add(t)
                            again.append(t)
                    for i in range(0, len(again), YFINANCE_RETRY_BATCH):
                        pending.append(
                            (
                                window_start,
                                window_end,
                                again[i : i + YFINANCE_RETRY_BATCH],
                            )
                        )
                if not pending:
                    break
        if rate_limited or unserved:
            from screener.logging_config import get_logger

            get_logger(__name__).warning(
                "yfinance_rate_limited",
                count=len(rate_limited),
                tickers=sorted(rate_limited)[:20],
                unserved_count=len(unserved),
                unserved_tickers=sorted(unserved)[:20],
                reason=(
                    "Yahoo throttled, or served no bars for, every download "
                    "attempt at these names; their bars were not refreshed "
                    "this run"
                ),
            )

        downloaded_by_ticker: dict[str, pd.DataFrame] = {}
        download_ok: dict[str, bool] = {}
        served_by_chunk: dict[str, dict[pd.Timestamp, bool]] = {}
        for batch, downloaded, ok, window_start in downloads:
            for ticker in batch:
                norm = downloaded.get(ticker, _empty_ohlcv_frame())
                served = served_by_chunk.setdefault(ticker, {})
                served[window_start] = served.get(window_start, False) or not (
                    norm.empty
                )
                if self.auto_adjust:
                    norm = apply_full_price_adjustment(norm)
                downloaded_by_ticker[ticker] = _merge_cached(
                    downloaded_by_ticker.get(ticker), norm, self.interval
                )
                download_ok[ticker] = download_ok.get(ticker, True) and ok
        for ticker in rate_limited | unserved:
            download_ok[ticker] = False
        for ticker, served in served_by_chunk.items():
            flags = [served[key] for key in sorted(served)]
            if any(
                not flag and any(flags[:i]) and any(flags[i + 1 :])
                for i, flag in enumerate(flags)
            ):
                download_ok[ticker] = False
        incomplete: set[str] = set()
        for ticker, (window_first, window_last) in window_by_ticker.items():
            stored_frame = cached_by_ticker.get(ticker)
            if stored_frame is None:
                continue
            known = _range_slice(
                stored_frame,
                max(window_first, servable_from.get(ticker, window_first)),
                window_last,
            )
            reply = downloaded_by_ticker.get(ticker, _empty_ohlcv_frame())
            if not _reply_covers(reply, known):
                incomplete.add(ticker)
                if reply.empty:
                    download_ok[ticker] = False
        _warn_incomplete_replies("yfinance", incomplete)
        leftover: list[tuple[str, pd.DataFrame]] = []
        unverified: list[str] = []
        rescaled: dict[str, pd.DataFrame] = {}
        for ticker in dict.fromkeys(t for group in missing.values() for t in group):
            cache_key = self._cache_key(ticker)
            norm = downloaded_by_ticker.get(ticker, _empty_ohlcv_frame())
            coverage_bounds = None
            if ticker not in tail_refresh_tickers:
                if not norm.empty:
                    _clear_empty_history(cache_key, self.cache_dir)
                    if ticker not in incomplete:
                        coverage_bounds = (norm.index.min(), norm.index.max())
                elif ticker not in replace_whole and download_ok.get(ticker, False):
                    _record_empty_history(
                        cache_key, *window_by_ticker[ticker], self.cache_dir
                    )
            stored = cached_by_ticker.get(ticker)
            norm = drop_incomplete_sessions(norm, ticker, interval=self.interval)
            replaceable = True
            if ticker not in replace_whole and (
                _overlap_rescaled(stored, norm, self.interval)
                or _overlap_rebased(stored, norm, self.interval)
                or cache_merge_needs_full_download(stored, norm)
            ):
                _clear_rescaled_coverage(ticker, cache_key, self.cache_dir)
                if not (self.refresh and _reply_replaces(norm, stored)):
                    rescaled[ticker] = norm
                    continue
                stored = None
            if ticker in replace_whole and stored is not None:
                first = first_replies.get(ticker)
                replaceable = _reply_replaces(norm, stored, observed=first)
                if not replaceable:
                    usable = _repair_window(
                        first,
                        norm,
                        stored,
                        start_ts,
                        end_ts,
                        self.interval,
                        servable_from=servable_from.get(ticker),
                    )
                    if usable is not None:
                        results[ticker] = _yahoo_window(
                            ticker, usable, start_ts, end_ts
                        )
                        continue
                    if self.strict:
                        unverified.append(ticker)
                        continue
                    old_marker = _cache_path(cache_key, self.cache_dir).with_suffix(
                        ".scale.json"
                    )
                    if first is not None or old_marker.is_file():
                        from screener.logging_config import get_logger

                        get_logger(__name__).warning(
                            "price_scale_unverified",
                            ticker=ticker,
                            reason=(
                                "Yahoo did not return every cached session. Serving "
                                "the old history with an unverified price scale. "
                                "The next fetch will retry."
                            ),
                        )
                        results[ticker] = _yahoo_window(
                            ticker, stored, start_ts, end_ts
                        )
                        continue
                stored = None
            merged = _merge_cached(stored, norm, self.interval)
            if (
                self.strict
                and self.refresh
                and not first_replies
                and norm.empty
                and stored is not None
                and not stored.empty
            ):
                leftover.append((ticker, stored))
            if (
                not merged.empty
                and replaceable
                and download_ok.get(ticker, False)
                and (not norm.empty or ticker not in tail_refresh_tickers)
            ):
                saved = _save_cache(cache_key, merged, self.cache_dir)
                if saved and not norm.empty:
                    _record_scale_verified(cache_key, self.cache_dir)
                    if coverage_bounds is not None:
                        requested_first, requested_last = window_by_ticker[ticker]
                        _record_coverage(
                            cache_key,
                            requested_first,
                            _vendor_requested_last(ticker, requested_last),
                            *coverage_bounds,
                            self.cache_dir,
                        )
            results[ticker] = _yahoo_window(ticker, merged, start_ts, end_ts)
        failures = []
        if unverified:
            failures.append(
                "Yahoo could not verify the cached price scale for "
                + ", ".join(unverified)
            )
        if leftover:
            failures.append(
                str(
                    _strict_refresh_stale_data_error(
                        leftover,
                        as_of=end_ts,
                        rate_limited=rate_limited,
                        unserved=unserved,
                    )
                )
            )
        return results, rescaled, failures


_FMP_INTRADAY_INTERVALS = {
    "1m": "1min",
    "5m": "5min",
    "15m": "15min",
    "30m": "30min",
    "1h": "1hour",
}


def _fmp_cache_key(ticker: str, auto_adjust: bool, interval: str = "1d") -> str:
    base = ticker if interval == "1d" else f"{ticker}__{interval}"
    if auto_adjust and interval == "1d":
        return f"fmp_{base}__full_turnover_v4"
    return f"fmp_{base}__full_turnover_v3" if auto_adjust else f"fmp_{base}__raw_v3"


def _normalize_fmp_historical(
    payload: object, auto_adjust: bool, interval: str = "1d"
) -> pd.DataFrame:
    rows: object
    if interval == "1d":
        if not isinstance(payload, dict):
            return _empty_ohlcv_frame()
        rows = payload.get("historical")
    else:
        # The intraday historical-chart endpoint returns a bare list of bars
        # (newest first) instead of a dict with a "historical" key.
        rows = payload
    if not isinstance(rows, list) or not rows:
        return _empty_ohlcv_frame()

    df = pd.DataFrame(rows)
    if "date" not in df.columns:
        return _empty_ohlcv_frame()

    rename = {
        "open": "open",
        "high": "high",
        "low": "low",
        "close": "close",
        "volume": "volume",
        "adjClose": "adj_close",
    }
    keep = [source for source in rename if source in df.columns]
    out = df[["date", *keep]].rename(columns=rename).copy()
    out.index = pd.to_datetime(out.pop("date"), errors="coerce")
    out = out[out.index.notna()]
    idx = cast(pd.DatetimeIndex, out.index)
    if interval == "1d":
        if idx.tz is not None:
            idx = idx.tz_localize(None)
        out.index = idx.normalize()
    else:
        # FMP intraday timestamps are US/Eastern wall-clock with no tz marker.
        # Convert to naive UTC so FMP bars land on the same simulation calendar
        # as yfinance intraday bars (see _naive_normalized_index).
        if idx.tz is None:
            idx = idx.tz_localize("America/New_York")
        out.index = idx.tz_convert("UTC").tz_localize(None)

    for col in [*OHLCV_COLUMNS, "adj_close"]:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")
    if "close" in out.columns and "volume" in out.columns:
        out["dollar_volume"] = out["close"] * out["volume"]
    if auto_adjust and "adj_close" in out.columns and "close" in out.columns:
        out["raw_close"] = out["close"].astype(float)
        factor = out["adj_close"] / out["close"].replace(0, pd.NA)
        for col in ["open", "high", "low", "close"]:
            if col in out.columns:
                out[col] = out[col] * factor
    keep_cols = [
        col
        for col in [*OHLCV_COLUMNS, "adj_close", "dollar_volume", "raw_close"]
        if col in out.columns
    ]
    out = drop_incomplete_bars(out[keep_cols])
    return out[~out.index.duplicated(keep="last")].sort_index()


class FMPPriceFetcher:
    PRICE_TIMEOUT_SECONDS = 30.0

    daily_path = "historical-price-full"
    intraday_path = "historical-chart"

    def __init__(
        self,
        api_key: str | None = None,
        cache_dir: Path | None = None,
        auto_adjust: bool = True,
        refresh: bool = False,
        session: requests.Session | None = None,
        interval: str = "1d",
        max_workers: int = 8,
        strict: bool = False,
    ) -> None:
        if interval != "1d" and interval not in _FMP_INTRADAY_INTERVALS:
            raise ValueError(
                f"FMPPriceFetcher supports intervals '1d' and "
                f"{sorted(_FMP_INTRADAY_INTERVALS)}; got {interval!r}"
            )
        self.interval = interval
        self.api_key = api_key or resolve_api_key()
        if not self.api_key:
            raise ValueError("FMP_API_KEY is required to use the FMP price fetcher")
        self.cache_dir = cache_dir or FMP_CACHE_DIR
        self.auto_adjust = bool(auto_adjust)
        self.refresh = bool(refresh)
        self.strict = bool(strict)
        self.max_workers = max(1, int(max_workers))
        self.session = session or requests.Session()
        if hasattr(self.session, "mount"):
            adapter = HTTPAdapter(
                pool_connections=self.max_workers, pool_maxsize=self.max_workers
            )
            self.session.mount("http://", adapter)
            self.session.mount("https://", adapter)
        self.client = FmpClient(
            self.api_key,
            base_url=FMP_V3_BASE_URL,
            timeout=self.PRICE_TIMEOUT_SECONDS,
            session=self.session,
        )

    def fetch(
        self, tickers: Iterable[str], start: date, end: date
    ) -> dict[str, pd.DataFrame]:
        start_ts, end_ts = _inclusive_fetch_bounds(start, end, self.interval)
        ticker_list = [t for t in dict.fromkeys(tickers) if t]
        if not ticker_list:
            return {}
        incomplete: list[str] = []
        first_replies: dict[str, pd.DataFrame] = {}

        def fetch_ticker(
            ticker: str, force_full: bool = False
        ) -> tuple[str, pd.DataFrame, pd.DataFrame | None, bool]:
            cache_key = _fmp_cache_key(ticker, self.auto_adjust, self.interval)
            stored = drop_incomplete_sessions(
                _load_cached(cache_key, self.cache_dir, self.interval),
                ticker,
                interval=self.interval,
            )
            if stored is not None and not stored.empty:
                _drop_contradicted_markers(cache_key, stored, self.cache_dir)
            distrust_cache = self.refresh or force_full
            fetch_end = end_ts
            cached = None if distrust_cache else stored
            covered_start, covered_end = _covered_window(
                start_ts,
                end_ts,
                (None, None)
                if distrust_cache
                else _load_coverage(cache_key, self.cache_dir),
            )
            if (
                not distrust_cache
                and cached is not None
                and _has_range(cached, covered_start, covered_end, self.interval)
            ):
                cache_file = _cache_path(cache_key, self.cache_dir)
                missing_final = self.interval == "1d" and _missing_final_sessions(
                    ticker, cached, covered_end, cache_file
                )
                if not missing_final and not _needs_tail_refresh(cache_file, end_ts):
                    return ticker, _range_slice(cached, start_ts, end_ts), None, False
                fetch_start = cached.index.max() - pd.Timedelta(days=7)
                is_tail_refresh = not missing_final
            else:
                fetch_start = start_ts
                is_tail_refresh = False
                if force_full and stored is not None and not stored.empty:
                    fetch_start = min(start_ts, stored.index.min())
                    fetch_end = max(end_ts, stored.index.max())
                if not distrust_cache and _has_empty_history(
                    cache_key, start_ts, end_ts, self.cache_dir
                ):
                    in_range = (
                        _range_slice(cached, start_ts, end_ts)
                        if cached is not None and not cached.empty
                        else pd.DataFrame(columns=OHLCV_COLUMNS)
                    )
                    return ticker, in_range, None, False

            if self.interval == "1d":
                path = f"{self.daily_path}/{ticker}"
            else:
                fmp_interval = _FMP_INTRADAY_INTERVALS[self.interval]
                path = f"{self.intraday_path}/{fmp_interval}/{ticker}"

            def request_payload(path: str = path) -> object:
                return self.client.get(
                    path,
                    {
                        "from": fetch_start.date().isoformat(),
                        "to": fetch_end.date().isoformat(),
                    },
                )

            empty_payload: tuple[bool, object] = (False, {})
            ok, payload = call_with_resilience(
                "fmp",
                f"historical prices {ticker}",
                lambda: (True, request_payload()),
                fallback=empty_payload,
            )
            norm = _normalize_fmp_historical(payload, self.auto_adjust, self.interval)
            known = (
                _range_slice(stored, fetch_start, fetch_end)
                if stored is not None
                else _empty_ohlcv_frame()
            )
            complete = _reply_covers(norm, known)
            if not complete:
                incomplete.append(ticker)
                ok = ok and not norm.empty
            coverage_bounds = None
            if not is_tail_refresh:
                if not norm.empty:
                    _clear_empty_history(cache_key, self.cache_dir)
                    if ok and complete:
                        coverage_bounds = (norm.index.min(), norm.index.max())
                elif ok:
                    _record_empty_history(
                        cache_key, fetch_start, fetch_end, self.cache_dir
                    )
                    if stored is not None and not stored.empty:
                        _record_coverage(
                            cache_key,
                            fetch_start,
                            _vendor_requested_last(ticker, end_ts),
                            stored.index.min(),
                            stored.index.max(),
                            self.cache_dir,
                        )
            norm = drop_incomplete_sessions(norm, ticker, interval=self.interval)
            leftover_cache = (
                stored
                if (
                    self.strict
                    and self.refresh
                    and not force_full
                    and norm.empty
                    and stored is not None
                    and not stored.empty
                )
                else None
            )
            rescaled_here = not force_full and (
                _overlap_rescaled(stored, norm, self.interval)
                or _overlap_rebased(stored, norm, self.interval)
                or cache_merge_needs_full_download(stored, norm)
            )
            was_rescaled = rescaled_here and not (
                self.refresh and _reply_replaces(norm, stored)
            )
            if rescaled_here:
                _clear_rescaled_coverage(ticker, cache_key, self.cache_dir)
                if was_rescaled:
                    return ticker, _range_slice(norm, start_ts, end_ts), None, True
                stored = None
            replaceable = True
            if force_full:
                first = first_replies[ticker]
                replaceable = _reply_replaces(norm, stored, observed=first)
                if not replaceable:
                    usable = _repair_window(
                        first, norm, stored, start_ts, end_ts, self.interval
                    )
                    if usable is not None:
                        return (
                            ticker,
                            _range_slice(usable, start_ts, end_ts),
                            None,
                            False,
                        )
                    if self.strict:
                        leftover_cache = stored
                    norm = _empty_ohlcv_frame()
                else:
                    stored = None
            merged = _merge_cached(stored, norm, self.interval)
            if not merged.empty:
                if replaceable and (not norm.empty or (ok and not is_tail_refresh)):
                    saved = _save_cache(cache_key, merged, self.cache_dir)
                    if saved and not norm.empty and coverage_bounds is not None:
                        _record_coverage(
                            cache_key,
                            fetch_start,
                            _vendor_requested_last(ticker, fetch_end),
                            *coverage_bounds,
                            self.cache_dir,
                        )
                return (
                    ticker,
                    _range_slice(merged, start_ts, end_ts),
                    leftover_cache,
                    was_rescaled,
                )
            return (
                ticker,
                pd.DataFrame(columns=OHLCV_COLUMNS),
                leftover_cache,
                was_rescaled,
            )

        def run(
            names: list[str], force_full: bool
        ) -> list[tuple[str, pd.DataFrame, pd.DataFrame | None, bool]]:
            if len(names) == 1:
                return [fetch_ticker(names[0], force_full)]
            with ThreadPoolExecutor(
                max_workers=min(self.max_workers, len(names))
            ) as pool:
                return list(
                    pool.map(lambda name: fetch_ticker(name, force_full), names)
                )

        fetched = run(ticker_list, False)
        first_replies = {
            ticker: frame
            for ticker, frame, _cache, was_rescaled in fetched
            if was_rescaled
        }
        if first_replies:
            by_ticker = {row[0]: row for row in fetched}
            for row in run(sorted(first_replies), True):
                by_ticker[row[0]] = row
            fetched = [by_ticker[ticker] for ticker in ticker_list]
        _warn_incomplete_replies("fmp", set(incomplete))
        leftover = [
            (ticker, cache)
            for ticker, _frame, cache, _rescaled in fetched
            if cache is not None
        ]
        if leftover:
            raise _strict_refresh_stale_data_error(leftover, as_of=end_ts)
        results = {ticker: frame for ticker, frame, _cache, _rescaled in fetched}
        if self.interval == "1d":
            from screener.backtester.nse_prices import drop_false_nse_sessions

            drop_false_nse_sessions(
                results, self.cache_dir.parent / "india_pit" / "bhav.parquet"
            )
        return results


PRICE_SOURCE_KEY = "price_source"


def _label_source(frame: pd.DataFrame, source: str) -> pd.DataFrame:
    labelled = frame.copy(deep=False)
    inner = frame.attrs.get(PRICE_SOURCE_KEY)
    labelled.attrs[PRICE_SOURCE_KEY] = f"{source} via {inner}" if inner else source
    return labelled


class ExchangeFallbackPriceFetcher:
    def __init__(self, inner: PriceFetcher) -> None:
        self.inner = inner

    def fetch(
        self, tickers: Iterable[str], start: date, end: date
    ) -> dict[str, pd.DataFrame]:
        ticker_list = [ticker for ticker in tickers if ticker]
        stale_error: StaleDataError | None = None
        try:
            results = self.inner.fetch(ticker_list, start, end)
        except StaleDataError as exc:
            stale_error = exc
            results = {}

        retry = {
            ticker: f"{ticker[: -len('.NS')]}.BO"
            for ticker in dict.fromkeys(ticker_list)
            if ticker.endswith(".NS")
            and (results.get(ticker) is None or results[ticker].empty)
        }
        if not retry:
            if stale_error is not None:
                raise stale_error
            return results

        bse_error: StaleDataError | None = None
        try:
            bse_results = self.inner.fetch(retry.values(), start, end)
        except StaleDataError as exc:
            bse_error = exc
            bse_results = {}
        merged = dict(results)
        swapped: list[str] = []
        for ns_symbol, bo_symbol in retry.items():
            frame = bse_results.get(bo_symbol)
            if frame is not None and not frame.empty:
                merged[ns_symbol] = _label_source(frame, "BSE")
                swapped.append(ns_symbol)
        if swapped:
            from screener.logging_config import get_logger

            get_logger(__name__).warning(
                "nse_symbols_served_from_bse",
                count=len(swapped),
                tickers=sorted(swapped)[:20],
            )
        if stale_error is not None:
            still_stale = [
                ticker
                for ticker in dict.fromkeys(ticker_list)
                if merged.get(ticker) is None or merged[ticker].empty
            ]
            if still_stale:
                raise stale_error
        elif bse_error is not None:
            raise bse_error
        return merged


class FallbackPriceFetcher:
    def __init__(self, primary: PriceFetcher, fallback: PriceFetcher) -> None:
        self.primary = primary
        self.fallback = fallback

    def fetch(
        self, tickers: Iterable[str], start: date, end: date
    ) -> dict[str, pd.DataFrame]:
        ticker_list = [ticker for ticker in tickers if ticker]
        stale_error: StaleDataError | None = None
        try:
            primary_results = self.primary.fetch(ticker_list, start, end)
        except StaleDataError as exc:
            stale_error = exc
            primary_results = {}
        missing = [
            ticker
            for ticker in ticker_list
            if ticker not in primary_results
            or primary_results[ticker] is None
            or primary_results[ticker].empty
        ]
        if not missing:
            return primary_results

        try:
            fallback_results = self.fallback.fetch(missing, start, end)
        except StaleDataError as exc:
            if stale_error is not None:
                raise stale_error from exc
            raise
        results = dict(primary_results)
        for ticker in missing:
            frame = fallback_results.get(ticker)
            if frame is not None and not frame.empty:
                results[ticker] = _label_source(frame, "FMP")
            else:
                results.setdefault(ticker, pd.DataFrame(columns=OHLCV_COLUMNS))
        if stale_error is not None:
            still_stale = [
                ticker
                for ticker in missing
                if results.get(ticker) is None or results[ticker].empty
            ]
            if still_stale:
                raise stale_error
        return results


def build_price_fetcher(
    provider: str | None = None,
    *,
    auto_adjust: bool = True,
    refresh: bool = False,
    interval: str = "1d",
    strict: bool = False,
) -> PriceFetcher:
    load_env_file()
    resolved = (provider or os.environ.get("SCREENER_PRICE_PROVIDER") or "auto").lower()
    if resolved in {"auto", "default"}:
        primary = YFinancePriceFetcher(
            auto_adjust=auto_adjust,
            refresh=refresh,
            interval=interval,
            strict=strict,
        )
        if os.environ.get("FMP_API_KEY"):
            fallback = FMPPriceFetcher(
                auto_adjust=auto_adjust,
                refresh=refresh,
                interval=interval,
                strict=strict,
            )
            return ExchangeFallbackPriceFetcher(FallbackPriceFetcher(primary, fallback))
        return ExchangeFallbackPriceFetcher(primary)
    if resolved in {"yf", "yfinance"}:
        return ExchangeFallbackPriceFetcher(
            YFinancePriceFetcher(
                auto_adjust=auto_adjust,
                refresh=refresh,
                interval=interval,
                strict=strict,
            )
        )
    if resolved in {"fmp", "financialmodelingprep"}:
        return ExchangeFallbackPriceFetcher(
            FMPPriceFetcher(
                auto_adjust=auto_adjust,
                refresh=refresh,
                interval=interval,
                strict=strict,
            )
        )
    raise ValueError(f"Unknown price provider: {provider}")


def fetch_benchmark(
    symbol: str, start: date, end: date, fetcher: PriceFetcher
) -> pd.Series:
    return close_series_from_panel(fetcher.fetch([symbol], start, end), symbol)


def close_series_from_panel(panel: dict[str, pd.DataFrame], symbol: str) -> pd.Series:
    frame = panel.get(symbol)
    if frame is None or frame.empty:
        return pd.Series(
            index=pd.DatetimeIndex([], name="date"), dtype=float, name=symbol
        )
    return frame["close"].astype(float).rename(symbol)


def ensure_date(value) -> date:
    if isinstance(value, date) and not isinstance(value, datetime):
        return value
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, pd.Timestamp):
        return value.to_pydatetime().date()
    if isinstance(value, str):
        return datetime.fromisoformat(value).date()
    raise TypeError(f"Cannot convert {value!r} to date")
