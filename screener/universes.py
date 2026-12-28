from __future__ import annotations

import hashlib
import json
import logging
import tomllib
import warnings
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import date, timedelta
from enum import Enum
from pathlib import Path
from typing import Any, NamedTuple, cast

import pandas as pd
import requests
import yaml  # type: ignore[import-untyped]
from pydantic import BaseModel, ConfigDict, field_validator

from screener.cache import CACHE_AREA_DEFAULTS, is_fresh, write_text
from screener.resilience import RetryConfig, call_with_resilience

LOG = logging.getLogger(__name__)

CACHE_DIR = CACHE_AREA_DEFAULTS["universes"]

_UNIVERSE_CACHE_TTL_SECONDS = 12 * 60 * 60
_UNIVERSE_CACHE_PINNED_TTL_SECONDS = -1.0

UniverseName = str


def _universe_cache_ttl(as_of: date) -> float:
    if as_of < date.today():
        return _UNIVERSE_CACHE_PINNED_TTL_SECONDS
    return _UNIVERSE_CACHE_TTL_SECONDS


@dataclass(frozen=True)
class UniverseDefinition:
    name: str
    market: str
    benchmark: str
    loader: Callable[[], tuple[list[str], str]]


SNAPSHOT_OBSERVATION_GAP_WARN_DAYS = 180


@dataclass(frozen=True)
class SnapshotCoverageGap:
    prior_observation: date
    next_observation: date
    gap_days: int


@dataclass(frozen=True)
class SnapshotCoverageReport:
    observation_dates: tuple[date, ...]
    date_role: str
    gaps: tuple[SnapshotCoverageGap, ...]
    warned_gaps: tuple[SnapshotCoverageGap, ...]
    stale_final_days: int | None
    as_of: date
    warnings: tuple[str, ...]
    gap_warn_days: int = SNAPSHOT_OBSERVATION_GAP_WARN_DAYS


@dataclass(frozen=True)
class UniverseSelection:
    name: str
    market: str
    benchmark: str | None
    symbols: tuple[str, ...]
    source: str
    membership_windows: tuple[tuple[str, date, date | None], ...] = ()
    dynamic_size: int | None = None
    dynamic_lookback: int = 60
    dynamic_rebalance: str = "monthly"
    warnings: tuple[str, ...] = ()


_UNIVERSE_REGISTRY: dict[str, UniverseDefinition] = {}


def register_universe(definition: UniverseDefinition) -> None:
    key = definition.name.strip().lower()
    if not key:
        raise ValueError("universe name must not be empty")
    if key in _UNIVERSE_REGISTRY:
        raise ValueError(f"universe already registered: {key}")
    _UNIVERSE_REGISTRY[key] = definition


def available_universes() -> tuple[str, ...]:
    return tuple(sorted(_UNIVERSE_REGISTRY))


def get_universe_definition(name: str) -> UniverseDefinition:
    try:
        return _UNIVERSE_REGISTRY[name.strip().lower()]
    except KeyError as exc:
        choices = ", ".join(available_universes())
        raise ValueError(f"unknown universe: {name}; built-ins: {choices}") from exc


class UniverseSource(str, Enum):
    TICKERS = "tickers"
    FILE = "file"
    TV_LIQUIDITY = "tv_liquidity"
    INDEX_CURRENT = "index_current"
    INDEX_PIT = "index_pit"


class UniverseRequest(BaseModel):
    model_config = ConfigDict(frozen=True)

    source: UniverseSource
    market: str = ""
    tickers: tuple[str, ...] | None = None
    file: str | None = None
    comment_prefixes: tuple[str, ...] = ()
    limit: int = 0
    as_of: date | None = None
    index_name: UniverseName | None = None


def parse_ticker_csv(raw: str | None) -> list[str]:
    if not raw:
        return []
    return [token.strip() for token in raw.split(",") if token.strip()]


def read_universe_file(
    path: str | Path, *, comment_prefixes: tuple[str, ...] = ()
) -> list[str]:
    lines = Path(path).read_text().splitlines()
    out: list[str] = []
    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        if comment_prefixes and stripped.startswith(comment_prefixes):
            continue
        out.append(stripped)
    return out


def resolve_universe(
    request: UniverseRequest,
    *,
    tv_loader: Callable[[], list[str]] | None = None,
) -> list[str]:
    if request.tickers is not None:
        return list(request.tickers)
    if request.file is not None:
        return read_universe_file(
            request.file, comment_prefixes=request.comment_prefixes
        )
    if request.source is UniverseSource.TV_LIQUIDITY:
        if tv_loader is None:
            raise ValueError("TV liquidity source requires a tv_loader")
        return list(tv_loader())
    if request.source in (UniverseSource.INDEX_CURRENT, UniverseSource.INDEX_PIT):
        if request.index_name is None:
            raise ValueError(f"{request.source.value} source requires index_name")
        if request.source is UniverseSource.INDEX_CURRENT:
            return list(load_current_universe(request.index_name).symbols)
        return list(
            load_current_universe(request.index_name, as_of=request.as_of).symbols
        )
    raise ValueError(
        "no universe resolved: pass tickers or file for a "
        f"{request.source.value} request"
    )


def load_tv_liquidity_universe(
    market: str,
    universe_limit: int,
    *,
    cache_ttl: float | None = 900,
    refresh: bool = False,
) -> list[str]:
    from tradingview_screener import col

    from screener.markets import get_market
    from screener.scanner import scan

    price_floor = get_market(market).rs_breakout_min_close
    requested_limit = 5000 if universe_limit == 0 else universe_limit
    filters = [col("type") == "stock", col("close") >= price_floor]
    _total, df, _as_of = scan(
        market=market,
        filters=filters,
        limit=requested_limit,
        order_by="volume",
        cache_ttl=cache_ttl,
        refresh=refresh,
    )
    return [str(t) for t in df["name"].dropna().tolist()]


class Universe(BaseModel):
    name: UniverseName
    symbols: tuple[str, ...]
    source: str
    cached_path: Path

    model_config = ConfigDict(frozen=True)

    @field_validator("symbols")
    @classmethod
    def _validate_symbols(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        normalized = tuple(symbol.strip() for symbol in value if symbol.strip())
        if not normalized:
            raise ValueError("symbols must not be empty")
        return normalized

    @field_validator("source")
    @classmethod
    def _normalize_source(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("source must not be empty")
        return normalized


def _cache_path(name: UniverseName, as_of: date) -> Path:
    return CACHE_DIR / f"{name}_{as_of.isoformat()}.v2.txt"


def _write_cache(
    name: UniverseName,
    as_of: date,
    symbols: list[str],
    source: str,
    *,
    point_in_time: bool,
    metadata: dict[str, str] | None = None,
) -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = _cache_path(name, as_of)
    lines = [
        f"# universe={name}",
        f"# as_of={as_of.isoformat()}",
        f"# source={source}",
        f"# point_in_time={'true' if point_in_time else 'false'}",
        *(f"# {key}={value}" for key, value in (metadata or {}).items()),
        *symbols,
    ]
    write_text(path, "\n".join(lines) + "\n")
    return path


def _universe_cache_is_fresh(name: UniverseName, as_of: date) -> bool:
    return is_fresh(_cache_path(name, as_of), _universe_cache_ttl(as_of))


def _read_cache(
    name: UniverseName, as_of: date
) -> tuple[Universe, bool, dict[str, str]] | None:
    path = _cache_path(name, as_of)
    if not path.exists():
        return None
    source = "cache"
    point_in_time: bool | None = None
    metadata: dict[str, str] = {}
    symbols: list[str] = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("# source="):
            source = line.split("=", 1)[1]
            continue
        if line.startswith("# point_in_time="):
            point_in_time = line.split("=", 1)[1].strip().lower() == "true"
            continue
        if line.startswith("#"):
            key, sep, value = line[1:].partition("=")
            if sep:
                metadata[key.strip()] = value.strip()
            continue
        symbols.append(line)
    if not symbols or point_in_time is None:
        return None
    universe = Universe(
        name=name, symbols=tuple(symbols), source=source, cached_path=path
    )
    return universe, point_in_time, metadata


def load_current_universe(
    name: UniverseName,
    *,
    as_of: date | None = None,
    use_cache: bool = True,
) -> Universe:
    name = name.strip().lower()
    as_of = as_of or date.today()
    is_past = as_of < date.today()
    cached = _read_cache(name, as_of)
    if use_cache and cached is not None and _universe_cache_is_fresh(name, as_of):
        universe, point_in_time, metadata = cached
        if name == "sp500" and is_past and not _sp500_pit_cache_is_reusable(metadata):
            LOG.debug(
                "%s cache for as_of=%s records no source revision; recomputing",
                name,
                as_of.isoformat(),
            )
        else:
            if is_past and not point_in_time:
                _warn_not_point_in_time(name, as_of)
            return universe
    normalized_name = name.strip().lower()
    definition = (
        None if normalized_name == "sp500" else get_universe_definition(normalized_name)
    )
    sp500_revid: int | None = None
    try:
        if definition is None:
            pit = _fetch_sp500_pit(as_of, use_cache=use_cache)
            symbols, source, point_in_time = pit.symbols, pit.source, pit.point_in_time
            sp500_revid = pit.revid
        else:
            symbols, source = definition.loader()
            point_in_time = not is_past
    except Exception as exc:
        if cached is None:
            raise
        universe, cached_point_in_time, _ = cached
        LOG.warning(
            "Serving stale %s universe cache from %s due to constituent "
            "fetch failure: %r",
            name,
            universe.cached_path,
            exc,
        )
        if is_past and not cached_point_in_time:
            _warn_not_point_in_time(name, as_of)
        return universe
    if is_past and not point_in_time:
        _warn_not_point_in_time(name, as_of)
    write_metadata = (
        {"sp500_pit_revid": str(sp500_revid)} if sp500_revid is not None else None
    )
    path = _write_cache(
        name,
        as_of,
        symbols,
        source,
        point_in_time=point_in_time,
        metadata=write_metadata,
    )
    return Universe(name=name, symbols=tuple(symbols), source=source, cached_path=path)


def _warn_not_point_in_time(name: UniverseName, as_of: date) -> None:
    message = (
        f"{name} membership for as_of={as_of.isoformat()} could not be fully "
        f"reconstructed and is NOT point-in-time: it is survivorship-biased "
        f"(removed/delisted names may be missing and post-as_of additions may "
        f"be present). Treat historical results from this universe with caution."
    )
    LOG.warning(message)
    warnings.warn(message, stacklevel=3)


_SP500_SOURCE = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
_SP500_PAGE_TITLE = "List of S&P 500 companies"
_WIKIPEDIA_API = "https://en.wikipedia.org/w/api.php"
_WIKIPEDIA_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "KHTML, like Gecko) Chrome/122.0 Safari/537.36"
    )
}
_SP500_MIN_CONSTITUENT_ROWS = 400


def _read_sp500_html() -> list[pd.DataFrame]:
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
            "KHTML, like Gecko) Chrome/122.0 Safari/537.36"
        )
    }
    resp = call_with_resilience(
        "wikipedia",
        "sp500 constituents",
        lambda: _checked_get(_SP500_SOURCE, headers=headers, timeout=30),
        fallback=None,
    )
    if resp is None:
        raise RuntimeError("S&P 500 constituents unavailable")
    from io import StringIO

    tables = pd.read_html(StringIO(resp.text))
    if not tables:
        raise RuntimeError("S&P 500 constituents table not found")
    return tables


def _fetch_sp500_table() -> pd.DataFrame:
    df = _read_sp500_html()[0]
    if "Symbol" not in df.columns:
        raise RuntimeError("S&P 500 constituents table missing Symbol column")
    return df


def _normalize_sp500_symbols(raw: pd.Series) -> pd.Series:
    return raw.astype(str).str.strip().str.upper().str.replace(".", "-", regex=False)


def _sp500_live_cache_path(as_of: date) -> Path:
    return CACHE_DIR / f"sp500_live_{as_of.isoformat()}.json"


def _fetch_sp500(*, use_cache: bool = True) -> tuple[list[str], str]:
    path = _sp500_live_cache_path(date.today())
    if use_cache and path.exists():
        try:
            cached = json.loads(path.read_text())
        except (OSError, ValueError):
            LOG.debug("sp500 live cache at %s unreadable; refetching", path)
        else:
            if isinstance(cached, list) and cached:
                return cast(list[str], cached), _SP500_SOURCE
    df = _fetch_sp500_table()
    symbols = _dedupe(_normalize_sp500_symbols(df["Symbol"].dropna()).tolist())
    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        write_text(path, json.dumps(symbols))
    except (OSError, ValueError):
        LOG.debug("sp500 live cache at %s not writable", path)
    return symbols, _SP500_SOURCE


_SP500_ONE_MISSED_SAMPLE = timedelta(days=100)
_RETRY_EXCEPT_RATE_LIMITS = RetryConfig(wait_on_rate_limit=False)


def _checked_get(url: str, **kwargs: Any) -> Any:
    resp = requests.get(url, **kwargs)
    resp.raise_for_status()
    return resp


def _sp500_revision_cache_path(revid: int) -> Path:
    return CACHE_DIR / f"sp500_revision_{revid}.json"


def _sp500_revision_source(revid: int) -> str:
    return f"https://en.wikipedia.org/w/index.php?oldid={revid}"


def _sp500_pit_cache_is_reusable(metadata: dict[str, str]) -> bool:
    return bool(metadata.get("sp500_pit_revid"))


def _sp500_revision_id_cache_path(as_of: date) -> Path:
    return CACHE_DIR / f"sp500_revision_id_{as_of.isoformat()}.json"


def _sp500_revision_id_at(as_of: date, *, use_cache: bool = True) -> int | None:
    cacheable = use_cache and as_of < date.today()
    path = _sp500_revision_id_cache_path(as_of)
    if cacheable and path.exists():
        try:
            return int(json.loads(path.read_text()))
        except (OSError, ValueError, TypeError):
            LOG.debug("sp500 revision id cache at %s unreadable; refetching", path)
    resp = call_with_resilience(
        "wikipedia",
        "sp500 revision id",
        lambda: _checked_get(
            _WIKIPEDIA_API,
            params={
                "action": "query",
                "prop": "revisions",
                "titles": _SP500_PAGE_TITLE,
                "rvlimit": "1",
                "rvdir": "older",
                "rvstart": f"{as_of.isoformat()}T23:59:59Z",
                "rvprop": "ids",
                "format": "json",
                "formatversion": "2",
            },
            headers=_WIKIPEDIA_HEADERS,
            timeout=30,
        ),
        fallback=None,
        retry=_RETRY_EXCEPT_RATE_LIMITS,
    )
    if resp is None:
        return None
    pages = cast(list[Any], resp.json()["query"]["pages"])
    revisions = pages[0].get("revisions") if pages else None
    if not revisions:
        return None
    revid = int(revisions[0]["revid"])
    if cacheable:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        write_text(path, json.dumps(revid))
    return revid


def _sp500_symbols_from_revision_html(html: str) -> list[str] | None:
    from io import StringIO

    for table in pd.read_html(StringIO(html)):
        columns = {str(column).strip().lower(): column for column in table.columns}
        column = columns.get("symbol") or columns.get("ticker symbol")
        if column is None or len(table) < _SP500_MIN_CONSTITUENT_ROWS:
            continue
        symbols = _normalize_sp500_symbols(table[column].dropna()).tolist()
        return _dedupe([symbol for symbol in symbols if symbol and symbol != "NAN"])
    return None


def _sp500_revision_members(revid: int, *, use_cache: bool = True) -> list[str] | None:
    path = _sp500_revision_cache_path(revid)
    if use_cache and path.exists():
        try:
            return cast(list[str], json.loads(path.read_text()))
        except (OSError, ValueError):
            LOG.debug("sp500 revision cache at %s unreadable; refetching", path)
    resp = call_with_resilience(
        "wikipedia",
        "sp500 revision constituents",
        lambda: _checked_get(
            _WIKIPEDIA_API,
            params={
                "action": "parse",
                "oldid": str(revid),
                "prop": "text",
                "format": "json",
                "formatversion": "2",
            },
            headers=_WIKIPEDIA_HEADERS,
            timeout=30,
        ),
        fallback=None,
        retry=_RETRY_EXCEPT_RATE_LIMITS,
    )
    if resp is None:
        return None
    members = _sp500_symbols_from_revision_html(resp.json()["parse"]["text"])
    if members is None:
        return None
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    write_text(path, json.dumps(members))
    return members


def _fetch_sp500_revision_snapshot(
    as_of: date, *, use_cache: bool = True
) -> tuple[int, list[str]] | None:
    try:
        revid = _sp500_revision_id_at(as_of, use_cache=use_cache)
        if revid is None:
            return None
        members = _sp500_revision_members(revid, use_cache=use_cache)
    except Exception as exc:
        LOG.warning(
            "S&P 500 revision snapshot for %s unavailable: %r", as_of.isoformat(), exc
        )
        return None
    if not members:
        return None
    return revid, members


class _Sp500Pit(NamedTuple):
    symbols: list[str]
    source: str
    point_in_time: bool
    revid: int | None


def _fetch_sp500_pit(as_of: date, *, use_cache: bool = True) -> _Sp500Pit:
    if as_of >= date.today():
        symbols, source = _fetch_sp500(use_cache=use_cache)
        return _Sp500Pit(symbols, source, True, None)
    snapshot = _fetch_sp500_revision_snapshot(as_of, use_cache=use_cache)
    if snapshot is not None:
        revid, symbols = snapshot
        return _Sp500Pit(symbols, _sp500_revision_source(revid), True, revid)
    symbols, source = _fetch_sp500(use_cache=use_cache)
    return _Sp500Pit(symbols, source, False, None)


def _cached_sp500_members_before(sample: date) -> tuple[date, tuple[str, ...]] | None:
    prefix = "sp500_revision_id_"
    days = sorted(
        date.fromisoformat(path.stem.removeprefix(prefix))
        for path in CACHE_DIR.glob(f"{prefix}*.json")
    )
    for day in reversed(days):
        if not sample - _SP500_ONE_MISSED_SAMPLE <= day < sample:
            continue
        snapshot = _fetch_sp500_revision_snapshot(day)
        if snapshot is not None:
            return day, tuple(snapshot[1])
    return None


def _sp500_membership_history(
    *, start: date, end: date, use_cache: bool = True
) -> tuple[tuple[tuple[str, date, date | None], ...], tuple[str, ...]]:
    if end < start:
        raise ValueError("membership window end precedes start")
    sample_dates = [
        sample.date()
        for sample in pd.date_range(start, end, freq="QS", inclusive="both")
    ]
    if not sample_dates or sample_dates[0] > start:
        sample_dates.insert(0, start)
    if sample_dates[-1] < end:
        sample_dates.append(end)
    snapshots: list[tuple[date, tuple[str, ...]]] = []
    observed: tuple[date, tuple[str, ...]] | None = None
    carried: list[str] = []
    for sample in sample_dates:
        if sample >= date.today():
            observed = sample, tuple(_fetch_sp500(use_cache=use_cache)[0])
        else:
            snapshot = _fetch_sp500_revision_snapshot(sample, use_cache=use_cache)
            if snapshot is not None:
                observed = sample, tuple(snapshot[1])
            else:
                if observed is None and use_cache:
                    observed = _cached_sp500_members_before(sample)
                if observed is None or sample - observed[0] > _SP500_ONE_MISSED_SAMPLE:
                    LOG.warning(
                        "S&P 500 revision history has no membership within %d days "
                        "before %s; point-in-time membership is unavailable. If "
                        "Wikipedia was rate limited, run again later",
                        _SP500_ONE_MISSED_SAMPLE.days,
                        sample.isoformat(),
                    )
                    return (), ()
                carried.append(f"{sample.isoformat()} from {observed[0].isoformat()}")
        if snapshots and snapshots[-1][1] == observed[1]:
            continue
        snapshots.append((sample, observed[1]))
    warnings: tuple[str, ...] = ()
    if carried:
        warnings = (
            f"S&P 500 membership carried forward for {len(carried)} of "
            f"{len(sample_dates)} sample(s) that Wikipedia did not serve: "
            + ", ".join(carried),
        )
        LOG.warning("%s", warnings[0])
    return _windows_from_snapshots(snapshots), warnings


def load_sp500_membership_windows(
    *, start: date, end: date, use_cache: bool = True
) -> tuple[tuple[str, date, date | None], ...]:
    return _sp500_membership_history(start=start, end=end, use_cache=use_cache)[0]


NSE_REQUEST_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "KHTML, like Gecko) Chrome/122.0 Safari/537.36"
    )
}


_NSE_PLACEHOLDER_PREFIX = "DUMMY"


def parse_nse_index_csv(text: str, *, label: str, suffix: str = "") -> list[str]:
    from io import StringIO

    df = pd.read_csv(StringIO(text))
    symbol_col = "Symbol" if "Symbol" in df.columns else "SYMBOL"
    if symbol_col not in df.columns:
        raise RuntimeError(f"{label} CSV missing Symbol column")
    symbols = df[symbol_col].dropna().astype(str).str.strip().str.upper().tolist()
    return _dedupe(
        [
            f"{symbol}{suffix}"
            for symbol in symbols
            if not symbol.startswith(_NSE_PLACEHOLDER_PREFIX)
        ]
    )


def _fetch_nifty50() -> tuple[list[str], str]:
    source = "https://archives.nseindia.com/content/indices/ind_nifty50list.csv"
    resp = call_with_resilience(
        "nse",
        "nifty50 constituents",
        lambda: _checked_get(source, headers=NSE_REQUEST_HEADERS, timeout=30),
        fallback=None,
    )
    if resp is None:
        raise RuntimeError("Nifty 50 constituents unavailable")
    return parse_nse_index_csv(resp.text, label="Nifty 50 constituents"), source


_NIFTY500_SOURCE = "https://archives.nseindia.com/content/indices/ind_nifty500list.csv"


NSE_SYMBOL_SUFFIX = ".NS"


def _fetch_nifty500() -> tuple[list[str], str]:
    resp = call_with_resilience(
        "nse",
        "nifty500 constituents",
        lambda: _checked_get(_NIFTY500_SOURCE, headers=NSE_REQUEST_HEADERS, timeout=30),
        fallback=None,
    )
    if resp is None:
        raise RuntimeError("Nifty 500 constituents unavailable")
    symbols = parse_nse_index_csv(
        resp.text,
        label="Nifty 500 constituents",
        suffix=NSE_SYMBOL_SUFFIX,
    )
    return symbols, _NIFTY500_SOURCE


_SENSEX_SOURCE = "https://en.wikipedia.org/wiki/List_of_BSE_SENSEX_companies"


def _fetch_sensex() -> tuple[list[str], str]:
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
            "KHTML, like Gecko) Chrome/122.0 Safari/537.36"
        )
    }
    resp = call_with_resilience(
        "wikipedia",
        "sensex constituents",
        lambda: _checked_get(_SENSEX_SOURCE, headers=headers, timeout=30),
        fallback=None,
    )
    if resp is None:
        raise RuntimeError("Sensex constituents unavailable")
    from io import StringIO

    tables = pd.read_html(StringIO(resp.text))
    table = next((df for df in tables if "Symbol" in df.columns), None)
    if table is None:
        raise RuntimeError("Sensex constituents table missing Symbol column")
    if "Entry date" in table.columns:
        entry_dates = pd.to_datetime(
            table["Entry date"].astype(str).str.replace(r"\[.*", "", regex=True),
            errors="coerce",
            dayfirst=True,
        )
        table = table[entry_dates.isna() | (entry_dates.dt.date <= date.today())]
    symbols = table["Symbol"].dropna().astype(str).str.strip().str.upper().tolist()
    pre_filter_count = len(symbols)
    LOG.debug("sensex table yielded %d rows before .BO filter", pre_filter_count)
    symbols = [symbol for symbol in symbols if symbol.endswith(".BO")]
    if not 25 <= len(set(symbols)) <= 35:
        raise RuntimeError(
            f"Sensex constituent count failed validation: {len(set(symbols))} "
            f"of .BO-suffixed rows (from {pre_filter_count} table rows); "
            "upstream table format may have changed"
        )
    return _dedupe(symbols), _SENSEX_SOURCE


def _dedupe(symbols: list[str]) -> list[str]:
    return list(dict.fromkeys(s for s in symbols if s))


def _membership_cache_path(name: UniverseName, as_of: date) -> Path:
    return CACHE_DIR / f"{name}_membership_{as_of.isoformat()}.json"


def _read_membership_cache(path: Path) -> dict[str, date | None] | None:
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text())
        return {
            symbol: date.fromisoformat(added) if added else None
            for symbol, added in payload.items()
        }
    except (ValueError, OSError, AttributeError):
        LOG.debug("sp500 membership cache at %s unreadable; refetching", path)
        return None


def load_sp500_membership(
    *,
    as_of: date | None = None,
    use_cache: bool = True,
) -> dict[str, date | None]:
    as_of = as_of or date.today()
    path = _membership_cache_path("sp500", as_of)
    cached = _read_membership_cache(path)
    if use_cache and cached is not None and is_fresh(path, _universe_cache_ttl(as_of)):
        return cached

    try:
        df = _fetch_sp500_table()
    except Exception as exc:
        if cached is None:
            raise
        LOG.warning(
            "Serving stale sp500 membership cache from %s due to fetch failure: %r",
            path,
            exc,
        )
        return cached
    if "Date added" not in df.columns:
        raise RuntimeError("S&P 500 constituents table missing 'Date added' column")
    symbols = _normalize_sp500_symbols(df["Symbol"].astype(str))
    added = pd.to_datetime(df["Date added"], errors="coerce")
    membership: dict[str, date | None] = {}
    for symbol, added_ts in zip(symbols, added):
        if not symbol or symbol in membership:
            continue
        membership[symbol] = added_ts.date() if pd.notna(added_ts) else None

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    write_text(
        path,
        json.dumps(
            {
                symbol: added.isoformat() if added else None
                for symbol, added in membership.items()
            },
            indent=0,
        ),
    )
    return membership


def _load_definition_file(path: Path) -> tuple[Mapping[str, Any], str]:
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise ValueError(f"could not read universe config {path}: {exc}") from exc
    digest = hashlib.sha256(raw).hexdigest()[:12]
    try:
        if path.suffix.lower() == ".toml":
            payload = tomllib.loads(raw.decode())
        elif path.suffix.lower() in {".yaml", ".yml"}:
            payload = yaml.safe_load(raw.decode()) or {}
        elif path.suffix.lower() == ".json":
            payload = json.loads(raw)
        else:
            raise ValueError("universe config must be TOML, YAML, or JSON")
    except (
        UnicodeDecodeError,
        tomllib.TOMLDecodeError,
        yaml.YAMLError,
        json.JSONDecodeError,
    ) as exc:
        raise ValueError(f"could not parse universe config {path}: {exc}") from exc
    if not isinstance(payload, Mapping):
        raise ValueError("universe config must contain a top-level mapping")
    return payload, digest


def _config_entry(name: str, config_path: Path) -> tuple[Mapping[str, Any], str]:
    payload, digest = _load_definition_file(config_path)
    entries = payload.get("universes", payload)
    if not isinstance(entries, Mapping) or name not in entries:
        raise ValueError(f"universe {name!r} not found in {config_path}")
    entry = entries[name]
    if not isinstance(entry, Mapping):
        raise ValueError(f"universe {name!r} must be a mapping")
    return entry, digest


def configured_universe_names(config_path: str | Path) -> tuple[str, ...]:
    payload, _ = _load_definition_file(Path(config_path))
    entries = payload.get("universes", payload)
    if not isinstance(entries, Mapping):
        raise ValueError("universes must be a mapping")
    return tuple(sorted(str(name) for name in entries))


def sync_universe_snapshot(
    name: str,
    *,
    output: str | Path,
    as_of: date | None = None,
    use_cache: bool = False,
) -> tuple[Path, bool, int]:
    effective = as_of or date.today()
    loaded = load_current_universe(name, as_of=effective, use_cache=use_cache)
    path = Path(output).expanduser()
    existing = pd.DataFrame(columns=["effective_date", "symbol"])
    if path.exists():
        existing = pd.read_csv(path, dtype=str)
        required = {"effective_date", "symbol"}
        if not required.issubset(existing.columns):
            raise ValueError(
                f"snapshot CSV {path} requires columns: effective_date, symbol"
            )
    normalized = tuple(dict.fromkeys(symbol.strip() for symbol in loaded.symbols))
    if not existing.empty:
        latest_date = str(existing["effective_date"].max())
        latest = tuple(
            existing.loc[existing["effective_date"] == latest_date, "symbol"]
            .dropna()
            .astype(str)
            .tolist()
        )
        if set(latest) == set(normalized):
            return path, False, len(normalized)
        if effective < date.fromisoformat(latest_date):
            raise ValueError(
                f"cannot append {effective.isoformat()} before latest snapshot {latest_date}"
            )
    addition = pd.DataFrame(
        {
            "effective_date": [effective.isoformat()] * len(normalized),
            "symbol": normalized,
        }
    )
    if not existing.empty:
        existing = existing[existing["effective_date"] != effective.isoformat()]
    combined = pd.concat([existing, addition], ignore_index=True)
    combined = combined.sort_values(["effective_date", "symbol"], kind="stable")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    combined.to_csv(temporary, index=False)
    temporary.replace(path)
    return path, True, len(normalized)


def _normalized_symbols(values: Any) -> tuple[str, ...]:
    if not isinstance(values, (list, tuple)):
        raise ValueError("symbols must be a list")
    symbols = tuple(
        dict.fromkeys(
            str(value).strip().upper() for value in values if str(value).strip()
        )
    )
    if not symbols:
        raise ValueError("universe symbols must not be empty")
    return symbols


def _read_snapshot_source(source: str, *, base_dir: Path) -> pd.DataFrame:
    if source.startswith(("https://", "http://")):
        resp = requests.get(source, timeout=30)
        resp.raise_for_status()
        from io import StringIO

        return pd.read_csv(StringIO(resp.text))
    path = Path(source)
    if not path.is_absolute():
        path = base_dir / path
    return pd.read_csv(path)


def _snapshot_date_column(frame: pd.DataFrame) -> str:
    for column in ("effective_date", "observation_date", "snapshot_date", "date"):
        if column in frame.columns:
            return column
    raise ValueError(
        "snapshot CSV requires symbol and observation_date/snapshot_date/"
        "effective_date columns"
    )


def _snapshot_date_role(column: str) -> str:
    if column in {"observation_date", "snapshot_date"}:
        return "archive_observation_date"
    return "declared_date_role_unverified"


def report_snapshot_observation_coverage(
    observation_dates: list[date] | tuple[date, ...],
    *,
    as_of: date,
    date_role: str = "archive_observation_date",
    gap_warn_days: int = SNAPSHOT_OBSERVATION_GAP_WARN_DAYS,
) -> SnapshotCoverageReport:
    dates = tuple(sorted({day for day in observation_dates if day <= as_of}))
    gaps: list[SnapshotCoverageGap] = []
    for prior, nxt in zip(dates, dates[1:]):
        gaps.append(
            SnapshotCoverageGap(
                prior_observation=prior,
                next_observation=nxt,
                gap_days=(nxt - prior).days,
            )
        )
    warned_gaps = tuple(gap for gap in gaps if gap.gap_days >= gap_warn_days)
    stale_final_days = (as_of - dates[-1]).days if dates else None
    warnings: list[str] = []
    if warned_gaps:
        largest = max(warned_gaps, key=lambda gap: gap.gap_days)
        preview = "; ".join(
            f"{gap.prior_observation.isoformat()}->{gap.next_observation.isoformat()}"
            f" ({gap.gap_days}d)"
            for gap in warned_gaps[:5]
        )
        more = "" if len(warned_gaps) <= 5 else f" (+{len(warned_gaps) - 5} more)"
        warnings.append(
            f"snapshot observation coverage has {len(warned_gaps)} gap(s) of "
            f"{gap_warn_days}+ calendar days (largest {largest.gap_days}d); "
            f"dates are {date_role}, not guaranteed index effective dates: "
            f"{preview}{more}. A long unchanged membership list is incomplete "
            "observation coverage, not proof the index was static or wrong."
        )
    if stale_final_days is not None and stale_final_days >= gap_warn_days:
        warnings.append(
            f"final snapshot observation {dates[-1].isoformat()} is "
            f"{stale_final_days} calendar days before as_of {as_of.isoformat()}; "
            f"membership is held forward from that {date_role} until the next "
            "observation, which may lag the true index change date."
        )
    return SnapshotCoverageReport(
        observation_dates=dates,
        date_role=date_role,
        gaps=tuple(gaps),
        warned_gaps=warned_gaps,
        stale_final_days=stale_final_days,
        as_of=as_of,
        warnings=tuple(warnings),
        gap_warn_days=gap_warn_days,
    )


def _snapshot_rows(
    entry: Mapping[str, Any], *, base_dir: Path, as_of: date
) -> tuple[list[tuple[date, tuple[str, ...]]], str]:
    raw_snapshots = entry.get("snapshots")
    rows: list[tuple[date, tuple[str, ...]]] = []
    date_role = "archive_observation_date"
    if isinstance(raw_snapshots, Mapping):
        for raw_date, raw_symbols in raw_snapshots.items():
            snapshot_date = date.fromisoformat(str(raw_date))
            if snapshot_date <= as_of:
                rows.append((snapshot_date, _normalized_symbols(raw_symbols)))
    else:
        source = entry.get("path") or entry.get("url")
        if not source:
            raise ValueError("snapshot universe requires snapshots, path, or url")
        frame = _read_snapshot_source(str(source), base_dir=base_dir)
        if "symbol" not in frame.columns:
            raise ValueError(
                "snapshot CSV requires symbol and observation_date/snapshot_date/"
                "effective_date columns"
            )
        date_col = _snapshot_date_column(frame)
        date_role = _snapshot_date_role(date_col)
        frame = frame.copy()
        frame[date_col] = pd.to_datetime(frame[date_col], errors="coerce")
        invalid = frame[date_col].isna()
        if invalid.any():
            rows_with_errors = ", ".join(str(i + 2) for i in frame.index[invalid][:10])
            raise ValueError(
                f"{source}: invalid {date_col} in CSV rows {rows_with_errors}"
            )
        for timestamp, group in frame.groupby(date_col, sort=True):
            snapshot_date = pd.Timestamp(cast(Any, timestamp)).date()
            if snapshot_date <= as_of:
                rows.append(
                    (snapshot_date, _normalized_symbols(group["symbol"].tolist()))
                )
    rows.sort(key=lambda row: row[0])
    if not rows:
        raise ValueError("snapshot universe has no snapshots on or before --end")
    return rows, date_role


def _windows_from_snapshots(
    snapshots: list[tuple[date, tuple[str, ...]]],
) -> tuple[tuple[str, date, date | None], ...]:
    windows: list[tuple[str, date, date | None]] = []
    for index, (effective, symbols) in enumerate(snapshots):
        until = snapshots[index + 1][0] if index + 1 < len(snapshots) else None
        windows.extend((symbol, effective, until) for symbol in symbols)
    return tuple(windows)


def _coverage_source_note(report: SnapshotCoverageReport) -> str:
    parts: list[str] = []
    if report.warned_gaps:
        largest = max(gap.gap_days for gap in report.warned_gaps)
        parts.append(
            f"{len(report.warned_gaps)} observation gap(s) >= "
            f"{report.gap_warn_days}d (largest {largest}d)"
        )
    if (
        report.stale_final_days is not None
        and report.stale_final_days >= report.gap_warn_days
    ):
        parts.append(f"final observation stale by {report.stale_final_days}d vs as_of")
    if not parts:
        return ""
    return (
        "; snapshot coverage: "
        + "; ".join(parts)
        + f"; dates are {report.date_role}, not guaranteed index effective dates"
    )


def load_universe_selection(
    name: str,
    *,
    market: str,
    as_of: date,
    config_path: str | Path | None = None,
    use_cache: bool = True,
    dynamic_base: str | None = None,
    dynamic_size: int = 100,
    dynamic_lookback: int = 60,
    dynamic_rebalance: str = "monthly",
    point_in_time: bool = False,
    start: date | None = None,
) -> UniverseSelection:
    key = name.strip().lower()
    if key == "dynamic":
        base = dynamic_base or ("nifty500" if market == "india" else "sp500")
        loaded = load_current_universe(base, as_of=as_of, use_cache=use_cache)
        definition = get_universe_definition(base)
        return UniverseSelection(
            name="dynamic",
            market=market,
            benchmark=definition.benchmark,
            symbols=loaded.symbols,
            source=f"dynamic base={base}; {loaded.source}",
            dynamic_size=_validate_dynamic_size(dynamic_size),
            dynamic_lookback=_validate_dynamic_lookback(dynamic_lookback),
            dynamic_rebalance=_validate_rebalance(dynamic_rebalance),
        )
    if key in _UNIVERSE_REGISTRY:
        definition = get_universe_definition(key)
        if definition.market != market:
            raise ValueError(
                f"universe {key!r} belongs to market {definition.market!r}, not {market!r}"
            )
        if key == "sp500" and point_in_time and start is not None:
            windows, carried = _sp500_membership_history(
                start=start, end=as_of, use_cache=use_cache
            )
            if windows:
                return UniverseSelection(
                    name=key,
                    market=definition.market,
                    benchmark=definition.benchmark,
                    symbols=tuple(dict.fromkeys(symbol for symbol, _, _ in windows)),
                    source="; ".join(
                        (f"{_SP500_SOURCE} (revision snapshots)", *carried)
                    ),
                    membership_windows=windows,
                    warnings=carried,
                )
        loaded = load_current_universe(key, as_of=as_of, use_cache=use_cache)
        return UniverseSelection(
            name=key,
            market=definition.market,
            benchmark=definition.benchmark,
            symbols=loaded.symbols,
            source=f"{loaded.source}; cache={loaded.cached_path}",
        )
    if config_path is None:
        choices = ", ".join((*available_universes(), "dynamic"))
        raise ValueError(
            f"custom universe {key!r} requires --universe-config; built-ins: {choices}"
        )
    path = Path(config_path)
    entry, digest = _config_entry(key, path)
    configured_market = str(entry.get("market", market)).strip().lower()
    if configured_market != market:
        raise ValueError(
            f"universe {key!r} belongs to market {configured_market!r}, not {market!r}"
        )
    kind = str(entry.get("type", "static")).strip().lower()
    benchmark = str(entry["benchmark"]).strip() if entry.get("benchmark") else None
    source = f"config:{path}#{key}@sha256:{digest}"
    if kind == "static":
        symbols = _normalized_symbols(entry.get("symbols"))
        return UniverseSelection(key, market, benchmark, symbols, source)
    if kind == "snapshots":
        snapshots, date_role = _snapshot_rows(entry, base_dir=path.parent, as_of=as_of)
        symbols = tuple(
            dict.fromkeys(symbol for _, members in snapshots for symbol in members)
        )
        coverage = report_snapshot_observation_coverage(
            [day for day, _members in snapshots],
            as_of=as_of,
            date_role=date_role,
        )
        for warning in coverage.warnings:
            LOG.warning("%s: %s", key, warning)
        source_with_coverage = source + _coverage_source_note(coverage)
        return UniverseSelection(
            key,
            market,
            benchmark,
            symbols,
            source_with_coverage,
            membership_windows=_windows_from_snapshots(snapshots),
            warnings=coverage.warnings,
        )
    if kind == "dynamic":
        if entry.get("symbols") is not None:
            symbols = _normalized_symbols(entry.get("symbols"))
        elif entry.get("path"):
            raw_path = Path(str(entry["path"]))
            if not raw_path.is_absolute():
                raw_path = path.parent / raw_path
            symbols = tuple(read_universe_file(raw_path, comment_prefixes=("#",)))
        else:
            base = str(entry.get("base", "")).strip().lower()
            if not base:
                raise ValueError("dynamic universe requires symbols, path, or base")
            symbols = load_current_universe(
                base, as_of=as_of, use_cache=use_cache
            ).symbols
        return UniverseSelection(
            key,
            market,
            benchmark,
            symbols,
            source,
            dynamic_size=_validate_dynamic_size(int(entry.get("size", dynamic_size))),
            dynamic_lookback=_validate_dynamic_lookback(
                int(entry.get("lookback", dynamic_lookback))
            ),
            dynamic_rebalance=_validate_rebalance(
                str(entry.get("rebalance", dynamic_rebalance))
            ),
        )
    raise ValueError(f"unsupported universe type {kind!r}")


def _validate_dynamic_size(value: int) -> int:
    if value <= 0:
        raise ValueError("dynamic universe size must be > 0")
    return value


def _validate_dynamic_lookback(value: int) -> int:
    if value < 2:
        raise ValueError("dynamic universe lookback must be >= 2")
    return value


def _validate_rebalance(value: str) -> str:
    normalized = value.strip().lower()
    if normalized not in {"daily", "weekly", "monthly", "quarterly"}:
        raise ValueError(
            "dynamic universe rebalance must be daily, weekly, monthly, or quarterly"
        )
    return normalized


register_universe(UniverseDefinition("sp500", "us", "SPY", _fetch_sp500))
register_universe(UniverseDefinition("nifty50", "india", "^NSEI", _fetch_nifty50))
register_universe(UniverseDefinition("nifty500", "india", "^NSEI", _fetch_nifty500))
register_universe(UniverseDefinition("sensex", "india", "^BSESN", _fetch_sensex))
