from __future__ import annotations

import logging
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

from screener import _optional
from screener.cache import is_fresh, read_json, write_json
from screener.symbols import tv_to_yf

LOG = logging.getLogger(__name__)

CACHE_DIR = Path.home() / ".screener" / "sectors"
SECTOR_CACHE_TTL_SECONDS = 30 * 24 * 60 * 60
UNKNOWN_SECTOR = "UNKNOWN"

InfoFetcher = Callable[[str], Mapping[str, Any]]


def _cache_path(yf_symbol: str) -> Path:
    safe = yf_symbol.replace("/", "_").replace("\\", "_").replace(":", "_")
    return CACHE_DIR / f"{safe}.json"


def _default_info_fetcher(yf_symbol: str) -> Mapping[str, Any]:
    yf = _optional.load("yfinance")

    ticker = yf.Ticker(yf_symbol)
    info = getattr(ticker, "info", None)
    if not isinstance(info, Mapping):
        return {}
    return info


def _load_cached_sector(yf_symbol: str) -> str | None:
    path = _cache_path(yf_symbol)
    if not is_fresh(path, SECTOR_CACHE_TTL_SECONDS):
        return None
    payload = read_json(path, default=None)
    if not isinstance(payload, dict):
        return None
    sector = payload.get("sector")
    if not isinstance(sector, str) or not sector.strip():
        return None
    return sector.strip()


def _store_cached_sector(yf_symbol: str, sector: str) -> None:
    write_json(_cache_path(yf_symbol), {"symbol": yf_symbol, "sector": sector})


def _resolve_one(
    yf_symbol: str,
    *,
    use_cache: bool,
    info_fetcher: InfoFetcher,
) -> str:
    if use_cache:
        cached = _load_cached_sector(yf_symbol)
        if cached is not None:
            return cached
    try:
        info = info_fetcher(yf_symbol)
    except Exception as exc:
        LOG.debug("sector lookup failed for %s: %s", yf_symbol, exc)
        return UNKNOWN_SECTOR
    raw = info.get("sector") if isinstance(info, Mapping) else None
    sector = raw.strip() if isinstance(raw, str) and raw.strip() else UNKNOWN_SECTOR
    if use_cache:
        _store_cached_sector(yf_symbol, sector)
    return sector


def sector_by_ticker(
    tickers: Iterable[str],
    market: str,
    *,
    use_cache: bool = True,
    info_fetcher: InfoFetcher | None = None,
) -> dict[str, str]:
    fetcher = info_fetcher or _default_info_fetcher
    out: dict[str, str] = {}
    yf_to_sector: dict[str, str] = {}
    for raw in tickers:
        ticker = raw.strip()
        if not ticker:
            continue
        yf_symbol = tv_to_yf(ticker, market)
        if yf_symbol not in yf_to_sector:
            yf_to_sector[yf_symbol] = _resolve_one(
                yf_symbol, use_cache=use_cache, info_fetcher=fetcher
            )
        out[ticker] = yf_to_sector[yf_symbol]
    return out
