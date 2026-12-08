from __future__ import annotations

import logging
import urllib.parse

import pandas as pd

from screener import fmp
from screener.parallel import parallel_map
from screener.providers import CachedProvider, ProviderSpec

logger = logging.getLogger(__name__)

_FMP_INSTITUTIONAL_PROVIDER = CachedProvider(
    ProviderSpec(provider="fmp", namespace="fmp_institutional", ttl_seconds=86400)
)


def _aggregate_institutional_holders(rows: list[dict]) -> dict | None:
    if not rows:
        return None
    holders = 0
    total_shares = 0.0
    change_shares = 0.0
    has_change = False
    for row in rows:
        try:
            shares = float(row.get("shares") or 0.0)
        except (TypeError, ValueError):
            continue
        holders += 1
        total_shares += shares
        try:
            change = float(row["change"])
        except (KeyError, TypeError, ValueError):
            continue
        change_shares += change
        has_change = True
    if holders == 0:
        return None
    qoq_change: float | None = change_shares if has_change else None
    qoq_change_pct: float | None = None
    if has_change:
        prev_total = total_shares - change_shares
        if prev_total > 0:
            qoq_change_pct = change_shares / prev_total * 100.0
    return {
        "holders": holders,
        "total_shares": total_shares,
        "qoq_change_shares": qoq_change,
        "qoq_change_pct": qoq_change_pct,
    }


def _fetch_fmp_institutional_one(
    symbol: str,
    *,
    api_key: str,
    cache_ttl: float | None,
    refresh: bool,
) -> dict | None:
    def _fetch() -> dict | None:
        client = fmp.FmpClient(api_key, timeout=20)
        payload = client.get(f"institutional-holder/{urllib.parse.quote(symbol)}")
        rows = payload if isinstance(payload, list) else None
        if not rows:
            return None
        agg = _aggregate_institutional_holders(rows)
        if agg is None:
            return None
        return {"symbol": symbol, **agg}

    return _FMP_INSTITUTIONAL_PROVIDER.fetch(
        ("institutional_holder", symbol),
        _fetch,
        refresh=refresh,
        fallback=None,
        ttl_seconds=cache_ttl,
        operation=f"institutional holders {symbol}",
    )


def fetch_fmp_institutional(
    symbols: list[str],
    *,
    api_key: str,
    max_workers: int = 8,
    cache_ttl: float | None = 86400,
    refresh: bool = False,
) -> pd.DataFrame:
    if not symbols:
        return pd.DataFrame()
    rows = parallel_map(
        lambda s: _fetch_fmp_institutional_one(
            s,
            api_key=api_key,
            cache_ttl=cache_ttl,
            refresh=refresh,
        ),
        symbols,
        max_workers=max_workers,
    )
    return pd.DataFrame(rows)
