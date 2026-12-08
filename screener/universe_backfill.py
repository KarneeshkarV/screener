from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

import pandas as pd
import requests

from screener.universes import (
    NSE_REQUEST_HEADERS,
    NSE_SYMBOL_SUFFIX,
    parse_nse_index_csv,
)

LOG = logging.getLogger(__name__)

_CDX_ENDPOINT = "https://web.archive.org/cdx/search/cdx"
# ``id_`` asks the replay server for the stored bytes rather than a rewritten
# page, so the CSV comes back exactly as NSE served it on the crawl date.
_REPLAY_TEMPLATE = "https://web.archive.org/web/{timestamp}id_/{url}"
_MIN_MEMBERSHIP_OVERLAP = 0.5


@dataclass(frozen=True)
class BackfillSource:
    label: str
    urls: tuple[str, ...]
    suffix: str = ""
    min_symbols: int = 1


BACKFILL_SOURCES: dict[str, BackfillSource] = {
    "nifty50": BackfillSource(
        label="Nifty 50 constituents",
        urls=(
            "archives.nseindia.com/content/indices/ind_nifty50list.csv",
            "nsearchives.nseindia.com/content/indices/ind_nifty50list.csv",
            "www1.nseindia.com/content/indices/ind_nifty50list.csv",
            "www.nseindia.com/content/indices/ind_nifty50list.csv",
            "niftyindices.com/IndexConstituent/ind_nifty50list.csv",
            "www.niftyindices.com/IndexConstituent/ind_nifty50list.csv",
        ),
        min_symbols=40,
    ),
    "nifty500": BackfillSource(
        label="Nifty 500 constituents",
        urls=(
            "archives.nseindia.com/content/indices/ind_nifty500list.csv",
            "nsearchives.nseindia.com/content/indices/ind_nifty500list.csv",
            "www1.nseindia.com/content/indices/ind_nifty500list.csv",
            "www.nseindia.com/content/indices/ind_nifty500list.csv",
            "niftyindices.com/IndexConstituent/ind_nifty500list.csv",
            "www.niftyindices.com/IndexConstituent/ind_nifty500list.csv",
        ),
        suffix=NSE_SYMBOL_SUFFIX,
        min_symbols=400,
    ),
}


def backfillable_universes() -> tuple[str, ...]:
    return tuple(sorted(BACKFILL_SOURCES))


def get_backfill_source(name: str) -> BackfillSource:
    try:
        return BACKFILL_SOURCES[name.strip().lower()]
    except KeyError as exc:
        choices = ", ".join(backfillable_universes())
        raise ValueError(
            f"no archived constituent source for universe {name!r}; "
            f"available: {choices}"
        ) from exc


@dataclass(frozen=True)
class ArchivedSnapshot:
    observed: date
    timestamp: str
    url: str
    digest: str

    @property
    def replay_url(self) -> str:
        return _REPLAY_TEMPLATE.format(timestamp=self.timestamp, url=self.url)


@dataclass(frozen=True)
class BackfillResult:
    path: Path
    snapshots: tuple[ArchivedSnapshot, ...]
    symbols: tuple[str, ...]
    rows: int
    warnings: tuple[str, ...]


def _parse_timestamp(timestamp: str) -> date | None:
    try:
        return datetime.strptime(timestamp[:8], "%Y%m%d").date()
    except ValueError:
        return None


def _query_cdx(
    url: str, session: requests.Session, *, timeout: float
) -> list[list[str]]:
    response = session.get(
        _CDX_ENDPOINT,
        params={
            "url": url,
            "output": "json",
            "fl": "timestamp,original,digest,statuscode",
            "filter": "statuscode:200",
        },
        timeout=timeout,
    )
    response.raise_for_status()
    payload = response.json()
    return list(payload[1:]) if payload else []


def list_archived_snapshots(
    name: str,
    *,
    since: date | None = None,
    until: date | None = None,
    session: requests.Session | None = None,
    timeout: float = 60.0,
) -> tuple[tuple[ArchivedSnapshot, ...], tuple[str, ...]]:
    source = get_backfill_source(name)
    owned = session is None
    session = session or requests.Session()
    warnings: list[str] = []
    candidates: list[ArchivedSnapshot] = []
    try:
        for url in source.urls:
            try:
                rows = _query_cdx(url, session, timeout=timeout)
            except (requests.RequestException, ValueError) as exc:
                warnings.append(f"archive index unavailable for {url}: {exc!r}")
                continue
            for row in rows:
                if len(row) < 4:
                    continue
                timestamp, original, digest, _status = row[:4]
                observed = _parse_timestamp(str(timestamp))
                if observed is None:
                    continue
                if since is not None and observed < since:
                    continue
                if until is not None and observed > until:
                    continue
                candidates.append(
                    ArchivedSnapshot(
                        observed=observed,
                        timestamp=str(timestamp),
                        url=str(original),
                        digest=str(digest),
                    )
                )
    finally:
        if owned:
            session.close()
    candidates.sort(
        key=lambda snapshot: (snapshot.timestamp, snapshot.url, snapshot.digest)
    )
    by_date: dict[date, ArchivedSnapshot] = {}
    for snapshot in candidates:
        by_date[snapshot.observed] = snapshot
    kept: list[ArchivedSnapshot] = []
    for _observed, snapshot in sorted(by_date.items()):
        if kept and snapshot.digest == kept[-1].digest:
            continue
        kept.append(snapshot)
    return tuple(kept), tuple(warnings)


def fetch_snapshot_members(
    snapshot: ArchivedSnapshot,
    source: BackfillSource,
    *,
    session: requests.Session | None = None,
    timeout: float = 60.0,
) -> tuple[str, ...]:
    owned = session is None
    session = session or requests.Session()
    try:
        response = session.get(
            snapshot.replay_url, headers=NSE_REQUEST_HEADERS, timeout=timeout
        )
        response.raise_for_status()
        symbols = parse_nse_index_csv(
            response.text, label=source.label, suffix=source.suffix
        )
    finally:
        if owned:
            session.close()
    return tuple(symbols)


def _read_existing(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=["effective_date", "symbol"])
    existing = pd.read_csv(path, dtype=str)
    required = {"effective_date", "symbol"}
    if not required.issubset(existing.columns):
        raise ValueError(
            f"snapshot CSV {path} requires columns: effective_date, symbol"
        )
    return existing[["effective_date", "symbol"]].dropna()


def backfill_snapshots(
    name: str,
    *,
    output: str | Path,
    since: date | None = None,
    until: date | None = None,
    min_symbols: int | None = None,
    replace_existing: bool = False,
    session: requests.Session | None = None,
    timeout: float = 60.0,
) -> BackfillResult:
    source = get_backfill_source(name)
    if min_symbols is None:
        min_symbols = source.min_symbols
    if min_symbols < 1:
        raise ValueError(f"min_symbols must be at least 1, got {min_symbols}")
    snapshots, warnings = list_archived_snapshots(
        name, since=since, until=until, session=session, timeout=timeout
    )
    all_warnings = list(warnings)
    owned = session is None
    session = session or requests.Session()
    accepted: list[tuple[ArchivedSnapshot, tuple[str, ...]]] = []
    covered_dates: set[str] = set()
    previous: frozenset[str] | None = None
    try:
        for snapshot in snapshots:
            try:
                members = fetch_snapshot_members(
                    snapshot, source, session=session, timeout=timeout
                )
            except (requests.RequestException, ValueError, RuntimeError) as exc:
                all_warnings.append(
                    f"skipped crawl {snapshot.timestamp} of {snapshot.url}: {exc!r}"
                )
                continue
            if len(members) < min_symbols:
                all_warnings.append(
                    f"skipped crawl {snapshot.timestamp} of {snapshot.url}: "
                    f"{len(members)} symbols is below min_symbols {min_symbols}"
                )
                continue
            current = frozenset(members)
            if previous is not None:
                overlap = len(current & previous) / len(previous)
                if overlap < _MIN_MEMBERSHIP_OVERLAP:
                    all_warnings.append(
                        f"skipped crawl {snapshot.timestamp} of {snapshot.url}: "
                        f"only {overlap:.0%} of the previous membership survives, "
                        "which reads as a different document rather than a rebalance"
                    )
                    continue
            covered_dates.add(snapshot.observed.isoformat())
            if previous is not None and current == previous:
                continue
            previous = current
            accepted.append((snapshot, members))
    finally:
        if owned:
            session.close()

    if not accepted:
        detail = f"; {all_warnings[0]}" if all_warnings else ""
        raise RuntimeError(f"no usable archived snapshots for {name}{detail}")

    path = Path(output).expanduser()
    existing = _read_existing(path)
    existing_dates = set(existing["effective_date"]) if not existing.empty else set()
    superseded = covered_dates if replace_existing else set()
    if existing_dates and not replace_existing:
        conflicting = [
            snapshot
            for snapshot, _members in accepted
            if snapshot.observed.isoformat() in existing_dates
        ]
        for snapshot in conflicting:
            all_warnings.append(
                f"kept the existing snapshot for {snapshot.observed.isoformat()} "
                f"rather than the crawl {snapshot.timestamp} of {snapshot.url}; "
                "pass replace_existing to overwrite it"
            )
        accepted = [
            (snapshot, members)
            for snapshot, members in accepted
            if snapshot.observed.isoformat() not in existing_dates
        ]

    addition = pd.DataFrame(
        {
            "effective_date": [
                snapshot.observed.isoformat()
                for snapshot, members in accepted
                for _symbol in members
            ],
            "symbol": [symbol for _snapshot, members in accepted for symbol in members],
        }
    )
    replaced = superseded | (
        set(addition["effective_date"]) if not addition.empty else set()
    )
    if not existing.empty and replaced:
        existing = existing[~existing["effective_date"].isin(replaced)]
    frames = [frame for frame in (existing, addition) if not frame.empty]
    combined = (
        pd.concat(frames, ignore_index=True)
        if frames
        else pd.DataFrame(columns=["effective_date", "symbol"])
    )
    combined = combined.drop_duplicates(subset=["effective_date", "symbol"])
    combined = combined.sort_values(["effective_date", "symbol"], kind="stable")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    combined.to_csv(temporary, index=False)
    temporary.replace(path)
    LOG.info("backfilled %d snapshots for %s into %s", len(accepted), name, path)
    return BackfillResult(
        path=path,
        snapshots=tuple(snapshot for snapshot, _members in accepted),
        symbols=tuple(dict.fromkeys(combined["symbol"].tolist())),
        rows=len(combined),
        warnings=tuple(all_warnings),
    )
