"""Dated exchange evidence for holdings, keyed by permanent security ID."""

from __future__ import annotations

import csv
from collections.abc import Iterable
from datetime import UTC, date, datetime, time
from functools import cached_property
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator


class _Record(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)


class Listing(_Record):
    security_id: str = Field(min_length=1)
    ticker: str = Field(min_length=1)
    listed_on: date
    available_at: AwareDatetime
    delisted_on: date | None = None
    delisting_available_at: AwareDatetime | None = None

    @model_validator(mode="after")
    def validate_range(self) -> Listing:
        if (self.delisted_on is None) != (self.delisting_available_at is None):
            raise ValueError(
                "delisted_on and delisting_available_at must be supplied together"
            )
        if self.delisted_on is not None and self.delisted_on < self.listed_on:
            raise ValueError("delisted_on precedes listed_on")
        return self


class CashSettlement(_Record):
    security_id: str = Field(min_length=1)
    available_at: AwareDatetime
    paid_at: AwareDatetime
    cash_per_share: float = Field(ge=0, allow_inf_nan=False)


class SellLock(_Record):
    security_id: str = Field(min_length=1)
    session: date
    available_at: AwareDatetime
    locked: bool


def bar_decision_time(stamp: pd.Timestamp, market: str, interval: str) -> datetime:
    """Daily decisions use the opening time. Intraday marks are naive UTC."""
    if interval != "1d":
        return (
            stamp.tz_localize(UTC) if stamp.tzinfo is None else stamp.tz_convert(UTC)
        ).to_pydatetime()
    zone, opening = (
        ("Asia/Kolkata", time(9, 15))
        if market.lower() == "india"
        else ("America/New_York", time(9, 30))
    )
    return datetime.combine(stamp.date(), opening, tzinfo=ZoneInfo(zone))


class ExecutionEvidence(_Record):
    listings: tuple[Listing, ...]
    settlements: tuple[CashSettlement, ...] = ()
    sell_locks: tuple[SellLock, ...] = ()

    @cached_property
    def by_ticker(self) -> dict[str, Listing]:
        return {row.ticker: row for row in self.listings}

    @cached_property
    def payments(self) -> dict[str, CashSettlement]:
        return {row.security_id: row for row in self.settlements}

    @cached_property
    def locks(self) -> dict[tuple[str, date], SellLock]:
        return {(row.security_id, row.session): row for row in self.sell_locks}

    @model_validator(mode="after")
    def validate_keys(self) -> ExecutionEvidence:
        ids = {row.security_id: row for row in self.listings}
        if not ids or len(ids) != len(self.listings) or len(self.by_ticker) != len(ids):
            raise ValueError(
                "execution evidence needs unique non-empty ticker and security ID mappings"
            )
        if len(self.payments) != len(self.settlements) or len(self.locks) != len(
            self.sell_locks
        ):
            raise ValueError("duplicate settlement or sell lock")
        for payment in self.settlements:
            listing = ids.get(payment.security_id)
            if listing is None or listing.delisted_on is None:
                raise ValueError("settlement requires a matching delisting")
        for lock in self.sell_locks:
            if lock.security_id not in ids:
                raise ValueError("sell lock has unknown security_id")
        return self

    def delisting_at(
        self, ticker: str, stamp: pd.Timestamp, market: str, interval: str
    ) -> Listing | None:
        listing = self.by_ticker.get(ticker)
        if (
            listing is None
            or listing.delisted_on is None
            or stamp.date() <= listing.delisted_on
            or listing.delisting_available_at is None
        ):
            return None
        now = bar_decision_time(stamp, market, interval)
        if listing.available_at > now or listing.delisting_available_at > now:
            return None
        return listing

    def entry_restriction(
        self, ticker: str, stamp: pd.Timestamp, market: str, interval: str
    ) -> str | None:
        listing = self.by_ticker.get(ticker)
        if listing is None:
            return None
        if (
            stamp.date() < listing.listed_on
            and listing.available_at <= bar_decision_time(stamp, market, interval)
        ):
            return "before first listing session"
        if self.delisting_at(ticker, stamp, market, interval) is not None:
            return "after confirmed delisting"
        return None

    def coverage_warning(self, tickers: Iterable[str]) -> str | None:
        missing = sorted(set(tickers).difference(self.by_ticker))
        if not missing:
            return None
        sample = ", ".join(missing[:5])
        return (
            f"No security ID mapping for {len(missing)} symbols ({sample}). "
            "Only price-based constraints apply to these symbols."
        )

    def observed_sell_lock(self, ticker: str, session: date) -> bool | None:
        """Use realized full-session tradability only to adjudicate sales."""
        listing = self.by_ticker.get(ticker)
        if listing is None:
            return None
        lock = self.locks.get((listing.security_id, session))
        return lock.locked if lock else None

    def valid_prices(
        self,
        panel: dict[str, pd.DataFrame],
        symbols: dict[str, str],
        warnings: list[str],
    ) -> dict[str, pd.DataFrame]:
        """Quarantine impossible prints. Announcement timing still gates settlement."""
        clean = panel.copy()
        for ticker, symbol in symbols.items():
            listing = self.by_ticker.get(ticker)
            frame = panel.get(symbol)
            if listing is None or frame is None or frame.empty:
                continue
            dates = pd.DatetimeIndex(frame.index).date
            keep = dates >= listing.listed_on
            if listing.delisted_on is not None:
                keep &= dates <= listing.delisted_on
            if not keep.all():
                warnings.append(
                    f"{ticker}: excluded {int((~keep).sum())} bars outside the listing period"
                )
                clean[symbol] = frame.loc[keep]
        return clean


def _rows(root: Path, name: str, *, optional: bool = False) -> list[dict[str, str]]:
    source = root / name
    if optional and not source.exists():
        return []
    with source.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames or []
        required = {
            "securities.csv": {
                "security_id",
                "available_at",
                "listed_on",
                "delisted_on",
            },
            "settlements.csv": set(CashSettlement.model_fields),
            "sell_locks.csv": set(SellLock.model_fields),
        }[name]
        if len(fields) != len(set(fields)) or not required.issubset(fields):
            raise ValueError(
                f"{name} requires unique columns including {', '.join(sorted(required))}"
            )
        rows = list(reader)
        if any(None in row or None in row.values() for row in rows):
            raise ValueError(f"inconsistent column count in {name}")
        return rows


def load_execution_evidence(root: Path) -> ExecutionEvidence:
    """Read the PIT security master plus optional payments and sell restrictions."""
    listings = []
    for row in _rows(root, "securities.csv"):
        listings.append(
            Listing.model_validate(
                {
                    "security_id": row.get("security_id"),
                    "ticker": row.get("ticker") or row.get("security_id"),
                    "available_at": row.get("available_at"),
                    "listed_on": row.get("listed_on"),
                    "delisted_on": row.get("delisted_on") or None,
                    "delisting_available_at": row.get("delisting_available_at") or None,
                }
            )
        )
    return ExecutionEvidence(
        listings=tuple(listings),
        settlements=tuple(
            CashSettlement.model_validate(row)
            for row in _rows(root, "settlements.csv", optional=True)
        ),
        sell_locks=tuple(
            SellLock.model_validate(row)
            for row in _rows(root, "sell_locks.csv", optional=True)
        ),
    )
