from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from typing import overload
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd


def market_timezone(market: str) -> str:
    from screener.markets import get_market

    return get_market(market).timezone


def session_dates(index: pd.DatetimeIndex, market_tz: str) -> np.ndarray:
    localized = index.tz_localize("UTC").tz_convert(market_tz)
    return np.asarray(localized.date)


def is_session_last(
    index: pd.DatetimeIndex,
    market_tz: str,
    market_index: pd.DatetimeIndex | None = None,
) -> np.ndarray:
    if len(index) == 0:
        return np.zeros(0, dtype=bool)
    labels = session_dates(index, market_tz)
    mask = np.empty(len(labels), dtype=bool)
    mask[:-1] = labels[:-1] != labels[1:]
    mask[-1] = True
    if market_index is None or len(market_index) == 0:
        return mask
    market_labels = session_dates(market_index, market_tz)
    last_stamp = pd.Series(market_index, index=market_labels).groupby(level=0).max()
    market_last = last_stamp.reindex(labels).to_numpy()
    covered = ~pd.isna(market_last)
    mask[covered] = index.to_numpy()[covered] >= market_last[covered]
    return mask


@dataclass(frozen=True)
class ExchangeSession:
    timezone: str
    close: time

    def last_complete_date(self, now: datetime | None = None) -> date:
        zone = ZoneInfo(self.timezone)
        local = now.astimezone(zone) if now is not None else datetime.now(zone)
        if local.time() >= self.close:
            return local.date()
        return local.date() - timedelta(days=1)


INDIA_SESSION = ExchangeSession(timezone="Asia/Kolkata", close=time(15, 30))
US_SESSION = ExchangeSession(timezone="America/New_York", close=time(16, 0))

_SESSION_BY_SUFFIX: dict[str, ExchangeSession] = {
    ".NS": INDIA_SESSION,
    ".BO": INDIA_SESSION,
}


_SESSION_BY_SYMBOL: dict[str, ExchangeSession] = {
    "^NSEI": INDIA_SESSION,
    "^NSEBANK": INDIA_SESSION,
    "^BSESN": INDIA_SESSION,
}

_INTRADAY_BAR_DURATION = {
    "1m": timedelta(minutes=1),
    "5m": timedelta(minutes=5),
    "15m": timedelta(minutes=15),
    "30m": timedelta(minutes=30),
    "1h": timedelta(hours=1),
}


def session_for(symbol: str) -> ExchangeSession:
    upper = symbol.upper()
    if upper in _SESSION_BY_SYMBOL:
        return _SESSION_BY_SYMBOL[upper]
    for suffix, session in _SESSION_BY_SUFFIX.items():
        if upper.endswith(suffix):
            return session
    return US_SESSION


@overload
def drop_incomplete_sessions(
    frame: pd.DataFrame,
    symbol: str,
    *,
    interval: str = ...,
    now: datetime | None = ...,
) -> pd.DataFrame: ...


@overload
def drop_incomplete_sessions(
    frame: None,
    symbol: str,
    *,
    interval: str = ...,
    now: datetime | None = ...,
) -> None: ...


def drop_incomplete_sessions(
    frame: pd.DataFrame | None,
    symbol: str,
    *,
    interval: str = "1d",
    now: datetime | None = None,
) -> pd.DataFrame | None:
    if frame is None or frame.empty:
        return frame
    index = frame.index
    if not isinstance(index, pd.DatetimeIndex):
        return frame
    if interval != "1d":
        duration = _INTRADAY_BAR_DURATION.get(interval)
        if duration is None:
            raise ValueError(f"Unknown bar completion interval: {interval!r}")
        clock = pd.Timestamp(now if now is not None else datetime.now(UTC))
        clock = (
            clock.tz_localize("UTC") if clock.tz is None else clock.tz_convert("UTC")
        )
        utc_index = (
            index.tz_localize("UTC") if index.tz is None else index.tz_convert("UTC")
        )
        return frame.loc[utc_index + duration <= clock]
    cutoff = pd.Timestamp(session_for(symbol).last_complete_date(now))
    if index.max() <= cutoff:
        return frame
    return frame.loc[index.normalize() <= cutoff]
