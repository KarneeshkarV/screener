from __future__ import annotations

from collections.abc import Iterable
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from screener.cache import CACHE_AREA_DEFAULTS
from screener.logging_config import get_logger
from screener.resilience import call_with_resilience
from screener.unusual_volume.nse_client import (
    cash_bhavcopy_cache_path,
    fo_bhavcopy_cache_path,
    is_trading_day,
    read_cash_bhavcopy_raw,
    read_fo_bhavcopy_raw,
)

log = get_logger(__name__)

CACHE_ROOT = CACHE_AREA_DEFAULTS["nse_bhavcopy"]
INDIA_OHLCV_CACHE = Path(".autoresearch/ohlcv/india")
TRADING_DAY_LOOKBACK = 7


def latest_trading_day(d: date, *, lookback: int = TRADING_DAY_LOOKBACK) -> date:
    for delta in range(lookback + 1):
        candidate = d - timedelta(days=delta)
        if not is_trading_day(candidate):
            continue
        try:
            df = _read_cash_bhavcopy_raw(candidate)
        except (OSError, RuntimeError, FileNotFoundError, pd.errors.ParserError) as exc:
            log.debug("nse.bhavcopy_fetch_failed", date=str(candidate), error=str(exc))
            continue
        if df is None or df.empty:
            continue
        actual = _parse_bhavcopy_date(df)
        if actual is None:
            continue
        if actual != d:
            log.warning(
                "nse.bhavcopy_date_drift",
                requested=str(d),
                actual=str(actual),
            )
        return actual
    raise RuntimeError(f"no NSE cash bhavcopy found within {lookback} days of {d}")


def _parse_bhavcopy_date(df: pd.DataFrame) -> date | None:
    if "DATE1" not in df.columns or df.empty:
        return None
    raw = str(df["DATE1"].iloc[0]).strip()
    try:
        return pd.to_datetime(raw, format="mixed", dayfirst=True).date()
    except (ValueError, TypeError):
        return None


def _cash_cache_path(d: date) -> Path:
    return cash_bhavcopy_cache_path(d, CACHE_ROOT)


def _read_cash_bhavcopy_raw(d: date) -> pd.DataFrame:
    return read_cash_bhavcopy_raw(
        d,
        cache_root=CACHE_ROOT,
        resilience_call=call_with_resilience,
    )


def fetch_cash_bhavcopy(d: date) -> pd.DataFrame:
    df = _read_cash_bhavcopy_raw(d)
    df = df[df["SERIES"] == "EQ"].copy()
    numeric_cols = [
        "PREV_CLOSE",
        "CLOSE_PRICE",
        "AVG_PRICE",
        "TTL_TRD_QNTY",
        "DELIV_QTY",
        "DELIV_PER",
    ]
    for c in numeric_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    keep = ["SYMBOL"] + numeric_cols
    return df[keep].reset_index(drop=True)


def _fo_cache_path(d: date) -> Path:
    return fo_bhavcopy_cache_path(d, CACHE_ROOT)


FO_ARCHIVE_URL = (
    "https://nsearchives.nseindia.com/content/fo/"
    "BhavCopy_NSE_FO_0_0_0_{yyyymmdd}_F_0000.csv.zip"
)


def fetch_fo_bhavcopy(d: date) -> pd.DataFrame:
    raw = read_fo_bhavcopy_raw(
        d,
        cache_root=CACHE_ROOT,
        archive_url_template=FO_ARCHIVE_URL,
        resilience_call=call_with_resilience,
    )
    df = raw[raw["FinInstrmTp"] == "STF"].copy()
    df["XpryDt"] = pd.to_datetime(df["XpryDt"], errors="coerce")
    df["OpnIntrst"] = pd.to_numeric(df["OpnIntrst"], errors="coerce")
    df = df.rename(
        columns={"TckrSymb": "SYMBOL", "OpnIntrst": "OI", "XpryDt": "EXPIRY"}
    )
    return df[["SYMBOL", "EXPIRY", "OI"]].reset_index(drop=True)


def near_month_oi(fo_df: pd.DataFrame) -> pd.DataFrame:
    fo_df = fo_df.sort_values(["SYMBOL", "EXPIRY"])
    rows = []
    for sym, g in fo_df.groupby("SYMBOL"):
        ois = g["OI"].tolist()[:2]
        cur = ois[0] if len(ois) >= 1 else float("nan")
        nxt = ois[1] if len(ois) >= 2 else float("nan")
        cumulative = (cur or 0.0) + (nxt if pd.notna(nxt) else 0.0)
        rows.append(
            {
                "SYMBOL": sym,
                "Current_OI": cur,
                "Next_OI": nxt,
                "Cumulative_OI": cumulative,
            }
        )
    return pd.DataFrame(rows)


def _resolve_parquet(symbol: str) -> Path | None:
    if not INDIA_OHLCV_CACHE.exists():
        return None
    matches = sorted(INDIA_OHLCV_CACHE.glob(f"{symbol}__*.parquet"))
    if not matches:
        return None
    return min(matches, key=lambda p: p.name.split("__")[1])


def fifty_two_week_hl(symbols: Iterable[str], as_of: date) -> pd.DataFrame:
    cutoff = pd.Timestamp(as_of) - pd.Timedelta(days=400)
    ts_as_of = pd.Timestamp(as_of)
    rows = []
    for sym in symbols:
        path = _resolve_parquet(sym)
        if path is None:
            rows.append(
                {"SYMBOL": sym, "_52W_High": float("nan"), "_52W_Low": float("nan")}
            )
            continue
        try:
            df = pd.read_parquet(path, columns=["date", "high", "low", "close"])
        except (OSError, pd.errors.ParserError):
            rows.append(
                {"SYMBOL": sym, "_52W_High": float("nan"), "_52W_Low": float("nan")}
            )
            continue
        df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None)
        window = df[(df["date"] >= cutoff) & (df["date"] <= ts_as_of)]
        if len(window) < 200:
            rows.append(
                {"SYMBOL": sym, "_52W_High": float("nan"), "_52W_Low": float("nan")}
            )
            continue
        rows.append(
            {
                "SYMBOL": sym,
                "_52W_High": float(window["high"].max()),
                "_52W_Low": float(window["low"].min()),
            }
        )
    return pd.DataFrame(rows)
