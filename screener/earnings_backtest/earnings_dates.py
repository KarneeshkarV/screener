from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, timedelta
from datetime import time as clock_time
from typing import TYPE_CHECKING, Any, cast

import pandas as pd

from screener import _optional
from screener.backtester.data import _configure_yfinance, call_yfinance_with_timeout
from screener.backtester.sessions import session_for
from screener.cache import cached_json_call
from screener.earnings_backtest.common import (
    EARNINGS_CACHE_DAYS,
    MAX_WORKERS,
    SENTIMENT_CACHE_DAYS,
    jsonable,
)

if TYPE_CHECKING:
    import yfinance as yf
else:
    yf = _optional.load("yfinance")

logger = logging.getLogger(__name__)

INDIA_EARNINGS_FILING_LAG_DAYS = 60


def _announcement_timestamp_iso(
    stamp: pd.Timestamp, ticker: str | None = None
) -> str | None:
    ts = pd.Timestamp(stamp)
    if ts.tzinfo is not None:
        if ticker:
            ts = ts.tz_convert(session_for(ticker).timezone).tz_localize(None)
        else:
            ts = ts.tz_localize(None)
    if ts.time() == clock_time(0):
        return None
    return ts.isoformat()


def _released_before_close(stamp: pd.Timestamp, ticker: str) -> bool | None:
    session = session_for(ticker)
    ts = pd.Timestamp(stamp)
    if ts.tzinfo is not None:
        ts = ts.tz_convert(session.timezone).tz_localize(None)
    if ts.time() == clock_time(0):
        return None
    return ts.time() < session.close


def _earnings_to_records(
    ed: pd.DataFrame, ticker: str | None = None
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for idx, row in ed.iterrows():
        stamp = pd.Timestamp(cast(Any, idx))
        ts = stamp.tz_localize(None).normalize()
        records.append(
            {
                "earnings_date": ts.date().isoformat(),
                "announcement_timestamp": _announcement_timestamp_iso(stamp, ticker),
                "released_before_close": (
                    _released_before_close(stamp, ticker) if ticker else None
                ),
                "date_source": "yfinance",
                "is_estimated": False,
                "eps_estimate": jsonable(row.get("EPS Estimate", float("nan"))),
                "reported_eps": jsonable(row.get("Reported EPS", float("nan"))),
                "surprise_pct": jsonable(row.get("Surprise(%)", float("nan"))),
            }
        )
    return records


def _release_flag(value: Any) -> bool | None:
    if value is None or value is pd.NA:
        return None
    if isinstance(value, float) and value != value:
        return None
    return bool(value)


def _first_filing_first(events: pd.DataFrame) -> pd.DataFrame:
    if "released_before_close" not in events:
        return events.sort_values("earnings_date", kind="stable")
    rank_by_flag: dict[bool | None, int] = {True: 0, False: 1, None: 2}
    rank = events["released_before_close"].map(
        lambda value: rank_by_flag[_release_flag(value)]
    )
    order = (
        events.assign(_release_rank=rank)
        .sort_values(["earnings_date", "_release_rank"], kind="stable")
        .index
    )
    return events.loc[order]


def _earnings_from_records(records: list[dict[str, Any]]) -> pd.DataFrame | None:
    if not records:
        return None
    df = pd.DataFrame(records)
    df["earnings_date"] = pd.to_datetime(df["earnings_date"])
    df = df.set_index("earnings_date")
    df = df.rename(
        columns={
            "eps_estimate": "EPS Estimate",
            "reported_eps": "Reported EPS",
            "surprise_pct": "Surprise(%)",
        }
    )
    return df


def fetch_earnings_dates_yf(
    ticker: str,
    years: int = 3,
) -> pd.DataFrame | None:

    def _fetch() -> list[dict[str, Any]]:
        _configure_yfinance()

        def _request() -> list[dict[str, Any]]:
            t = yf.Ticker(ticker)
            ed = t.earnings_dates
            if ed is None or ed.empty:
                return []
            ed = ed.copy()
            stamps = pd.to_datetime(ed.index)
            if stamps.tz is not None:
                stamps = stamps.tz_convert(session_for(ticker).timezone)
            ed.index = stamps.tz_localize(None)
            cutoff = pd.Timestamp(date.today() - timedelta(days=years * 365))
            ed = ed[ed.index.normalize() >= cutoff]
            return _earnings_to_records(ed, ticker) if not ed.empty else []

        try:
            return call_yfinance_with_timeout(_request)
        except Exception as exc:
            logger.debug(
                "earnings_dates_failed", extra={"ticker": ticker, "error": str(exc)}
            )
            return []

    records = cached_json_call(
        "earnings_yf",
        (ticker, years, "release-time"),
        ttl_seconds=EARNINGS_CACHE_DAYS * 86_400,
        refresh=False,
        fetch=_fetch,
    )
    return _earnings_from_records(records)


def fetch_earnings_dates_nse() -> pd.DataFrame | None:

    def _fetch() -> list[dict[str, Any]]:
        try:
            NSELive = _optional.load("jugaad_data.nse").NSELive

            nse = NSELive()
            announcements = nse.corporate_announcements()
            if not announcements:
                return []

            rows: list[dict[str, Any]] = []
            for ann in announcements:
                desc = str(ann.get("desc", "")).lower()
                text = str(ann.get("attchmntText", "")).lower()
                if "intimation" in desc or "board meeting to be held" in text:
                    continue
                if any(
                    kw in desc or kw in text
                    for kw in [
                        "financial result",
                        "earnings",
                        "quarterly result",
                        "audited financial",
                        "unaudited financial",
                    ]
                ):
                    symbol = ann.get("symbol", "")
                    dt_str = ann.get("sort_date", "")
                    if not symbol or not dt_str:
                        continue
                    try:
                        ann_ts = pd.Timestamp(dt_str)
                        ann_date = ann_ts.normalize()
                    except Exception:
                        continue
                    rows.append(
                        {
                            "ticker": f"{symbol}.NS",
                            "earnings_date": ann_date,
                            "announcement_timestamp": _announcement_timestamp_iso(
                                ann_ts, f"{symbol}.NS"
                            ),
                            "released_before_close": _released_before_close(
                                ann_ts, f"{symbol}.NS"
                            ),
                            "date_source": "nse",
                            "is_estimated": False,
                            "desc": ann.get("desc", ""),
                        }
                    )

            if not rows:
                return []
            df = pd.DataFrame(rows)
            df["earnings_date"] = pd.to_datetime(df["earnings_date"]).dt.strftime(
                "%Y-%m-%d"
            )
            return cast("list[dict[str, Any]]", df.to_dict("records"))
        except Exception as exc:
            logger.warning("nse_earnings_fetch_failed", extra={"error": str(exc)})
            return []

    cached = cached_json_call(
        "earnings_nse",
        ("corporate_announcements", "release-time"),
        ttl_seconds=SENTIMENT_CACHE_DAYS * 86_400,
        refresh=False,
        fetch=_fetch,
    )
    if not cached:
        return None
    df = pd.DataFrame(cached)
    df["earnings_date"] = pd.to_datetime(df["earnings_date"])
    return df


def _earnings_rows_for_ticker(ticker: str, years: int) -> list[dict[str, Any]]:
    ed = fetch_earnings_dates_yf(ticker, years=years)
    if ed is None:
        return []
    rows: list[dict[str, Any]] = []
    for idx, row in ed.iterrows():
        rows.append(
            {
                "ticker": ticker,
                "earnings_date": idx.date() if hasattr(idx, "date") else idx,
                "announcement_timestamp": row.get("announcement_timestamp"),
                "released_before_close": _release_flag(
                    row.get("released_before_close")
                ),
                "date_source": row.get("date_source") or "yfinance",
                "is_estimated": bool(row.get("is_estimated", False)),
                "eps_estimate": row.get("EPS Estimate", float("nan")),
                "reported_eps": row.get("Reported EPS", float("nan")),
                "surprise_pct": row.get("Surprise(%)", float("nan")),
            }
        )
    return rows


def _fetch_yf_earnings_rows(
    tickers: list[str], years: int, batch_size: int
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    max_workers = min(MAX_WORKERS, max(1, batch_size), max(1, len(tickers)))
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_ticker = {
            executor.submit(_earnings_rows_for_ticker, ticker, years): ticker
            for ticker in tickers
        }
        for future in as_completed(future_to_ticker):
            ticker = future_to_ticker[future]
            try:
                rows.extend(future.result())
            except Exception as exc:
                logger.debug(
                    "earnings_collect_error",
                    extra={"ticker": ticker, "error": str(exc)},
                )
    return rows


def fetch_earnings_dates_openscreener(
    ticker: str,
    years: int = 3,
    filing_lag_days: int = INDIA_EARNINGS_FILING_LAG_DAYS,
) -> pd.DataFrame | None:
    symbol = ticker.replace(".NS", "").replace(".BO", "")

    def _fetch() -> list[dict[str, Any]]:
        Stock = _optional.load("openscreener").Stock

        from screener.insiders import _HttpScraper

        payload = Stock(symbol, scraper=_HttpScraper()).fetch("quarterly_results")
        if not isinstance(payload, dict):
            return []
        quarterly = payload.get("quarterly_results")
        if not isinstance(quarterly, list) or not quarterly:
            return []

        cutoff = pd.Timestamp(date.today() - timedelta(days=years * 365))
        records: list[dict[str, Any]] = []
        for item in quarterly:
            if not isinstance(item, dict):
                continue
            label = item.get("date")
            if not label:
                continue
            try:
                period_end = pd.to_datetime(
                    str(label), format="%b %Y"
                ) + pd.offsets.MonthEnd(0)
            except Exception:
                continue
            if period_end < cutoff:
                continue
            announce_date = period_end + pd.Timedelta(days=filing_lag_days)
            records.append(
                {
                    "earnings_date": announce_date.date().isoformat(),
                    "announcement_timestamp": None,
                    "period_end": period_end.date().isoformat(),
                    "date_source": "openscreener_estimated",
                    "is_estimated": True,
                    "eps_estimate": None,
                    "reported_eps": jsonable(item.get("eps")),
                    "surprise_pct": None,
                }
            )
        return records

    try:
        records = cached_json_call(
            "earnings_openscreener",
            (symbol, years, filing_lag_days),
            ttl_seconds=EARNINGS_CACHE_DAYS * 86_400,
            refresh=False,
            fetch=_fetch,
        )
    except Exception as exc:
        logger.debug(
            "openscreener_earnings_failed",
            extra={"ticker": ticker, "error": str(exc)},
        )
        return None
    df = _earnings_from_records(records)
    if df is not None:
        if "date_source" not in df.columns:
            df["date_source"] = "openscreener_estimated"
        if "is_estimated" not in df.columns:
            df["is_estimated"] = True
        if "announcement_timestamp" not in df.columns:
            df["announcement_timestamp"] = None
    return df


def _openscreener_earnings_rows_for_ticker(
    ticker: str, years: int
) -> list[dict[str, Any]]:
    ed = fetch_earnings_dates_openscreener(ticker, years=years)
    if ed is None:
        return []
    rows: list[dict[str, Any]] = []
    for idx, row in ed.iterrows():
        rows.append(
            {
                "ticker": ticker,
                "earnings_date": idx.date() if hasattr(idx, "date") else idx,
                "announcement_timestamp": row.get("announcement_timestamp"),
                "period_end": row.get("period_end"),
                "date_source": row.get("date_source") or "openscreener_estimated",
                "is_estimated": bool(row.get("is_estimated", True)),
                "eps_estimate": row.get("EPS Estimate", float("nan")),
                "reported_eps": row.get("Reported EPS", float("nan")),
                "surprise_pct": row.get("Surprise(%)", float("nan")),
            }
        )
    return rows


def _fetch_openscreener_earnings_rows(
    tickers: list[str], years: int, batch_size: int
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    max_workers = min(2, max(1, batch_size), max(1, len(tickers)))
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_ticker = {
            executor.submit(
                _openscreener_earnings_rows_for_ticker, ticker, years
            ): ticker
            for ticker in tickers
        }
        for future in as_completed(future_to_ticker):
            ticker = future_to_ticker[future]
            try:
                rows.extend(future.result())
                time.sleep(0.1)
            except Exception as exc:
                logger.debug(
                    "openscreener_earnings_collect_error",
                    extra={"ticker": ticker, "error": str(exc)},
                )
    return rows


def fetch_earnings_dates_fmp(
    ticker: str,
    years: int = 3,
) -> pd.DataFrame | None:
    from screener import fmp

    def _fetch() -> list[dict[str, Any]]:
        api_key = fmp.resolve_api_key()
        if not api_key:
            return []
        try:
            client = fmp.FmpClient(api_key, base_url=fmp.FMP_V3_BASE_URL)
            payload = client.get(f"historical/earning_calendar/{ticker}")
        except Exception as exc:
            logger.debug(
                "fmp_earnings_failed", extra={"ticker": ticker, "error": str(exc)}
            )
            return []
        if not isinstance(payload, list) or not payload:
            return []

        cutoff = pd.Timestamp(date.today() - timedelta(days=years * 365))
        records: list[dict[str, Any]] = []
        for item in payload:
            if not isinstance(item, dict):
                continue
            raw = item.get("date")
            if not raw:
                continue
            ts = pd.to_datetime(raw, errors="coerce")
            if pd.isna(ts):
                continue
            ed = ts.normalize()
            if ed < cutoff:
                continue
            when = str(item.get("time") or "").lower()
            released_before_close = {"bmo": True, "amc": False}.get(when)
            eps = item.get("eps")
            eps_est = item.get("epsEstimated")
            surprise = None
            if eps is not None and eps_est is not None and eps_est != 0:
                surprise = (eps - eps_est) / abs(eps_est) * 100.0
            records.append(
                {
                    "earnings_date": ed.date().isoformat(),
                    "announcement_timestamp": None,
                    "released_before_close": released_before_close,
                    "date_source": "fmp",
                    "is_estimated": False,
                    "eps_estimate": jsonable(eps_est),
                    "reported_eps": jsonable(eps),
                    "surprise_pct": jsonable(surprise),
                }
            )
        return records

    try:
        records = cached_json_call(
            "earnings_fmp",
            (ticker, years, "release-time"),
            ttl_seconds=EARNINGS_CACHE_DAYS * 86_400,
            refresh=False,
            fetch=_fetch,
        )
    except Exception as exc:
        logger.debug(
            "fmp_earnings_cache_failed", extra={"ticker": ticker, "error": str(exc)}
        )
        return None
    return _earnings_from_records(records)


def _fmp_earnings_rows_for_ticker(ticker: str, years: int) -> list[dict[str, Any]]:
    ed = fetch_earnings_dates_fmp(ticker, years=years)
    if ed is None:
        return []
    rows: list[dict[str, Any]] = []
    for idx, row in ed.iterrows():
        rows.append(
            {
                "ticker": ticker,
                "earnings_date": idx.date() if hasattr(idx, "date") else idx,
                "announcement_timestamp": row.get("announcement_timestamp"),
                "released_before_close": _release_flag(
                    row.get("released_before_close")
                ),
                "date_source": row.get("date_source") or "fmp",
                "is_estimated": bool(row.get("is_estimated", False)),
                "eps_estimate": row.get("EPS Estimate", float("nan")),
                "reported_eps": row.get("Reported EPS", float("nan")),
                "surprise_pct": row.get("Surprise(%)", float("nan")),
            }
        )
    return rows


def _fetch_fmp_earnings_rows(
    tickers: list[str], years: int, batch_size: int
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    max_workers = min(MAX_WORKERS, max(1, batch_size), max(1, len(tickers)))
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_ticker = {
            executor.submit(_fmp_earnings_rows_for_ticker, ticker, years): ticker
            for ticker in tickers
        }
        for future in as_completed(future_to_ticker):
            ticker = future_to_ticker[future]
            try:
                rows.extend(future.result())
            except Exception as exc:
                logger.debug(
                    "fmp_earnings_collect_error",
                    extra={"ticker": ticker, "error": str(exc)},
                )
    return rows


def _reported_quarter(announcement: pd.Timestamp) -> pd.Period:
    return (announcement + pd.offsets.QuarterEnd(-1)).to_period("Q")


def _collect_india_fmp_events(
    tickers: list[str], years: int, batch_size: int
) -> list[dict[str, Any]]:
    cutoff = pd.Timestamp(date.today() - timedelta(days=years * 365))

    fmp_by_quarter: dict[tuple[str, pd.Period], dict[str, Any]] = {}
    for i in range(0, len(tickers), batch_size):
        batch = tickers[i : i + batch_size]
        logger.info(
            "fmp_earnings_batch",
            extra={"batch": f"{i}-{i + len(batch)}", "size": len(batch)},
        )
        for fmp_row in _fetch_fmp_earnings_rows(batch, years, batch_size):
            quarter = _reported_quarter(pd.Timestamp(fmp_row["earnings_date"]))
            fmp_by_quarter[(str(fmp_row["ticker"]), quarter)] = fmp_row

    rows: list[dict[str, Any]] = []
    matched_fmp: set[tuple[str, pd.Period]] = set()
    nse_quarters: set[tuple[str, pd.Period]] = set()

    nse_events = fetch_earnings_dates_nse()
    if nse_events is not None and not nse_events.empty:
        ticker_set = set(tickers)
        filtered = nse_events[nse_events["ticker"].isin(ticker_set)]
        filtered = filtered[filtered["earnings_date"] >= cutoff]
        for _, row in _first_filing_first(filtered).iterrows():
            ann = pd.Timestamp(row["earnings_date"])
            key = (str(row["ticker"]), _reported_quarter(ann))
            if key in nse_quarters:
                continue
            nse_quarters.add(key)
            fmp_match = fmp_by_quarter.get(key)
            if fmp_match is not None:
                matched_fmp.add(key)
            rows.append(
                {
                    "ticker": row["ticker"],
                    "earnings_date": row["earnings_date"],
                    "announcement_timestamp": row.get("announcement_timestamp"),
                    "released_before_close": _release_flag(
                        row.get("released_before_close")
                    ),
                    "date_source": row.get("date_source") or "nse",
                    "is_estimated": bool(row.get("is_estimated", False)),
                    "eps_estimate": (
                        fmp_match["eps_estimate"] if fmp_match else float("nan")
                    ),
                    "reported_eps": (
                        fmp_match["reported_eps"] if fmp_match else float("nan")
                    ),
                    "surprise_pct": (
                        fmp_match["surprise_pct"] if fmp_match else float("nan")
                    ),
                }
            )
    else:
        logger.warning("india_nse_earnings_unavailable")

    for key, fmp_row in fmp_by_quarter.items():
        if key in matched_fmp:
            continue
        rows.append(
            {
                "ticker": fmp_row["ticker"],
                "earnings_date": fmp_row["earnings_date"],
                "announcement_timestamp": fmp_row.get("announcement_timestamp"),
                "released_before_close": fmp_row.get("released_before_close"),
                "date_source": fmp_row.get("date_source") or "fmp",
                "is_estimated": bool(fmp_row.get("is_estimated", False)),
                "eps_estimate": fmp_row["eps_estimate"],
                "reported_eps": fmp_row["reported_eps"],
                "surprise_pct": fmp_row["surprise_pct"],
            }
        )
    return rows


def collect_earnings_events(
    tickers: list[str],
    years: int = 3,
    batch_size: int = 50,
    market: str = "us",
    surprise_source: str | None = None,
) -> pd.DataFrame:
    rows: list[dict] = []

    if market == "india" and surprise_source == "fmp":
        rows = _collect_india_fmp_events(tickers, years, batch_size)
    elif market == "india":
        nse_quarters: set[tuple[str, pd.Period]] = set()

        nse_events = fetch_earnings_dates_nse()
        if nse_events is not None and not nse_events.empty:
            ticker_set = set(tickers)
            filtered = nse_events[nse_events["ticker"].isin(ticker_set)]
            cutoff = pd.Timestamp(date.today() - timedelta(days=years * 365))
            filtered = filtered[filtered["earnings_date"] >= cutoff]
            for _, row in _first_filing_first(filtered).iterrows():
                ann = pd.Timestamp(row["earnings_date"])
                reported_quarter = (ann + pd.offsets.QuarterEnd(-1)).to_period("Q")
                if (str(row["ticker"]), reported_quarter) in nse_quarters:
                    continue
                nse_quarters.add((str(row["ticker"]), reported_quarter))
                rows.append(
                    {
                        "ticker": row["ticker"],
                        "earnings_date": row["earnings_date"],
                        "announcement_timestamp": row.get("announcement_timestamp"),
                        "released_before_close": _release_flag(
                            row.get("released_before_close")
                        ),
                        "date_source": row.get("date_source") or "nse",
                        "is_estimated": bool(row.get("is_estimated", False)),
                        "eps_estimate": float("nan"),
                        "reported_eps": float("nan"),
                        "surprise_pct": float("nan"),
                    }
                )
        else:
            logger.warning("india_nse_earnings_unavailable")

        for i in range(0, len(tickers), batch_size):
            batch = tickers[i : i + batch_size]
            logger.info(
                "openscreener_earnings_batch",
                extra={"batch": f"{i}-{i + len(batch)}", "size": len(batch)},
            )
            for osc_row in _fetch_openscreener_earnings_rows(batch, years, batch_size):
                pe = osc_row.get("period_end")
                if pe is not None:
                    quarter = pd.Timestamp(pe).to_period("Q")
                    if (str(osc_row["ticker"]), quarter) in nse_quarters:
                        continue
                row_out = {k: v for k, v in osc_row.items() if k != "period_end"}
                row_out.setdefault("announcement_timestamp", None)
                row_out.setdefault("date_source", "openscreener_estimated")
                row_out.setdefault("is_estimated", True)
                rows.append(row_out)
    else:
        for i in range(0, len(tickers), batch_size):
            batch = tickers[i : i + batch_size]
            logger.info(
                "earnings_batch",
                extra={"batch": f"{i}-{i + len(batch)}", "size": len(batch)},
            )
            rows.extend(_fetch_yf_earnings_rows(batch, years, batch_size))

    if not rows:
        return pd.DataFrame(
            columns=[
                "ticker",
                "earnings_date",
                "eps_estimate",
                "reported_eps",
                "surprise_pct",
            ]
        )
    return pd.DataFrame(rows)


def filter_estimated_earnings(
    events: pd.DataFrame,
    *,
    include_estimated: bool = False,
    context: str = "earnings",
) -> pd.DataFrame:
    if events is None or events.empty or include_estimated:
        return events
    is_est = pd.Series(False, index=events.index)
    if "is_estimated" in events.columns:
        is_est = is_est | events["is_estimated"].eq(True)
    if "date_source" in events.columns:
        is_est = is_est | events["date_source"].eq("openscreener_estimated")
    dropped = int(is_est.sum())
    if dropped == 0:
        return events
    logger.warning(
        "dropped_estimated_earnings_dates: excluded %d synthetic/estimated earnings "
        "row(s) in %s (pass include_estimated=True to opt in)",
        dropped,
        context,
        extra={"context": context, "dropped": dropped, "total": len(events)},
    )
    return events.loc[~is_est].copy()


def events_to_dates_map(
    events: pd.DataFrame,
    *,
    include_estimated: bool = False,
) -> dict[str, list[date]]:
    if events is None or events.empty:
        return {}
    if "ticker" not in events.columns or "earnings_date" not in events.columns:
        return {}
    filtered = filter_estimated_earnings(
        events, include_estimated=include_estimated, context="earnings_blackout"
    )
    if filtered.empty:
        return {}
    out: dict[str, list[date]] = {}
    for ticker, group in filtered.groupby("ticker", sort=False):
        dates: list[date] = []
        for raw in group["earnings_date"]:
            ts = pd.Timestamp(raw)
            if pd.isna(ts):
                continue
            dates.append(ts.normalize().date())
        if dates:
            out[str(ticker)] = sorted(set(dates))
    return out


def load_earnings_dates_map(
    tickers: list[str],
    market: str,
    *,
    years: int = 5,
    collect_fn: Any | None = None,
    include_estimated: bool = False,
) -> dict[str, list[date]]:
    if not tickers:
        return {}
    fn = collect_fn if collect_fn is not None else collect_earnings_events
    try:
        events = fn(list(tickers), years=years, market=market)
    except Exception as exc:
        logger.warning(
            "earnings_dates_map_failed",
            extra={"market": market, "n_tickers": len(tickers), "error": str(exc)},
        )
        return {}
    return events_to_dates_map(events, include_estimated=include_estimated)


def next_earnings_date(
    earnings_dates: list[date] | pd.DatetimeIndex | pd.Series | None,
    as_of: date,
) -> date | None:
    if earnings_dates is None:
        return None
    as_of_ts = pd.Timestamp(as_of).normalize()
    upcoming: list[date] = []
    for raw in earnings_dates:
        ts = pd.Timestamp(raw)
        if pd.isna(ts):
            continue
        ts = ts.normalize()
        if ts >= as_of_ts:
            upcoming.append(ts.date())
    return min(upcoming) if upcoming else None


def _next_yf_earnings_date(
    symbol: str,
    market: str,
    as_of: date,
    fetch_yf: Any,
) -> tuple[str, date | None]:
    from screener.symbols import tv_to_yf

    yf_sym = tv_to_yf(str(symbol), market)
    try:
        ed = fetch_yf(yf_sym)
    except Exception as exc:
        logger.warning(
            "yf_next_earnings_failed",
            extra={"ticker": yf_sym, "error": str(exc)},
        )
        return symbol, None
    if ed is None or (isinstance(ed, pd.DataFrame) and ed.empty):
        return symbol, None
    if isinstance(ed, pd.DataFrame):
        return symbol, next_earnings_date(list(ed.index), as_of)
    return symbol, next_earnings_date(ed, as_of)


def fetch_next_earnings_dates(
    symbols: list[str],
    market: str,
    *,
    as_of: date | None = None,
    yf_fetcher: Any | None = None,
    nse_fetcher: Any | None = None,
) -> dict[str, date | None]:
    as_of_d = as_of or date.today()
    result: dict[str, date | None] = {sym: None for sym in symbols}
    if not symbols:
        return result

    fetch_yf = yf_fetcher if yf_fetcher is not None else fetch_earnings_dates_yf
    max_workers = min(MAX_WORKERS, len(symbols))

    if market == "india":
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            for sym, earnings_date in executor.map(
                lambda sym: _next_yf_earnings_date(sym, market, as_of_d, fetch_yf),
                symbols,
            ):
                result[sym] = earnings_date

        unresolved = [sym for sym in symbols if result[sym] is None]
        if unresolved:
            fetch_nse = (
                nse_fetcher if nse_fetcher is not None else fetch_earnings_dates_nse
            )
            try:
                nse_df = fetch_nse()
            except Exception as exc:
                logger.warning("nse_next_earnings_failed", extra={"error": str(exc)})
                nse_df = None
            if nse_df is not None and not nse_df.empty:
                by_yf: dict[str, date | None] = {}
                for ticker, group in nse_df.groupby("ticker", sort=False):
                    by_yf[str(ticker)] = next_earnings_date(
                        group["earnings_date"], as_of_d
                    )
                from screener.symbols import tv_to_yf

                for sym in unresolved:
                    yf_sym = tv_to_yf(str(sym), "india")
                    next_date = by_yf.get(yf_sym)
                    if next_date is None:
                        bare = str(sym).replace(".NS", "").replace(".BO", "")
                        next_date = by_yf.get(f"{bare}.NS") or by_yf.get(bare)
                    result[sym] = next_date

        if all(value is None for value in result.values()):
            logger.warning(
                "india_upcoming_earnings_unavailable",
                extra={"n_tickers": len(symbols), "as_of": as_of_d.isoformat()},
            )
        return result

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        for sym, earnings_date in executor.map(
            lambda sym: _next_yf_earnings_date(sym, market, as_of_d, fetch_yf),
            symbols,
        ):
            result[sym] = earnings_date
    return result
