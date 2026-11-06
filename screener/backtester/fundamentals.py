from __future__ import annotations

import logging
import math
import os
import threading
from collections.abc import Callable, Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import date
from functools import lru_cache
from typing import Any, Protocol, cast

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter

from screener import _optional
from screener.backtester.data import load_env_file
from screener.factors.fundamentals import (
    EFFECTIVE_DATE_KIND_ESTIMATED_PERIOD_END_LAG,
    EFFECTIVE_DATE_KIND_FILING_TIMESTAMP,
    FUNDAMENTAL_COLUMNS,
    stamp_fundamentals,
)
from screener.financials import first_number, pct_change
from screener.provider_utils import fmp_get
from screener.providers import CachedProvider, ProviderSpec
from screener.resilience import RetryConfig, call_with_resilience

LOG = logging.getLogger(__name__)

INDIA_FUNDAMENTAL_FILING_LAG_DAYS = 60
DEFAULT_FUNDAMENTAL_FIELDS: tuple[str, ...] = FUNDAMENTAL_COLUMNS


def referenced_fundamental_fields(
    entry_expr: str | None, exit_expr: str | None
) -> set[str]:
    from screener.backtester.pine import collect_names, parse

    names: set[str] = set()
    for expr in (entry_expr, exit_expr):
        if expr:
            names |= collect_names(parse(expr))
    return names & set(DEFAULT_FUNDAMENTAL_FIELDS)


# FMP publication timestamps only. ``date`` is the fiscal period end and must
# never be promoted to a publication time. ``fillingDate`` is FMP's historical
# misspelling; ``filingDate`` is the corrected spelling some payloads use.
_FMP_FILING_PUBLICATION_KEYS: tuple[str, ...] = (
    "acceptedDate",
    "fillingDate",
    "filingDate",
)


_FMP_STATEMENT_DATED_FIELDS: tuple[str, ...] = (
    "pe_ttm",
    "pb_ttm",
    "roe_ttm",
    "debt_to_equity",
    "market_cap",
    "book_value_per_share",
)

_STATEMENT_AUX_FIELDS: tuple[str, ...] = (
    "eps_ttm",
    "net_income_ttm",
    "book_value_per_share",
    "diluted_shares",
)

_FIELD_AUX_DEPS: dict[str, tuple[str, ...]] = {
    "pe_ttm": ("eps_ttm",),
    "pb_ttm": ("book_value_per_share",),
    "market_cap": ("diluted_shares",),
    "roe_ttm": ("net_income_ttm",),
}

_YOY_MIN_DAYS = 330
_YOY_MAX_DAYS = 400
_YOY_TARGET_DAYS = 365
_TTM_SPAN_MIN_DAYS = 230
_TTM_SPAN_MAX_DAYS = 320

BALANCE_FIELDS = frozenset(
    {
        "debt_to_equity",
        "total_assets",
        "gross_profit_to_assets",
        "asset_growth",
        "accruals",
        "piotroski_fscore",
        "z_score",
        "current_ratio",
    }
)
CASHFLOW_FIELDS = frozenset(
    {"operating_cash_flow", "free_cash_flow", "fcf_yield", "piotroski_fscore"}
)
_FMP_DECIMAL_PERCENT_FIELDS = frozenset(
    {"roa_ttm", "dividend_yield_ttm", "gross_margin_ttm", "net_margin_ttm"}
)
RATIOS_FIELDS = frozenset(
    {
        "pe_ttm",
        "pb_ttm",
        "roe_ttm",
        "debt_to_equity",
        "roa_ttm",
        "asset_turnover",
        "current_ratio",
        "interest_coverage",
        "dividend_yield_ttm",
        "gross_margin_ttm",
        "net_margin_ttm",
    }
)


def _safe_div(numerator: float | None, denominator: float | None) -> float | None:
    """Return numerator/denominator, or None when either side is unusable."""
    if numerator is None or denominator is None:
        return None
    try:
        value = float(numerator) / float(denominator)
    except (TypeError, ValueError, ZeroDivisionError):
        return None
    if not np.isfinite(value):
        return None
    return value


def _clean_cashflow(value: float | None, net_income: float | None) -> float | None:
    """Return the cash-flow value, or None when it looks like missing data.

    FMP returns literal 0.0 cash-flow figures for some Indian symbols/quarters
    even when the company is solidly profitable; a zero CFO with a nonzero
    net income is treated as an unavailable figure so F-score/quality signals
    do not silently punish those names.
    """
    if value is None:
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    if numeric == 0 and net_income is not None and float(net_income) != 0:
        return None
    return numeric


_FMP_PROVIDER = CachedProvider(
    ProviderSpec(
        provider="fmp", namespace="backtester_fmp_fundamentals", ttl_seconds=86400
    )
)
_OPENSCREENER_PROVIDER = CachedProvider(
    ProviderSpec(
        provider="openscreener",
        namespace="backtester_openscreener_fundamentals",
        ttl_seconds=86400,
    )
)
_YFINANCE_FUNDAMENTALS_PROVIDER = CachedProvider(
    ProviderSpec(
        provider="yfinance",
        namespace="backtester_yfinance_fundamentals",
        ttl_seconds=86400,
    )
)


class FundamentalFetcher(Protocol):
    markets: frozenset[str]
    #: Calendar days added to each filing date before a value is considered
    #: knowable. Declared on the protocol because the merge records it as the
    #: provenance of every column it writes.
    lag_days: int
    #: How effective dates were obtained. See
    #: :data:`~screener.factors.fundamentals.EFFECTIVE_DATE_KIND_FILING_TIMESTAMP`
    #: and
    #: :data:`~screener.factors.fundamentals.EFFECTIVE_DATE_KIND_ESTIMATED_PERIOD_END_LAG`.
    effective_date_kind: str

    def fetch(
        self,
        tickers: Iterable[str],
        start: date,
        end: date,
    ) -> dict[str, pd.DataFrame]:
        """Return yf-style ticker -> dated fundamental frame indexed by date."""


def _increased_last_n_quarters(
    rows: list[dict[str, Any]], current_pos: int, field: str, quarters: int
) -> float | None:
    end = current_pos + quarters
    if end > len(rows):
        return None
    values = [first_number(row, field) for row in rows[current_pos:end]]
    if any(value is None for value in values):
        return None
    numeric = cast(list[float], values)
    return 1.0 if all(a > b for a, b in zip(numeric, numeric[1:])) else 0.0


def _first_revenue(row: Mapping[str, Any]) -> float | None:
    return first_number(
        row,
        "revenue",
        "sales",
        "net_sales",
        "net sales",
        "sales_ttm",
        "income",
    )


def _increased_last_n_revenues(
    rows: list[dict[str, Any]], current_pos: int, quarters: int
) -> float | None:
    end = current_pos + quarters
    if end > len(rows):
        return None
    values = [_first_revenue(row) for row in rows[current_pos:end]]
    if any(value is None for value in values):
        return None
    numeric = cast(list[float], values)
    return 1.0 if all(a > b for a, b in zip(numeric, numeric[1:])) else 0.0


def _rows(payload: Mapping[str, Any], key: str) -> list[dict[str, Any]]:
    value = payload.get(key)
    if not isinstance(value, list):
        return []
    return [row for row in value if isinstance(row, dict)]


def _row_by_date(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for row in rows:
        row_date = row.get("date")
        if isinstance(row_date, str) and row_date:
            out.setdefault(row_date, row)
    return out


def _filing_timestamp(raw: Any) -> pd.Timestamp | None:
    try:
        ts = pd.Timestamp(raw)
    except (ValueError, TypeError, OverflowError):
        return None
    if pd.isna(ts):
        return None
    return ts.tz_localize(None).normalize()


def _find_prior_year_row(
    rows: list[dict[str, Any]],
    period_dates: list[pd.Timestamp | None],
    current_pos: int,
) -> dict[str, Any]:
    current_ts = period_dates[current_pos]
    if current_ts is None:
        return {}
    best_row: dict[str, Any] = {}
    best_key: tuple[int, int] | None = None
    for idx in range(current_pos + 1, len(rows)):
        cand_ts = period_dates[idx]
        if cand_ts is None:
            continue
        delta = (current_ts - cand_ts).days
        if delta < _YOY_MIN_DAYS or delta > _YOY_MAX_DAYS:
            continue
        key = (abs(delta - _YOY_TARGET_DAYS), abs((idx - current_pos) - 4))
        if best_key is None or key < best_key:
            best_key = key
            best_row = rows[idx]
    return best_row


def _valid_ttm_window(
    period_dates: list[pd.Timestamp | None], current_pos: int
) -> bool:
    if current_pos + 4 > len(period_dates):
        return False
    window = period_dates[current_pos : current_pos + 4]
    if any(stamp is None for stamp in window):
        return False
    stamps = cast(list[pd.Timestamp], window)
    if not all(a > b for a, b in zip(stamps, stamps[1:])):
        return False
    span = (stamps[0] - stamps[-1]).days
    return _TTM_SPAN_MIN_DAYS <= span <= _TTM_SPAN_MAX_DAYS


def _filing_publication_raw(row: Mapping[str, Any]) -> Any:
    for key in _FMP_FILING_PUBLICATION_KEYS:
        raw = row.get(key)
        if raw is None:
            continue
        if isinstance(raw, str) and not raw.strip():
            continue
        if _filing_timestamp(raw) is not None:
            return raw
    return None


def _effective_date(row: Mapping[str, Any], lag_days: int) -> pd.Timestamp | None:
    raw = _filing_publication_raw(row)
    if raw is None:
        return None
    ts = _filing_timestamp(raw)
    if ts is None:
        return None
    if lag_days > 0:
        ts += pd.Timedelta(days=lag_days)
    elif pd.Timestamp(raw).tz_localize(None) != ts:
        ts += pd.Timedelta(days=1)
    return ts


_FMP_UNDATED_SECTIONS = frozenset({"ratios", "key_metrics", "enterprise_values"})


def _fmp_row_effective_date(
    row: Mapping[str, Any], lag_days: int
) -> pd.Timestamp | None:
    effective = _effective_date(row, lag_days)
    if effective is None:
        return None
    period_end = _filing_timestamp(row.get("date"))
    raw = _filing_publication_raw(row)
    filed = _filing_timestamp(raw) if raw is not None else None
    if period_end is None or filed is None or filed > period_end:
        return effective
    return period_end + pd.Timedelta(
        days=max(lag_days, INDIA_FUNDAMENTAL_FILING_LAG_DAYS)
    )


_FMP_TIMEOUT = 30.0

_FMP_SECTION_FAILED = object()

_FMP_PAYLOAD_RETRY = RetryConfig(attempts=1)


def _fmp_get(
    session: requests.Session,
    path: str,
    params: Mapping[str, Any],
    api_key: str,
) -> object:
    return fmp_get(
        path, params, api_key, session=session, headers={}, timeout=_FMP_TIMEOUT
    )


def _fmp_section(
    session: requests.Session,
    symbol: str,
    section: str,
    params: Mapping[str, Any],
    api_key: str,
) -> Any:
    return call_with_resilience(
        "fmp",
        f"backtest fundamentals {symbol} {section}",
        lambda: _fmp_get(session, f"{section}/{symbol}", params, api_key),
        fallback=_FMP_SECTION_FAILED,
    )


def _fetch_fmp_sections(
    symbol: str,
    *,
    api_key: str,
    session: requests.Session,
    limit: int,
    fields: tuple[str, ...] = DEFAULT_FUNDAMENTAL_FIELDS,
) -> dict[str, Any]:
    params = {"period": "quarter", "limit": limit}
    payload: dict[str, Any] = {}

    def load(key: str, section: str) -> None:
        value = _fmp_section(session, symbol, section, params, api_key)
        if value is _FMP_SECTION_FAILED:
            raise RuntimeError(f"FMP {section} request failed for {symbol}")
        payload[key] = value

    load("income", "income-statement")
    if any(
        field in fields
        for field in (*BALANCE_FIELDS, *RATIOS_FIELDS, *_FMP_STATEMENT_DATED_FIELDS)
    ):
        load("balance", "balance-sheet-statement")
    if any(field in fields for field in CASHFLOW_FIELDS):
        load("cashflow", "cash-flow-statement")
    if any(field in fields for field in RATIOS_FIELDS):
        load("ratios", "ratios")
    if any(field in fields for field in ("pe_ttm", "pb_ttm")):
        load("key_metrics", "key-metrics")
    if "market_cap" in fields or "fcf_yield" in fields:
        load("enterprise_values", "enterprise-values")
    return payload


def _piotroski_fscore(
    row: Mapping[str, Any],
    prior_income: Mapping[str, Any],
    balance: Mapping[str, Any],
    prior_balance: Mapping[str, Any],
    cashflow: Mapping[str, Any],
) -> float | None:
    """Piotroski (2000) 9-point F-Score, computed from one quarter of data.

    Signals (each 1/0): positive ROA; positive operating cash flow; ROA
    improving yoy; CFO > net income (low accruals); leverage (debt/assets)
    falling; current ratio rising; no share issuance; gross margin rising;
    asset turnover rising. Returns None when the core legs are missing.
    """
    total_assets = first_number(balance, "totalAssets")
    prior_assets = first_number(prior_balance, "totalAssets")
    net_income = first_number(row, "netIncome")
    roa = _safe_div(net_income, total_assets)
    prior_roa = _safe_div(first_number(prior_income, "netIncome"), prior_assets)
    cfo = _clean_cashflow(
        first_number(
            cashflow, "operatingCashFlow", "netCashProvidedByOperatingActivities"
        ),
        net_income,
    )
    if roa is None or cfo is None or total_assets is None:
        return None

    score = 0
    score += 1 if roa > 0 else 0
    score += 1 if cfo > 0 else 0
    if prior_roa is not None:
        score += 1 if roa - prior_roa > 0 else 0
    if net_income is not None:
        score += 1 if cfo > net_income else 0

    debt = first_number(balance, "totalDebt")
    prior_debt = first_number(prior_balance, "totalDebt")
    if debt is not None and prior_debt is not None and prior_assets:
        lev = _safe_div(debt, total_assets)
        prior_lev = _safe_div(prior_debt, prior_assets)
        if lev is not None and prior_lev is not None:
            score += 1 if lev < prior_lev else 0

    ca = first_number(balance, "totalCurrentAssets")
    cl = first_number(balance, "totalCurrentLiabilities")
    prior_ca = first_number(prior_balance, "totalCurrentAssets")
    prior_cl = first_number(prior_balance, "totalCurrentLiabilities")
    cr = _safe_div(ca, cl)
    prior_cr = _safe_div(prior_ca, prior_cl)
    if cr is not None and prior_cr is not None:
        score += 1 if cr > prior_cr else 0

    shares = first_number(row, "weightedAverageShsOut")
    prior_shares = first_number(prior_income, "weightedAverageShsOut")
    if shares is not None and prior_shares is not None:
        score += 1 if shares <= prior_shares else 0

    gm = first_number(row, "grossProfitRatio")
    prior_gm = first_number(prior_income, "grossProfitRatio")
    if gm is not None and prior_gm is not None:
        score += 1 if gm > prior_gm else 0

    turnover = _safe_div(first_number(row, "revenue"), total_assets)
    prior_turnover = _safe_div(first_number(prior_income, "revenue"), prior_assets)
    if turnover is not None and prior_turnover is not None:
        score += 1 if turnover > prior_turnover else 0

    return float(score)


def _publish_accounting_fields(
    publish: Callable[[str, float | None, list[dict[str, Any]]], None],
    *,
    row: dict[str, Any],
    prior_income: dict[str, Any],
    balance: dict[str, Any],
    prior_balance: dict[str, Any],
    cashflow: dict[str, Any],
    enterprise: dict[str, Any],
) -> None:
    """Publish the opt-in accounting/quality fields for one income quarter.

    Each field is published on the latest filing date of the sections it
    reads, so a ratio of a balance-sheet item never appears before that
    balance sheet was filed. An absent section (an empty dict) is left out
    of the date set: the value already ignores it, and an undated section
    that is present still blocks publication.
    """

    def emit(field: str, value: float | None, *sources: dict[str, Any]) -> None:
        publish(field, value, [source for source in sources if source])

    revenue = first_number(row, "revenue")
    net_income = first_number(row, "netIncome")
    total_assets = first_number(balance, "totalAssets")
    prior_assets = first_number(prior_balance, "totalAssets")
    market_cap = first_number(enterprise, "marketCapitalization", "marketCap")

    # Novy-Marx (2013) gross profitability: gross profit / total assets.
    emit(
        "gross_profit_to_assets",
        _safe_div(first_number(row, "grossProfit"), total_assets),
        row,
        balance,
    )
    # Fama-French (2015) investment factor: yoy total-asset growth.
    emit("asset_growth", pct_change(total_assets, prior_assets), balance, prior_balance)
    # Sloan (1996) accruals: ((dCA - dCash) - (dCL - dSTD) - Dep) / avg assets.
    accruals = _safe_div(
        (
            (first_number(balance, "totalCurrentAssets") or 0)
            - (first_number(prior_balance, "totalCurrentAssets") or 0)
            - (first_number(balance, "cashAndCashEquivalents") or 0)
            + (first_number(prior_balance, "cashAndCashEquivalents") or 0)
        )
        - (
            (first_number(balance, "totalCurrentLiabilities") or 0)
            - (first_number(prior_balance, "totalCurrentLiabilities") or 0)
            - (first_number(balance, "shortTermDebt") or 0)
            + (first_number(prior_balance, "shortTermDebt") or 0)
        )
        - (first_number(row, "depreciationAndAmortization") or 0),
        (total_assets + prior_assets) / 2 if total_assets and prior_assets else None,
    )
    emit("accruals", accruals, row, balance, prior_balance)

    operating_cash_flow = _clean_cashflow(
        first_number(
            cashflow, "operatingCashFlow", "netCashProvidedByOperatingActivities"
        ),
        net_income,
    )
    free_cash_flow = _clean_cashflow(first_number(cashflow, "freeCashFlow"), net_income)
    emit("operating_cash_flow", operating_cash_flow, cashflow, row)
    emit("free_cash_flow", free_cash_flow, cashflow, row)
    emit("fcf_yield", _safe_div(free_cash_flow, market_cap), cashflow, row, enterprise)

    # Altman (1968) Z-score: 1.2*WC/TA + 1.4*RE/TA + 3.3*EBIT/TA +
    # 0.6*MVE/TL + 1.0*Sales/TA.
    if total_assets:
        working_capital = (first_number(balance, "totalCurrentAssets") or 0) - (
            first_number(balance, "totalCurrentLiabilities") or 0
        )
        ebit = first_number(row, "operatingIncome") or (
            (first_number(row, "incomeBeforeTax") or 0)
            + (first_number(row, "interestExpense") or 0)
        )

        def z_term(term: float | None) -> float:
            return 0.0 if term is None or not np.isfinite(term) else float(term)

        z_score = (
            1.2 * z_term(_safe_div(working_capital, total_assets))
            + 1.4
            * z_term(_safe_div(first_number(balance, "retainedEarnings"), total_assets))
            + 3.3 * z_term(_safe_div(ebit, total_assets))
            + 0.6
            * z_term(_safe_div(market_cap, first_number(balance, "totalLiabilities")))
            + 1.0 * z_term(_safe_div(revenue, total_assets))
        )
        emit("z_score", z_score, row, balance, enterprise)

    emit(
        "piotroski_fscore",
        _piotroski_fscore(row, prior_income, balance, prior_balance, cashflow),
        row,
        prior_income,
        balance,
        prior_balance,
        cashflow,
    )


def _publish_ttm_margins(
    publish: Callable[..., None],
    q4: list[dict[str, Any]],
    balance_row: dict[str, Any],
) -> None:
    def ttm_sum(key: str) -> float | None:
        values = [first_number(quarter, key) for quarter in q4]
        if any(value is None for value in values):
            return None
        return float(sum(cast(list[float], values)))

    revenue_ttm = ttm_sum("revenue")
    net_income_ttm = ttm_sum("netIncome")
    if revenue_ttm is not None and revenue_ttm > 0.0:
        gross_profit_ttm = ttm_sum("grossProfit")
        if gross_profit_ttm is not None:
            publish(
                "gross_margin_ttm",
                gross_profit_ttm / revenue_ttm * 100.0,
                q4,
                priority=2,
            )
        if net_income_ttm is not None:
            publish(
                "net_margin_ttm",
                net_income_ttm / revenue_ttm * 100.0,
                q4,
                priority=2,
            )
    total_assets = first_number(balance_row, "totalAssets")
    if net_income_ttm is not None and total_assets is not None and total_assets > 0.0:
        publish(
            "roa_ttm",
            net_income_ttm / total_assets * 100.0,
            [*q4, balance_row],
            priority=2,
        )


def _normalize_fmp_payload(
    payload: Mapping[str, Any],
    *,
    fields: tuple[str, ...],
    lag_days: int,
) -> pd.DataFrame:
    income_rows = sorted(
        _rows(payload, "income"), key=lambda row: str(row.get("date", "")), reverse=True
    )
    income_period_dates = [_filing_timestamp(row.get("date")) for row in income_rows]
    income_by_date = _row_by_date(income_rows)
    allowed_fields = set(fields)
    for field in fields:
        allowed_fields.update(_FIELD_AUX_DEPS.get(field, ()))
    balance_by_date = _row_by_date(_rows(payload, "balance"))
    cashflow_by_date = _row_by_date(_rows(payload, "cashflow"))
    ev_by_date = _row_by_date(_rows(payload, "enterprise_values"))
    records: list[dict[str, Any]] = []
    excluded_no_filing = 0
    effective_by_row: dict[int, pd.Timestamp | None] = {}

    def effective_date(row: Mapping[str, Any]) -> pd.Timestamp | None:
        if not row:
            return None
        key = id(row)
        if key not in effective_by_row:
            effective_by_row[key] = _fmp_row_effective_date(row, lag_days)
        return effective_by_row[key]

    def statement_effective_date(row: Mapping[str, Any]) -> pd.Timestamp | None:
        row_date = row.get("date")
        if not isinstance(row_date, str) or not row_date:
            return None
        income_date = effective_date(income_by_date.get(row_date, {}))
        balance_date = effective_date(balance_by_date.get(row_date, {}))
        if income_date is None or balance_date is None:
            return None
        return max(income_date, balance_date)

    undated_rows = {
        id(row) for section in _FMP_UNDATED_SECTIONS for row in _rows(payload, section)
    }

    def publish(
        field: str,
        value: float | None,
        sources: list[dict[str, Any]],
        *,
        effective: pd.Timestamp | None = None,
        priority: int = 0,
    ) -> None:
        if field not in allowed_fields or value is None or not math.isfinite(value):
            return
        if effective is None:
            dates = [
                effective_date(source)
                if id(source) not in undated_rows
                else statement_effective_date(source)
                for source in sources
            ]
            if not dates or any(stamp is None for stamp in dates):
                return
            effective = max(cast(list[pd.Timestamp], dates))
        records.append(
            {
                "effective_date": effective,
                "fiscal_period": str(sources[0].get("date", "")),
                "_priority": priority,
                field: value,
            }
        )

    def positive_number(row: Mapping[str, Any], *keys: str) -> float | None:
        val = first_number(row, *keys)
        if val is None or not math.isfinite(val) or val <= 0.0:
            return None
        return val

    # A quarterly earnings or ROE ratio is not trailing twelve months.
    # P/B uses a balance-sheet snapshot and needs no four-quarter sum.
    section_fields: dict[str, dict[str, tuple[tuple[str, ...], tuple[str, ...]]]] = {
        "balance": {"debt_to_equity": ((), ("totalDebtToEquity",))},
        "ratios": {
            "pe_ttm": (
                ("priceEarningsRatioTTM", "peRatioTTM"),
                (),
            ),
            "pb_ttm": (
                ("priceToBookRatioTTM", "pbRatioTTM", "priceBookValueRatioTTM"),
                ("priceToBookRatio", "priceBookValueRatio", "pbRatio"),
            ),
            "roe_ttm": (
                ("returnOnEquityTTM", "roeTTM"),
                (),
            ),
            "debt_to_equity": (
                (),
                ("debtEquityRatio", "debtToEquity", "debtToEquityRatio"),
            ),
        },
        "key_metrics": {
            "pe_ttm": (
                ("peRatioTTM", "priceEarningsRatioTTM"),
                (),
            ),
            "pb_ttm": (
                ("pbRatioTTM", "priceToBookRatioTTM"),
                ("pbRatio", "priceToBookRatio"),
            ),
            "roe_ttm": (
                ("returnOnEquityTTM", "roeTTM"),
                (),
            ),
        },
        "enterprise_values": {
            "market_cap": ((), ("marketCapitalization", "marketCap"))
        },
    }
    section_fields["ratios"].update(
        {
            "roa_ttm": (("returnOnAssetsTTM",), ()),
            "asset_turnover": ((), ("assetTurnover",)),
            "current_ratio": ((), ("currentRatio",)),
            "interest_coverage": ((), ("interestCoverage",)),
            "dividend_yield_ttm": (("dividendYieldTTM",), ()),
            "gross_margin_ttm": (("grossProfitMarginTTM",), ()),
            "net_margin_ttm": (("netProfitMarginTTM",), ()),
        }
    )
    section_fields["balance"]["total_assets"] = ((), ("totalAssets",))
    for section, field_keys in section_fields.items():
        for row in _rows(payload, section):
            row_effective = effective_date(row)
            if row_effective is None and section in _FMP_UNDATED_SECTIONS:
                row_effective = statement_effective_date(row)
            if row_effective is None:
                excluded_no_filing += 1
                continue
            for field, (ttm_keys, fallback_keys) in field_keys.items():
                value = first_number(row, *ttm_keys) if ttm_keys else None
                priority = 1
                if value is None and fallback_keys:
                    value = first_number(row, *fallback_keys)
                    priority = 0
                if field == "roe_ttm" and value is not None:
                    value = value * 100.0
                elif field in _FMP_DECIMAL_PERCENT_FIELDS and value is not None:
                    value = value * 100.0
                publish(field, value, [row], effective=row_effective, priority=priority)

    for balance_row in balance_by_date.values():
        bal_effective = effective_date(balance_row)
        if bal_effective is None:
            continue
        bal_shares = positive_number(balance_row, "commonStockSharesOutstanding")
        if bal_shares is None:
            continue
        publish(
            "diluted_shares",
            bal_shares,
            [balance_row],
            effective=bal_effective,
            priority=3,
        )
        bal_equity = first_number(balance_row, "totalStockholdersEquity", "totalEquity")
        if bal_equity is not None:
            publish(
                "book_value_per_share",
                bal_equity / bal_shares,
                [balance_row],
                effective=bal_effective,
                priority=3,
            )

    for current_pos, row in enumerate(income_rows):
        row_date = row.get("date")
        if not isinstance(row_date, str) or not row_date:
            continue
        effective = effective_date(row)
        if effective is None:
            excluded_no_filing += 1
            continue
        records.append(
            {"effective_date": effective, "fiscal_period": row_date, "_priority": 0}
        )

        prior_income = _find_prior_year_row(
            income_rows, income_period_dates, current_pos
        )
        revenue_growth = pct_change(
            first_number(row, "revenue"),
            first_number(prior_income, "revenue"),
        )
        eps_growth = pct_change(
            first_number(row, "epsdiluted", "epsDiluted", "eps"),
            first_number(prior_income, "epsdiluted", "epsDiluted", "eps"),
        )

        publish("revenue_growth_yoy", revenue_growth, [row, prior_income])
        publish("eps_growth_yoy", eps_growth, [row, prior_income])
        publish(
            "revenue_up_3q",
            _increased_last_n_quarters(income_rows, current_pos, "revenue", 3),
            income_rows[current_pos : current_pos + 3],
        )
        _publish_accounting_fields(
            publish,
            row=row,
            prior_income=prior_income,
            balance=balance_by_date.get(row_date, {}),
            prior_balance=balance_by_date.get(str(prior_income.get("date", "")), {}),
            cashflow=cashflow_by_date.get(row_date, {}),
            enterprise=ev_by_date.get(row_date, {}),
        )

        balance_row = balance_by_date.get(row_date, {})
        bal_effective = effective_date(balance_row) if balance_row else None
        bal_shares = (
            positive_number(balance_row, "commonStockSharesOutstanding")
            if bal_effective is not None
            else None
        )
        inc_shares = positive_number(
            row, "weightedAverageShsOutDil", "weightedAverageShsOut"
        )
        if inc_shares is not None and (
            bal_shares is None or bal_effective is None or bal_effective > effective
        ):
            publish(
                "diluted_shares",
                inc_shares,
                [row],
                effective=effective,
                priority=2,
            )

        equity = (
            first_number(balance_row, "totalStockholdersEquity", "totalEquity")
            if bal_effective is not None
            else None
        )
        if (
            bal_shares is None
            and bal_effective is not None
            and equity is not None
            and inc_shares is not None
        ):
            publish(
                "book_value_per_share",
                equity / inc_shares,
                [row, balance_row],
                priority=2,
            )

        if _valid_ttm_window(income_period_dates, current_pos):
            q4 = income_rows[current_pos : current_pos + 4]
            q4_eps = [
                first_number(quarter, "epsdiluted", "epsDiluted", "eps")
                for quarter in q4
            ]
            if all(val is not None for val in q4_eps):
                publish(
                    "eps_ttm",
                    float(sum(cast(list[float], q4_eps))),
                    q4,
                    priority=2,
                )
            q4_net_income = [first_number(quarter, "netIncome") for quarter in q4]
            if all(val is not None for val in q4_net_income):
                net_income_ttm = float(sum(cast(list[float], q4_net_income)))
                publish("net_income_ttm", net_income_ttm, q4, priority=2)
                if balance_row and equity is not None and equity > 0.0:
                    publish(
                        "roe_ttm",
                        (net_income_ttm / equity) * 100.0,
                        [*q4, balance_row],
                        priority=2,
                    )
            _publish_ttm_margins(
                publish,
                q4,
                balance_row if bal_effective is not None else {},
            )

    if excluded_no_filing:
        LOG.warning(
            "Excluded %s FMP fundamental row(s) without a valid acceptedDate/"
            "fillingDate/filingDate publication timestamp or dated statements "
            "for the same period; period-end date alone is not treated as "
            "publication time",
            excluded_no_filing,
        )

    if not records:
        return pd.DataFrame(columns=list(fields), index=pd.DatetimeIndex([]))

    frame = pd.DataFrame(records).sort_values(
        ["fiscal_period", "_priority"], kind="stable"
    )
    frame = frame.drop(columns=["fiscal_period", "_priority"])
    frame.index = pd.to_datetime(frame.pop("effective_date"), errors="coerce")
    frame = frame[frame.index.notna()]
    frame.index = cast(pd.DatetimeIndex, frame.index).tz_localize(None).normalize()
    output_columns = list(fields)
    for aux in _STATEMENT_AUX_FIELDS:
        if aux in frame.columns and aux not in output_columns:
            frame[aux] = pd.to_numeric(frame[aux], errors="coerce")
            if frame[aux].notna().any():
                output_columns.append(aux)
    for col in fields:
        if col in frame.columns:
            frame[col] = pd.to_numeric(frame[col], errors="coerce")
    frame = frame.groupby(level=0, sort=True).last()
    return frame.reindex(columns=output_columns)


def _fundamental_window_with_prior(
    frame: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp
) -> pd.DataFrame:
    if frame.empty:
        return frame
    frame = frame.loc[frame.index <= end].sort_index()
    prior = frame.loc[frame.index < start]
    prior_dates = {
        values.last_valid_index() for _, values in prior.items() if values.notna().any()
    }
    return frame.loc[(frame.index >= start) | frame.index.isin(prior_dates)]


def _empty_frame(fields: tuple[str, ...]) -> pd.DataFrame:
    return pd.DataFrame(columns=list(fields), index=pd.DatetimeIndex([]))


def _fan_out(
    ticker_list: list[str],
    fetch_one: Callable[[str], tuple[str, pd.DataFrame]],
    *,
    fields: tuple[str, ...],
    max_workers: int,
) -> dict[str, pd.DataFrame]:
    out: dict[str, pd.DataFrame] = {}
    if not ticker_list:
        return out

    if len(ticker_list) <= 1 or max_workers == 1:
        for ticker in ticker_list:
            key, frame = fetch_one(ticker)
            out[key] = frame
        return out

    with ThreadPoolExecutor(max_workers=min(max_workers, len(ticker_list))) as pool:
        future_to_ticker = {
            pool.submit(fetch_one, ticker): ticker for ticker in ticker_list
        }
        for future in as_completed(future_to_ticker):
            ticker = future_to_ticker[future]
            try:
                key, frame = future.result()
            except Exception:
                LOG.warning("fundamentals unavailable for %s", ticker, exc_info=True)
                out[ticker] = _empty_frame(fields)
            else:
                out[key] = frame
    return out


class _ThreadSessionPool:
    def __init__(self) -> None:
        self._local = threading.local()
        self._sessions: list[requests.Session] = []
        self._lock = threading.Lock()

    def get(self) -> requests.Session:
        session = cast("requests.Session | None", getattr(self._local, "session", None))
        if session is None:
            session = requests.Session()
            with self._lock:
                self._sessions.append(session)
            self._local.session = session
        return session

    def close(self) -> None:
        for session in self._sessions:
            session.close()


class FMPFundamentalFetcher:
    markets = frozenset({"us", "india"})
    effective_date_kind = EFFECTIVE_DATE_KIND_FILING_TIMESTAMP

    def __init__(
        self,
        *,
        api_key: str | None = None,
        market: str = "us",
        fields: Iterable[str] | None = None,
        lag_days: int = 1,
        refresh: bool = False,
        cache_ttl: float | None = 86400,
        session: requests.Session | None = None,
        limit: int = 120,
        max_workers: int = 8,
    ) -> None:
        load_env_file()
        self.api_key = api_key or os.environ.get("FMP_API_KEY")
        if market not in self.markets:
            raise ValueError(
                "FMP fundamentals currently support only the US and India markets"
            )
        self.market = market
        if market == "india":
            self.effective_date_kind = EFFECTIVE_DATE_KIND_ESTIMATED_PERIOD_END_LAG
        if not self.api_key:
            raise ValueError("FMP_API_KEY is required to use FMP fundamentals")
        self.fields = tuple(dict.fromkeys(fields or DEFAULT_FUNDAMENTAL_FIELDS))
        self.lag_days = max(int(lag_days), 0)
        self.refresh = bool(refresh)
        self.cache_ttl = cache_ttl
        self.limit = max(int(limit), 1)
        self.max_workers = max(int(max_workers), 1)
        self._session: requests.Session | None = None
        self._session_injected = session is not None
        if session is not None:
            self._session = session
            self._size_session_pool()

    @property
    def session(self) -> requests.Session:
        if self._session is None:
            self._session = requests.Session()
            self._size_session_pool()
        return self._session

    @session.setter
    def session(self, session: requests.Session) -> None:
        self._session = session
        self._session_injected = True
        self._size_session_pool()

    def _size_session_pool(self) -> None:
        session = self._session
        if session is None or not hasattr(session, "mount"):
            return
        adapter = HTTPAdapter(
            pool_connections=self.max_workers, pool_maxsize=self.max_workers
        )
        session.mount("http://", adapter)
        session.mount("https://", adapter)

    def fetch(
        self,
        tickers: Iterable[str],
        start: date,
        end: date,
    ) -> dict[str, pd.DataFrame]:
        start_ts = pd.Timestamp(start).normalize()
        end_ts = pd.Timestamp(end).normalize()
        ticker_list = [t for t in dict.fromkeys(tickers) if t]

        shared = self.session if self._session_injected else None
        pool = _ThreadSessionPool()

        def worker_session() -> requests.Session:
            return shared if shared is not None else pool.get()

        def fetch_one(ticker: str) -> tuple[str, pd.DataFrame]:
            symbol = (
                ticker.split(".", 1)[0].upper()
                if self.market == "us"
                else ticker.upper()
            )

            def fetch_payload(symbol: str = symbol) -> dict[str, Any]:
                return _fetch_fmp_sections(
                    symbol,
                    api_key=cast(str, self.api_key),
                    session=worker_session(),
                    limit=self.limit,
                    fields=self.fields,
                )

            fallback: dict[str, Any] = {}
            payload: dict[str, Any] = _FMP_PROVIDER.fetch(
                (self.market, symbol, self.limit, self.fields),
                fetch_payload,
                refresh=self.refresh,
                fallback=fallback,
                ttl_seconds=self.cache_ttl,
                operation=f"backtest fundamentals {symbol}",
                retry=_FMP_PAYLOAD_RETRY,
            )
            frame = _normalize_fmp_payload(
                payload,
                fields=self.fields,
                lag_days=self.lag_days,
            )
            frame = _fundamental_window_with_prior(frame, start_ts, end_ts)
            drop_aux = [
                col
                for col in _STATEMENT_AUX_FIELDS
                if col in frame.columns
                and col not in self.fields
                and not frame[col].notna().any()
            ]
            if drop_aux:
                frame = frame.drop(columns=drop_aux)
            return ticker, frame

        try:
            return _fan_out(
                ticker_list,
                fetch_one,
                fields=self.fields,
                max_workers=self.max_workers,
            )
        finally:
            pool.close()


@lru_cache(maxsize=1024)
def _parse_india_period_end(label: str | None) -> pd.Timestamp | None:
    if not label:
        return None
    for fmt in ("%b %Y", "%B %Y"):
        try:
            return pd.to_datetime(label, format=fmt) + pd.offsets.MonthEnd(0)
        except (TypeError, ValueError):
            continue
    ts = pd.to_datetime(label, errors="coerce")
    if pd.isna(ts):
        return None
    return ts.tz_localize(None).normalize() + pd.offsets.MonthEnd(0)


def _fetch_openscreener_quarterly(symbol: str) -> dict[str, Any]:
    Stock = _optional.load("openscreener").Stock

    from screener.insiders import _HttpScraper

    payload = Stock(symbol, scraper=_HttpScraper()).fetch("quarterly_results")
    return payload if isinstance(payload, dict) else {}


def _fetch_yfinance_quarterly_revenue(
    ticker: str,
) -> dict[str, Any]:
    yf = _optional.load("yfinance")

    stock = yf.Ticker(ticker)
    statement = stock.quarterly_financials
    if statement is None or statement.empty:
        statement = stock.quarterly_income_stmt
    if statement is None or statement.empty:
        return {}
    revenue = pd.Series(dtype=float)
    for row_name in ("Total Revenue", "Operating Revenue"):
        if row_name in statement.index:
            revenue = pd.to_numeric(statement.loc[row_name], errors="coerce").dropna()
            break
    if revenue.empty:
        return {}

    records: list[dict[str, Any]] = []
    for raw_date, value in revenue.items():
        period_end = pd.Timestamp(cast(Any, raw_date)).tz_localize(None).normalize()
        records.append(
            {
                "date": period_end.strftime("%b %Y"),
                "sales": float(value),
            }
        )
    return {"quarterly_results": records}


def _normalize_openscreener_payload(
    payload: Mapping[str, Any],
    *,
    fields: tuple[str, ...],
    lag_days: int,
) -> pd.DataFrame:
    quarterly = _rows(payload, "quarterly_results")
    dated_rows: list[tuple[pd.Timestamp, dict[str, Any]]] = []
    skipped_undated = 0
    for row in quarterly:
        period_end = _parse_india_period_end(row.get("date"))
        if period_end is None:
            skipped_undated += 1
            continue
        dated_rows.append((period_end, row))
    if not dated_rows:
        if skipped_undated:
            LOG.warning(
                "Excluded %s openscreener/yfinance fundamental row(s) with no "
                "parseable period-end date; missing historical dates are not invented",
                skipped_undated,
            )
        return pd.DataFrame(columns=list(fields), index=pd.DatetimeIndex([]))

    dated_rows.sort(key=lambda item: item[0], reverse=True)
    sorted_rows = [row for _period_end, row in dated_rows]
    records: list[dict[str, Any]] = []
    for pos, (period_end, _row) in enumerate(dated_rows):
        effective = period_end + pd.Timedelta(days=lag_days)
        record: dict[str, Any] = {"effective_date": effective}
        if "revenue_up_3q" in fields:
            record["revenue_up_3q"] = _increased_last_n_revenues(sorted_rows, pos, 3)
        records.append({key: record.get(key) for key in ("effective_date", *fields)})

    if skipped_undated:
        LOG.warning(
            "Excluded %s openscreener/yfinance fundamental row(s) with no "
            "parseable period-end date; missing historical dates are not invented",
            skipped_undated,
        )

    frame = pd.DataFrame(records)
    frame.index = pd.to_datetime(frame.pop("effective_date"), errors="coerce")
    frame = frame[frame.index.notna()]
    frame.index = cast(pd.DatetimeIndex, frame.index).tz_localize(None).normalize()
    for col in fields:
        if col in frame.columns:
            frame[col] = pd.to_numeric(frame[col], errors="coerce")
    frame = frame[~frame.index.duplicated(keep="last")].sort_index()
    return frame.reindex(columns=list(fields))


class OpenScreenerFundamentalFetcher:
    markets = frozenset({"india"})
    effective_date_kind = EFFECTIVE_DATE_KIND_ESTIMATED_PERIOD_END_LAG

    def __init__(
        self,
        *,
        fields: Iterable[str] | None = None,
        lag_days: int = INDIA_FUNDAMENTAL_FILING_LAG_DAYS,
        refresh: bool = False,
        cache_ttl: float | None = 86400,
        max_workers: int = 8,
    ) -> None:
        self.fields = tuple(dict.fromkeys(fields or ("revenue_up_3q",)))
        self.lag_days = max(int(lag_days), 0)
        self.refresh = bool(refresh)
        self.cache_ttl = cache_ttl
        self.max_workers = max(int(max_workers), 1)

    def fetch(
        self,
        tickers: Iterable[str],
        start: date,
        end: date,
    ) -> dict[str, pd.DataFrame]:
        start_ts = pd.Timestamp(start).normalize()
        end_ts = pd.Timestamp(end).normalize()
        ticker_list = [t for t in dict.fromkeys(tickers) if t]
        if ticker_list:
            LOG.warning(
                "India fundamental effective dates from openscreener are estimated "
                "as period-end plus %s calendar day(s) (%s); they are not actual "
                "publication timestamps or original restatement-vintage history",
                self.lag_days,
                self.effective_date_kind,
            )

        def fetch_one(ticker: str) -> tuple[str, pd.DataFrame]:
            symbol = ticker.replace(".NS", "").replace(".BO", "").upper()

            fallback: dict[str, Any] = {}

            def fetch_payload(symbol: str = symbol) -> dict[str, Any]:
                return _fetch_openscreener_quarterly(symbol)

            payload: dict[str, Any] = _OPENSCREENER_PROVIDER.fetch(
                ("india", symbol),
                fetch_payload,
                refresh=self.refresh,
                fallback=fallback,
                ttl_seconds=self.cache_ttl,
                operation=f"backtest fundamentals {symbol}",
            )
            frame = _normalize_openscreener_payload(
                payload,
                fields=self.fields,
                lag_days=self.lag_days,
            )
            if frame.empty:

                def fetch_yf_payload(ticker: str = ticker) -> dict[str, Any]:
                    return _fetch_yfinance_quarterly_revenue(ticker)

                yf_payload: dict[str, Any] = _YFINANCE_FUNDAMENTALS_PROVIDER.fetch(
                    ("india", ticker),
                    fetch_yf_payload,
                    refresh=self.refresh,
                    fallback=fallback,
                    ttl_seconds=self.cache_ttl,
                    operation=f"backtest yfinance fundamentals {ticker}",
                )
                frame = _normalize_openscreener_payload(
                    yf_payload,
                    fields=self.fields,
                    lag_days=self.lag_days,
                )
            frame = _fundamental_window_with_prior(frame, start_ts, end_ts)
            return ticker, frame

        return _fan_out(
            ticker_list,
            fetch_one,
            fields=self.fields,
            max_workers=self.max_workers,
        )


class YFinanceFundamentalFetcher:
    markets = frozenset({"india"})
    effective_date_kind = EFFECTIVE_DATE_KIND_ESTIMATED_PERIOD_END_LAG

    def __init__(
        self,
        *,
        fields: Iterable[str] | None = None,
        lag_days: int = INDIA_FUNDAMENTAL_FILING_LAG_DAYS,
        refresh: bool = False,
        cache_ttl: float | None = 86400,
        max_workers: int = 8,
    ) -> None:
        self.fields = tuple(dict.fromkeys(fields or ("revenue_up_3q",)))
        self.lag_days = max(int(lag_days), 0)
        self.refresh = bool(refresh)
        self.cache_ttl = cache_ttl
        self.max_workers = max(int(max_workers), 1)

    def fetch(
        self,
        tickers: Iterable[str],
        start: date,
        end: date,
    ) -> dict[str, pd.DataFrame]:
        start_ts = pd.Timestamp(start).normalize()
        end_ts = pd.Timestamp(end).normalize()
        ticker_list = [t for t in dict.fromkeys(tickers) if t]
        if ticker_list:
            LOG.warning(
                "India fundamental effective dates from yfinance are estimated "
                "as period-end plus %s calendar day(s) (%s); they are not actual "
                "publication timestamps or original restatement-vintage history",
                self.lag_days,
                self.effective_date_kind,
            )

        def fetch_one(ticker: str) -> tuple[str, pd.DataFrame]:
            fallback: dict[str, Any] = {}

            def fetch_payload(ticker: str = ticker) -> dict[str, Any]:
                return _fetch_yfinance_quarterly_revenue(ticker)

            payload: dict[str, Any] = _YFINANCE_FUNDAMENTALS_PROVIDER.fetch(
                ("india", ticker),
                fetch_payload,
                refresh=self.refresh,
                fallback=fallback,
                ttl_seconds=self.cache_ttl,
                operation=f"backtest yfinance fundamentals {ticker}",
            )
            frame = _normalize_openscreener_payload(
                payload,
                fields=self.fields,
                lag_days=self.lag_days,
            )
            frame = _fundamental_window_with_prior(frame, start_ts, end_ts)
            return ticker, frame

        return _fan_out(
            ticker_list,
            fetch_one,
            fields=self.fields,
            max_workers=self.max_workers,
        )


@dataclass(frozen=True)
class _FundamentalProvider:
    fetcher_type: type[Any]
    default_lag_days: int


_FUNDAMENTAL_PROVIDERS = {
    "fmp": _FundamentalProvider(FMPFundamentalFetcher, 1),
    "openscreener": _FundamentalProvider(
        OpenScreenerFundamentalFetcher, INDIA_FUNDAMENTAL_FILING_LAG_DAYS
    ),
    "yfinance": _FundamentalProvider(
        YFinanceFundamentalFetcher, INDIA_FUNDAMENTAL_FILING_LAG_DAYS
    ),
}
_FUNDAMENTAL_PROVIDER_ALIASES = {"open-screener": "openscreener", "yf": "yfinance"}


def resolve_fundamental_provider(provider: str | None) -> str | None:
    resolved = (provider or "").strip().lower()
    if not resolved:
        return None
    resolved = _FUNDAMENTAL_PROVIDER_ALIASES.get(resolved, resolved)
    if resolved not in _FUNDAMENTAL_PROVIDERS:
        raise ValueError(f"Unknown fundamentals provider: {provider}")
    return resolved


def fundamental_filing_lag_days(provider: str | None) -> int:
    resolved = resolve_fundamental_provider(provider)
    return _FUNDAMENTAL_PROVIDERS[resolved].default_lag_days if resolved else 1


def build_fundamental_fetcher(
    provider: str | None,
    *,
    market: str,
    fields: Iterable[str] | None = None,
    lag_days: int = 1,
    refresh: bool = False,
) -> FundamentalFetcher | None:
    resolved = resolve_fundamental_provider(provider)
    if resolved is None:
        return None
    definition = _FUNDAMENTAL_PROVIDERS[resolved]
    if market not in definition.fetcher_type.markets:
        supported = ", ".join(sorted(definition.fetcher_type.markets))
        raise ValueError(
            f"--fundamentals-provider {resolved} currently supports only -m {supported}."
        )
    fetcher_args: dict[str, Any] = {
        "fields": fields,
        "lag_days": lag_days,
        "refresh": refresh,
    }
    if definition.fetcher_type is FMPFundamentalFetcher:
        fetcher_args["market"] = market
    return cast(FundamentalFetcher, definition.fetcher_type(**fetcher_args))


MAX_FUNDAMENTAL_AGE = pd.Timedelta(days=548)


def _expire_stale_fundamentals(
    aligned: pd.DataFrame, events: pd.DataFrame
) -> pd.DataFrame:
    if aligned.empty or not isinstance(aligned.index, pd.DatetimeIndex):
        return aligned
    stamps = pd.Series(events.index, index=events.index)
    out = aligned.copy()
    for column in aligned.columns:
        observed = stamps.where(events[column].notna()).ffill()
        observed = observed[~observed.index.duplicated(keep="last")]
        last_seen = observed.reindex(aligned.index, method="ffill")
        stale = (aligned.index - pd.DatetimeIndex(last_seen)) > MAX_FUNDAMENTAL_AGE
        if stale.any():
            out[column] = aligned[column].mask(stale)
    return out


def _fundamental_valuation_price(bars: pd.DataFrame) -> pd.Series:
    close = pd.to_numeric(bars["close"], errors="coerce").astype(float)
    fallback = close
    if "raw_close" in bars.columns:
        raw = pd.to_numeric(bars["raw_close"], errors="coerce").astype(float)
        factor_col = (
            "raw_split_factor"
            if "raw_split_factor" in bars.columns
            else ("split_factor" if "split_factor" in bars.columns else None)
        )
        if factor_col is not None:
            split_factor = pd.to_numeric(bars[factor_col], errors="coerce").astype(
                float
            )
            valid_factor = split_factor.notna() & (split_factor > 0)
            raw = raw.where(~valid_factor, raw / split_factor.where(valid_factor, 1.0))
        fallback = raw.where(raw.notna() & (raw > 0), close)
    if "dollar_volume" in bars.columns and "volume" in bars.columns:
        volume = pd.to_numeric(bars["volume"], errors="coerce").astype(float)
        dollar_volume = pd.to_numeric(bars["dollar_volume"], errors="coerce").astype(
            float
        )
        split_adj = dollar_volume / volume.where(volume > 0)
        return split_adj.where(split_adj.notna() & (split_adj > 0), fallback)
    return fallback


def _recompute_daily_valuations(
    aligned: pd.DataFrame, bars: pd.DataFrame
) -> pd.DataFrame:
    if aligned.empty or "close" not in bars.columns:
        return aligned
    if not any(
        col in aligned.columns
        for col in ("eps_ttm", "book_value_per_share", "diluted_shares")
    ):
        return aligned
    price = _fundamental_valuation_price(bars).reindex(aligned.index)
    valid_price = price.notna() & (price > 0)
    out = aligned.copy()
    if "eps_ttm" in out.columns:
        eps = pd.to_numeric(out["eps_ttm"], errors="coerce").astype(float)
        has_eps = eps.notna()
        computed_pe = (price / eps).where(valid_price & (eps > 0))
        if "pe_ttm" in out.columns:
            out["pe_ttm"] = out["pe_ttm"].where(~has_eps, computed_pe)
        else:
            out["pe_ttm"] = computed_pe
    if "book_value_per_share" in out.columns:
        bvps = pd.to_numeric(out["book_value_per_share"], errors="coerce").astype(float)
        has_bvps = bvps.notna()
        computed_pb = (price / bvps).where(valid_price & (bvps > 0))
        if "pb_ttm" in out.columns:
            out["pb_ttm"] = out["pb_ttm"].where(~has_bvps, computed_pb)
        else:
            out["pb_ttm"] = computed_pb
    if "diluted_shares" in out.columns:
        shares = pd.to_numeric(out["diluted_shares"], errors="coerce").astype(float)
        has_shares = shares.notna()
        computed_mcap = (price * shares).where(valid_price & (shares > 0))
        if "market_cap" in out.columns:
            out["market_cap"] = out["market_cap"].where(~has_shares, computed_mcap)
        else:
            out["market_cap"] = computed_mcap
    return out


def merge_fundamentals_into_bars(
    bars_by_tv: dict[str, pd.DataFrame],
    fundamentals_by_yf: Mapping[str, pd.DataFrame],
    yf_by_tv: Mapping[str, str],
    *,
    filing_lag_days: int,
    effective_date_kind: str,
) -> dict[str, pd.DataFrame]:
    out: dict[str, pd.DataFrame] = {}
    for tv_symbol, bars in bars_by_tv.items():
        if bars is None or bars.empty:
            out[tv_symbol] = bars
            continue
        fundamentals = fundamentals_by_yf.get(yf_by_tv.get(tv_symbol, ""))
        if fundamentals is None or fundamentals.empty:
            out[tv_symbol] = bars
            continue
        events = fundamentals.sort_index()
        aligned = events.ffill().reindex(bars.index, method="ffill")
        aligned = _expire_stale_fundamentals(aligned, events)
        aligned = _recompute_daily_valuations(aligned, bars)
        merged = bars.join(aligned, how="left")
        out[tv_symbol] = stamp_fundamentals(
            merged,
            columns=tuple(aligned.columns),
            filing_lag_days=filing_lag_days,
            effective_date_kind=effective_date_kind,
        )
    return out
