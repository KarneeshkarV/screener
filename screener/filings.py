from __future__ import annotations

import logging
import urllib.parse
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any

from screener import fmp
from screener.providers import CachedProvider, ProviderSpec

logger = logging.getLogger(__name__)

_FMP_FILINGS_PROVIDER = CachedProvider(
    ProviderSpec(provider="fmp", namespace="fmp_filings", ttl_seconds=86400)
)
_FMP_REPORT_PROVIDER = CachedProvider(
    ProviderSpec(
        provider="fmp", namespace="fmp_financial_reports", ttl_seconds=7 * 86400
    )
)

_MAX_PAGES = 10

VALID_PERIODS = ("FY", "Q1", "Q2", "Q3")


@dataclass(frozen=True)
class Filing:
    symbol: str
    type: str
    filing_date: date | None
    accepted_date: date | None
    link: str
    final_link: str


@dataclass(frozen=True)
class SectionRow:
    label: str
    values: list[str]


@dataclass(frozen=True)
class ReportSection:
    name: str
    rows: list[SectionRow]

    def raw(self) -> list[dict[str, list[str]]]:
        return [{row.label: row.values} for row in self.rows]


@dataclass(frozen=True)
class FinancialReport:
    symbol: str
    period: str
    year: int | None
    sections: list[ReportSection]

    def section_names(self) -> list[str]:
        return [section.name for section in self.sections]


def parse_date(value: Any) -> date | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        return datetime.fromisoformat(text).date()
    except ValueError:
        pass
    try:
        return datetime.strptime(text[:10], "%Y-%m-%d").date()
    except ValueError:
        return None


def parse_filings(payload: Any) -> list[Filing]:
    """Parse a raw ``sec_filings`` payload into :class:`Filing` records.

    Non-list payloads (e.g. FMP's ``{"Error Message": ...}``) yield an empty
    list. FMP's ``fillingDate`` misspelling is read as the filing date.
    """
    if not isinstance(payload, list):
        return []
    filings: list[Filing] = []
    for row in payload:
        if not isinstance(row, dict):
            continue
        filings.append(
            Filing(
                symbol=str(row.get("symbol") or ""),
                type=str(row.get("type") or ""),
                filing_date=parse_date(row.get("fillingDate")),
                accepted_date=parse_date(row.get("acceptedDate")),
                link=str(row.get("link") or ""),
                final_link=str(row.get("finalLink") or ""),
            )
        )
    return filings


def _parse_section(name: str, value: Any) -> ReportSection:
    rows: list[SectionRow] = []
    entries = value if isinstance(value, list) else []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        for label, cells in entry.items():
            if isinstance(cells, list):
                values = [str(cell) for cell in cells]
            else:
                values = [str(cells)]
            rows.append(SectionRow(label=str(label), values=values))
    return ReportSection(name=str(name), rows=rows)


def parse_report(payload: Any) -> FinancialReport | None:
    if not isinstance(payload, dict):
        return None
    meta = {"symbol", "period", "year"}
    sections = [
        _parse_section(key, value) for key, value in payload.items() if key not in meta
    ]
    if not sections:
        return None
    year_raw = payload.get("year")
    try:
        year = int(year_raw) if year_raw is not None else None
    except (TypeError, ValueError):
        year = None
    return FinancialReport(
        symbol=str(payload.get("symbol") or ""),
        period=str(payload.get("period") or ""),
        year=year,
        sections=sections,
    )


def match_sections(report: FinancialReport, pattern: str) -> list[ReportSection]:
    needle = pattern.strip().lower()
    if not needle:
        return []
    return [s for s in report.sections if needle in s.name.lower()]


def _fetch_filings_raw(
    symbol: str,
    *,
    api_key: str,
    filing_type: str | None,
    limit: int,
    cache_ttl: float | None,
    refresh: bool,
) -> list[dict]:
    def _fetch() -> list[dict]:
        client = fmp.FmpClient(api_key, timeout=20)
        path = f"sec_filings/{urllib.parse.quote(symbol)}"
        collected: list[dict] = []
        for page in range(_MAX_PAGES):
            params: dict[str, Any] = {"page": page}
            if filing_type:
                params["type"] = filing_type
            payload = client.get(path, params)
            if not isinstance(payload, list) or not payload:
                break
            collected.extend(row for row in payload if isinstance(row, dict))
            if len(collected) >= limit:
                break
        else:
            logger.warning(
                "FMP filings for %s may be truncated at %d pages",
                symbol,
                _MAX_PAGES,
            )
        return collected

    return _FMP_FILINGS_PROVIDER.fetch(
        ("sec_filings", symbol, filing_type or "", int(limit)),
        _fetch,
        refresh=refresh,
        fallback=[],
        ttl_seconds=cache_ttl,
        operation=f"sec filings {symbol}",
    )


def load_filings(
    symbol: str,
    *,
    api_key: str,
    filing_type: str | None = None,
    limit: int = 20,
    cache_ttl: float | None = 86400,
    refresh: bool = False,
) -> list[Filing]:
    raw = _fetch_filings_raw(
        symbol,
        api_key=api_key,
        filing_type=filing_type,
        limit=limit,
        cache_ttl=cache_ttl,
        refresh=refresh,
    )
    return parse_filings(raw)[:limit]


def _fetch_report_raw(
    symbol: str,
    *,
    api_key: str,
    year: int,
    period: str,
    cache_ttl: float | None,
    refresh: bool,
) -> Any:
    def _fetch() -> Any:
        client = fmp.FmpClient(api_key, base_url=fmp.FMP_V4_BASE_URL, timeout=20)
        return client.get(
            "financial-reports-json",
            {"symbol": symbol, "year": year, "period": period},
        )

    return _FMP_REPORT_PROVIDER.fetch(
        ("financial_reports_json", symbol, int(year), period),
        _fetch,
        refresh=refresh,
        fallback=None,
        ttl_seconds=cache_ttl,
        operation=f"financial report {symbol} {year} {period}",
    )


def load_report(
    symbol: str,
    *,
    api_key: str,
    year: int,
    period: str = "FY",
    cache_ttl: float | None = 7 * 86400,
    refresh: bool = False,
) -> FinancialReport | None:
    payload = _fetch_report_raw(
        symbol,
        api_key=api_key,
        year=year,
        period=period,
        cache_ttl=cache_ttl,
        refresh=refresh,
    )
    return parse_report(payload)


__all__ = [
    "VALID_PERIODS",
    "Filing",
    "FinancialReport",
    "ReportSection",
    "SectionRow",
    "load_filings",
    "load_report",
    "match_sections",
    "parse_date",
    "parse_filings",
    "parse_report",
]
