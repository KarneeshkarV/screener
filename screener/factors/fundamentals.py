from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

FUNDAMENTAL_COLUMNS: tuple[str, ...] = (
    "pe_ttm",
    "pb_ttm",
    "roe_ttm",
    "debt_to_equity",
    "revenue_growth_yoy",
    "eps_growth_yoy",
    "revenue_up_3q",
    "revenue_down_2q",
    "market_cap",
)

FUNDAMENTAL_PROVENANCE_KEY = "fundamentals"


EFFECTIVE_DATE_KIND_FILING_TIMESTAMP = "filing_timestamp"
EFFECTIVE_DATE_KIND_ESTIMATED_PERIOD_END_LAG = "estimated_period_end_lag"


@dataclass(frozen=True)
class FundamentalProvenance:
    columns: tuple[str, ...]
    filing_lag_days: int
    effective_date_kind: str


def stamp_fundamentals(
    frame: pd.DataFrame,
    *,
    columns: tuple[str, ...],
    filing_lag_days: int,
    effective_date_kind: str,
) -> pd.DataFrame:
    frame.attrs[FUNDAMENTAL_PROVENANCE_KEY] = FundamentalProvenance(
        columns=tuple(columns),
        filing_lag_days=int(filing_lag_days),
        effective_date_kind=str(effective_date_kind),
    )
    return frame


def fundamental_provenance(frame: pd.DataFrame) -> FundamentalProvenance | None:
    stamp = frame.attrs.get(FUNDAMENTAL_PROVENANCE_KEY)
    return stamp if isinstance(stamp, FundamentalProvenance) else None


__all__ = [
    "EFFECTIVE_DATE_KIND_ESTIMATED_PERIOD_END_LAG",
    "EFFECTIVE_DATE_KIND_FILING_TIMESTAMP",
    "FUNDAMENTAL_COLUMNS",
    "FUNDAMENTAL_PROVENANCE_KEY",
    "FundamentalProvenance",
    "fundamental_provenance",
    "stamp_fundamentals",
]
