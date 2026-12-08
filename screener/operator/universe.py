from __future__ import annotations

from datetime import date

from screener.logging_config import get_logger

from .fetch import fetch_fo_bhavcopy

log = get_logger(__name__)


def fno_symbols(d: date) -> list[str]:
    df = fetch_fo_bhavcopy(d)
    return sorted(df["SYMBOL"].unique().tolist())


def cash_top_500() -> list[str]:
    from screener.research.pine_runner import load_universe

    return load_universe("india")


def combined_universe(d: date, *, mode: str = "fo+cash") -> tuple[list[str], set[str]]:
    fno = fno_symbols(d)
    fno_set = set(fno)
    if mode == "fo":
        return fno, fno_set
    if mode == "fo+cash":
        try:
            cash = cash_top_500()
        except (ConnectionError, TimeoutError, ValueError, RuntimeError) as exc:
            log.warning("operator.cash_universe_load_failed", error=str(exc))
            return fno, fno_set
        union = sorted(set(fno) | set(cash))
        return union, fno_set
    raise ValueError(f"unknown universe mode: {mode}")
