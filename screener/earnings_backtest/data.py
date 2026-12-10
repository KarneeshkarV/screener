from __future__ import annotations

import logging
from datetime import date

import pandas as pd

from screener.backtester.data import PriceFetcher, YFinancePriceFetcher

logger = logging.getLogger(__name__)


def load_sp500() -> list[str]:
    from screener.universes import load_current_universe

    univ = load_current_universe("sp500")
    logger.warning(
        "earnings_universe_survivorship_bias: using current S&P 500 constituents "
        "without full historical point-in-time membership"
    )
    return list(univ.symbols)


def load_nifty500() -> list[str]:
    from screener.universes import load_current_universe

    univ = load_current_universe("nifty500")
    logger.warning(
        "earnings_universe_survivorship_bias: using current Nifty 500 constituents "
        "without historical point-in-time membership"
    )
    return list(univ.symbols)


def load_sp500_membership_dates() -> dict[str, date | None] | None:
    from screener.universes import load_sp500_membership

    try:
        return load_sp500_membership()
    except Exception as exc:
        logger.debug("sp500_membership_unavailable", extra={"error": str(exc)})
        return None


def load_universe(market: str) -> list[str]:
    if market == "us":
        return load_sp500()
    if market == "india":
        return load_nifty500()
    raise ValueError(f"Unknown market: {market!r}")


def fetch_price_data(
    tickers: list[str],
    start: date,
    end: date,
    fetcher: PriceFetcher | None = None,
    batch_size: int = 50,
) -> dict[str, pd.DataFrame]:
    if fetcher is None:
        fetcher = YFinancePriceFetcher(auto_adjust=True)

    all_data: dict[str, pd.DataFrame] = {}
    for i in range(0, len(tickers), batch_size):
        batch = tickers[i : i + batch_size]
        data = fetcher.fetch(batch, start, end)
        all_data.update(data)
        for k in list(data.keys()):
            if data[k].empty:
                del data[k]
    return all_data


__all__ = [
    "fetch_price_data",
    "load_nifty500",
    "load_sp500",
    "load_sp500_membership_dates",
    "load_universe",
]
