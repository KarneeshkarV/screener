from __future__ import annotations

from datetime import date

import pandas as pd

from screener.backtester.data import PriceFetcher, YFinancePriceFetcher


def load_sp500() -> list[str]:
    from screener.universes import load_current_universe

    univ = load_current_universe("sp500")
    return list(univ.symbols)


def load_nifty500() -> list[str]:
    from screener.universes import load_current_universe

    univ = load_current_universe("nifty500")
    return list(univ.symbols)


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
    "load_universe",
]
