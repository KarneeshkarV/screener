from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any

import pandas as pd

from screener.backtester.data import PriceFetcher

CollectEvents = Callable[..., pd.DataFrame]

FetchPrices = Callable[..., dict[str, pd.DataFrame]]

RefineEvents = Callable[[pd.DataFrame], pd.DataFrame]

PriceWindow = Callable[[pd.DataFrame, date], tuple[date, date]]


@dataclass(frozen=True)
class EventsAndPrices:
    events: pd.DataFrame
    prices: dict[str, pd.DataFrame]


def prepare_earnings_run(
    *,
    market: str,
    years: int,
    batch_size: int,
    tickers: list[str] | None,
    load_universe: Callable[[str], list[str]],
    collect_events: CollectEvents,
    fetch_prices: FetchPrices,
    price_window: PriceWindow,
    collect_kwargs: dict[str, Any] | None = None,
    refine_events: RefineEvents | None = None,
    fetcher: PriceFetcher | None = None,
) -> EventsAndPrices:
    if tickers is None:
        tickers = load_universe(market)

    cutoff_date = date.today() - timedelta(days=years * 365)
    events_df = collect_events(
        tickers,
        years=years,
        batch_size=batch_size,
        market=market,
        **(collect_kwargs or {}),
    )
    if events_df.empty:
        return EventsAndPrices(events_df, {})

    events_df = events_df.copy()
    events_df["earnings_date"] = pd.to_datetime(events_df["earnings_date"])
    events_df = events_df[
        (events_df["earnings_date"] >= pd.Timestamp(cutoff_date))
        & (events_df["earnings_date"] <= pd.Timestamp(date.today()))
    ]
    if refine_events is not None:
        events_df = refine_events(events_df)
    if events_df.empty:
        return EventsAndPrices(events_df, {})

    event_tickers = events_df["ticker"].unique().tolist()
    start, end = price_window(events_df, cutoff_date)
    price_data = fetch_prices(
        event_tickers, start, end, fetcher=fetcher, batch_size=batch_size
    )
    price_data = {k: v for k, v in price_data.items() if not v.empty}
    return EventsAndPrices(events_df, price_data)


__all__ = ["EventsAndPrices", "prepare_earnings_run"]
