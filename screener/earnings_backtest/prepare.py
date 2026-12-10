from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any

import pandas as pd

from screener.backtester.data import PriceFetcher
from screener.earnings_backtest.earnings_dates import filter_estimated_earnings

logger = logging.getLogger(__name__)

CollectEvents = Callable[..., pd.DataFrame]

FetchPrices = Callable[..., dict[str, pd.DataFrame]]

RefineEvents = Callable[[pd.DataFrame], pd.DataFrame]

PriceWindow = Callable[[pd.DataFrame, date], tuple[date, date]]

LoadMembership = Callable[[], dict[str, date | None] | None]


@dataclass(frozen=True)
class EventsAndPrices:
    events: pd.DataFrame
    prices: dict[str, pd.DataFrame]
    warnings: tuple[str, ...] = ()


def _filter_by_sp500_membership(
    events_df: pd.DataFrame,
    membership: dict[str, date | None],
) -> tuple[pd.DataFrame, int]:
    dated = {sym: added for sym, added in membership.items() if added is not None}
    if not dated or events_df.empty:
        return events_df, 0
    keep_mask = [
        not (
            (added := dated.get(str(ticker))) is not None
            and pd.Timestamp(ed) < pd.Timestamp(added)
        )
        for ticker, ed in zip(
            events_df["ticker"], events_df["earnings_date"], strict=True
        )
    ]
    keep = pd.Series(keep_mask, index=events_df.index)
    dropped = int((~keep).sum())
    if dropped == 0:
        return events_df, 0
    return events_df.loc[keep].copy(), dropped


def _survivorship_warning(market: str) -> str:
    label = (
        "S&P 500"
        if market == "us"
        else ("Nifty 500" if market == "india" else f"{market} index")
    )
    return (
        f"survivorship bias: running on current {label} constituents without "
        "historical point-in-time membership"
    )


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
    include_estimated: bool = False,
    load_membership: LoadMembership | None = None,
) -> EventsAndPrices:
    run_warnings: list[str] = []
    used_default_universe = tickers is None
    if tickers is None:
        tickers = load_universe(market)
        if market != "us":
            msg = _survivorship_warning(market)
            run_warnings.append(msg)
            logger.warning(msg)

    cutoff_date = date.today() - timedelta(days=years * 365)
    events_df = collect_events(
        tickers,
        years=years,
        batch_size=batch_size,
        market=market,
        **(collect_kwargs or {}),
    )
    if events_df.empty:
        if used_default_universe and market == "us":
            msg = _survivorship_warning(market)
            run_warnings.append(msg)
            logger.warning(msg)
        return EventsAndPrices(events_df, {}, warnings=tuple(run_warnings))

    events_df = filter_estimated_earnings(
        events_df,
        include_estimated=include_estimated,
        context=f"prepare_earnings_run({market})",
    )
    if events_df.empty:
        if used_default_universe and market == "us":
            msg = _survivorship_warning(market)
            run_warnings.append(msg)
            logger.warning(msg)
        return EventsAndPrices(events_df, {}, warnings=tuple(run_warnings))

    events_df = events_df.copy()
    events_df["earnings_date"] = pd.to_datetime(events_df["earnings_date"])
    events_df = events_df[
        (events_df["earnings_date"] >= pd.Timestamp(cutoff_date))
        & (events_df["earnings_date"] <= pd.Timestamp(date.today()))
    ]

    if used_default_universe and market == "us":
        membership = load_membership() if load_membership is not None else None
        if membership:
            events_df, dropped_pre_inclusion = _filter_by_sp500_membership(
                events_df, membership
            )
            msg = (
                "survivorship bias: filtered "
                f"{dropped_pre_inclusion} pre-inclusion S&P 500 event(s) using "
                "'date added' membership; removed/delisted historical constituents "
                "are not reconstructed"
            )
            run_warnings.append(msg)
            logger.warning(msg)
        else:
            msg = _survivorship_warning(market)
            run_warnings.append(msg)
            logger.warning(msg)

    if refine_events is not None:
        events_df = refine_events(events_df)
    if events_df.empty:
        return EventsAndPrices(events_df, {}, warnings=tuple(run_warnings))

    event_tickers = events_df["ticker"].unique().tolist()
    start, end = price_window(events_df, cutoff_date)
    price_data = fetch_prices(
        event_tickers, start, end, fetcher=fetcher, batch_size=batch_size
    )
    price_data = {k: v for k, v in price_data.items() if not v.empty}
    return EventsAndPrices(events_df, price_data, warnings=tuple(run_warnings))


__all__ = ["EventsAndPrices", "prepare_earnings_run"]
