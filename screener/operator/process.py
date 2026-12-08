from __future__ import annotations

import logging
from collections.abc import Mapping
from datetime import date, timedelta
from typing import cast

import pandas as pd

from screener.options.metrics import compute_chain_metrics
from screener.options.models import OptionChain
from screener.options.nse_bhavcopy import load_bhavcopy_chains

from .fetch import (
    fetch_cash_bhavcopy,
    fetch_fo_bhavcopy,
    fifty_two_week_hl,
    latest_trading_day,
    near_month_oi,
)
from .universe import combined_universe

LOG = logging.getLogger(__name__)

DELIVERY_LOOKBACK = 5


def _options_oi_confirmation(chains: Mapping[str, OptionChain]) -> pd.DataFrame:
    columns = [
        "SYMBOL",
        "ATM_Call_Writing_OI",
        "ATM_Put_Writing_OI",
        "Options_OI_Confirmation",
    ]
    if not chains:
        return pd.DataFrame(columns=columns)
    rows: list[dict[str, object]] = []
    for symbol, chain in chains.items():
        metrics = compute_chain_metrics(chain)
        call_writing = metrics.call_writing_near_spot
        put_writing = metrics.put_writing_near_spot
        if call_writing is None or put_writing is None:
            confirmation = None
        elif put_writing > call_writing and put_writing > 0:
            confirmation = "Bullish: put writing"
        elif call_writing > put_writing and call_writing > 0:
            confirmation = "Bearish: call writing"
        else:
            confirmation = "Neutral"
        rows.append(
            {
                "SYMBOL": symbol,
                "ATM_Call_Writing_OI": call_writing,
                "ATM_Put_Writing_OI": put_writing,
                "Options_OI_Confirmation": confirmation,
            }
        )
    return pd.DataFrame(rows, columns=columns)


def _trailing_trading_days(d: date, n: int) -> list[date]:
    days: list[date] = []
    cursor = d - timedelta(days=1)
    while len(days) < n:
        td = latest_trading_day(cursor)
        days.append(td)
        cursor = td - timedelta(days=1)
    return days


def _five_day_avg_delivery(as_of: date) -> pd.DataFrame:
    days = _trailing_trading_days(as_of, DELIVERY_LOOKBACK)
    frames = []
    for td in days:
        df = fetch_cash_bhavcopy(td)[["SYMBOL", "DELIV_QTY"]].copy()
        df["_d"] = td
        frames.append(df)
    stacked = pd.concat(frames, ignore_index=True)
    avg = stacked.groupby("SYMBOL", as_index=False)["DELIV_QTY"].mean()
    avg_frame = cast(pd.DataFrame, avg)
    return avg_frame.rename(columns={"DELIV_QTY": "5_Day_Avg_Delivery"})


def build_dataset(
    as_of: date | None = None, *, universe_mode: str = "fo+cash"
) -> tuple[pd.DataFrame, date]:
    today = as_of or date.today()
    today = latest_trading_day(today)
    LOG.info("operator scan for trading day %s", today)

    universe, fno_set = combined_universe(today, mode=universe_mode)
    LOG.info("universe size: %d (F&O: %d)", len(universe), len(fno_set))

    cash_today = fetch_cash_bhavcopy(today)
    avg_deliv = _five_day_avg_delivery(today)

    fo_today_raw = fetch_fo_bhavcopy(today)
    options_confirmation = _options_oi_confirmation(
        load_bhavcopy_chains(today, derive_iv=False)
    )
    fo_today = near_month_oi(fo_today_raw)
    prev_day = _trailing_trading_days(today, 1)[0]
    fo_prev = near_month_oi(fetch_fo_bhavcopy(prev_day))[["SYMBOL", "Cumulative_OI"]]
    fo_prev = fo_prev.rename(columns={"Cumulative_OI": "Prev_Cumulative_OI"})

    hl = fifty_two_week_hl(universe, today)

    base = pd.DataFrame({"SYMBOL": universe})
    df = base.merge(cash_today, on="SYMBOL", how="left")
    df = df.merge(avg_deliv, on="SYMBOL", how="left")
    df = df.merge(fo_today, on="SYMBOL", how="left")
    df = df.merge(fo_prev, on="SYMBOL", how="left")
    df = df.merge(hl, on="SYMBOL", how="left")
    df = df.merge(options_confirmation, on="SYMBOL", how="left")

    df["%_Change_Price"] = (df["CLOSE_PRICE"] / df["PREV_CLOSE"] - 1.0) * 100.0

    df["%_Change_OI"] = (df["Cumulative_OI"] / df["Prev_Cumulative_OI"] - 1.0) * 100.0

    df["%_Change_Delivery"] = (df["DELIV_QTY"] / df["5_Day_Avg_Delivery"]) * 100.0

    df["Dist_From_52W_High"] = (
        (df["_52W_High"] - df["CLOSE_PRICE"]) / df["_52W_High"]
    ) * 100.0

    df["_is_fno"] = df["SYMBOL"].isin(fno_set)

    return df, today
