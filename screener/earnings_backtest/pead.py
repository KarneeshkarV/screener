from __future__ import annotations

import logging
from datetime import date
from typing import Any, cast

import pandas as pd

from screener.backtester.costs import (
    CostModel,
    apply_round_trip_costs,
    build_cost_model,
)
from screener.backtester.data import PriceFetcher
from screener.backtester.slippage import fixed_bps_round_trip
from screener.earnings_backtest.data import (
    fetch_price_data,
    load_sp500_membership_dates,
    load_universe,
)
from screener.earnings_backtest.earnings_dates import collect_earnings_events
from screener.earnings_backtest.models import PeadTrade
from screener.earnings_backtest.prepare import (
    DEFAULT_POSITION_NOTIONAL,
    prepare_earnings_run,
)
from screener.ledger import compute_event_trade_summary

logger = logging.getLogger(__name__)


EXIT_MODES = ("fixed", "dynamic")


def run_pead_backtest(
    market: str,
    years: int = 3,
    min_surprise: float = 5.0,
    hold_days: int = 40,
    commission_bps: float = 10.0,
    cost_model: str = "flat",
    slippage_bps: float = 5.0,
    batch_size: int = 50,
    tickers: list[str] | None = None,
    fetcher: PriceFetcher | None = None,
    exit_mode: str = "fixed",
    *,
    position_size: float = DEFAULT_POSITION_NOTIONAL,
    include_estimated: bool = False,
) -> list[PeadTrade]:
    if hold_days < 1:
        raise ValueError("hold_days must be >= 1")
    if exit_mode not in EXIT_MODES:
        raise ValueError(f"exit_mode must be one of {EXIT_MODES}")
    if position_size <= 0:
        raise ValueError("position_size must be > 0")

    surprise_source = "fmp" if market == "india" else None

    def _refine(events_df: pd.DataFrame) -> pd.DataFrame:
        events_df = events_df.copy()
        events_df["surprise_pct"] = pd.to_numeric(
            events_df["surprise_pct"], errors="coerce"
        )
        events_df = events_df.dropna(subset=["surprise_pct"])
        if exit_mode == "fixed":
            events_df = events_df[events_df["surprise_pct"] >= min_surprise]
        return events_df

    prepared = prepare_earnings_run(
        market=market,
        years=years,
        batch_size=batch_size,
        tickers=tickers,
        load_universe=load_universe,
        collect_events=collect_earnings_events,
        fetch_prices=fetch_price_data,
        price_window=lambda events_df, _cutoff: _pead_price_window(
            events_df, exit_mode, hold_days
        ),
        collect_kwargs={"surprise_source": surprise_source},
        refine_events=_refine,
        fetcher=fetcher,
        include_estimated=include_estimated,
        load_membership=load_sp500_membership_dates,
    )
    events_df = prepared.events
    price_data = prepared.prices
    if events_df.empty:
        logger.warning("no_pead_events_found")
        return []

    costs = build_cost_model(cost_model, commission_bps=float(commission_bps))
    if exit_mode == "dynamic":
        trades = _simulate_dynamic_hold(
            events_df,
            price_data,
            min_surprise,
            costs,
            slippage_bps,
            position_size=position_size,
        )
    else:
        trades = _simulate_fixed_hold(
            events_df,
            price_data,
            hold_days,
            costs,
            slippage_bps,
            position_size=position_size,
        )

    logger.info("pead_backtest_complete", extra={"trades": len(trades)})
    return trades


def _pead_price_window(
    events_df: pd.DataFrame, exit_mode: str, hold_days: int
) -> tuple[date, date]:
    earliest = (events_df["earnings_date"].min() - pd.Timedelta(days=5)).date()
    if exit_mode == "dynamic":
        latest = date.today()
    else:
        latest = (
            events_df["earnings_date"].max()
            + pd.Timedelta(days=int(hold_days * 1.6) + 10)
        ).date()
    return earliest, latest


def _simulate_fixed_hold(
    events_df: pd.DataFrame,
    price_data: dict[str, pd.DataFrame],
    hold_days: int,
    costs: CostModel,
    slippage_bps: float,
    *,
    position_size: float = DEFAULT_POSITION_NOTIONAL,
) -> list[PeadTrade]:
    trades: list[PeadTrade] = []
    for _, event in events_df.iterrows():
        ticker = event["ticker"]
        ed = pd.Timestamp(event["earnings_date"]).normalize()

        bars = price_data.get(ticker)
        if bars is None or bars.empty:
            continue

        post_bars = bars[bars.index > ed]
        if post_bars.empty:
            continue

        entry_idx = bars.index.get_indexer(pd.Index([post_bars.index[0]]))[0]
        exit_idx = entry_idx + hold_days - 1
        if exit_idx >= len(bars):
            continue

        entry_price = float(bars.iloc[entry_idx]["open"])
        exit_price = float(bars.iloc[exit_idx]["close"])
        if entry_price <= 0:
            continue

        entry_price, exit_price = fixed_bps_round_trip(
            entry_price, exit_price, slippage_bps
        )

        shares = position_size / entry_price
        ret_raw, ret_net, trade_fees = apply_round_trip_costs(
            entry_price, exit_price, costs, shares=shares
        )

        entry_ts = bars.index[entry_idx]
        exit_ts = bars.index[exit_idx]
        trades.append(
            PeadTrade(
                ticker=ticker,
                earnings_date=ed.date(),
                entry_date=entry_ts.date(),
                exit_date=exit_ts.date(),
                entry_price=round(entry_price, 4),
                exit_price=round(exit_price, 4),
                return_pct=round(ret_net * 100, 4),
                surprise_pct=round(float(event["surprise_pct"]), 4),
                holding_days=hold_days,
                details={
                    "raw_return_pct": round(ret_raw * 100, 4),
                    "fees": trade_fees,
                },
            )
        )
    return trades


def _dynamic_trade(
    ticker: str,
    position: dict[str, Any],
    exit_ts: Any,
    exit_price: float,
    bars: pd.DataFrame,
    costs: CostModel,
    slippage_bps: float,
    exit_reason: str,
    *,
    position_size: float = DEFAULT_POSITION_NOTIONAL,
) -> PeadTrade:
    entry_ts = position["entry_ts"]
    entry_fill, exit_fill = fixed_bps_round_trip(
        position["entry_price"], exit_price, slippage_bps
    )
    shares = position_size / entry_fill
    ret_raw, ret_net, trade_fees = apply_round_trip_costs(
        entry_fill, exit_fill, costs, shares=shares
    )
    holding_days = len(bars[(bars.index >= entry_ts) & (bars.index <= exit_ts)])
    return PeadTrade(
        ticker=ticker,
        earnings_date=position["earnings_date"].date(),
        entry_date=entry_ts.date() if hasattr(entry_ts, "date") else entry_ts,
        exit_date=exit_ts.date() if hasattr(exit_ts, "date") else exit_ts,
        entry_price=round(entry_fill, 4),
        exit_price=round(exit_fill, 4),
        return_pct=round(ret_net * 100, 4),
        surprise_pct=round(position["surprise"], 4),
        holding_days=holding_days,
        details={
            "raw_return_pct": round(ret_raw * 100, 4),
            "exit_reason": exit_reason,
            "fees": trade_fees,
        },
    )


def _simulate_dynamic_hold(
    events_df: pd.DataFrame,
    price_data: dict[str, pd.DataFrame],
    min_surprise: float,
    costs: CostModel,
    slippage_bps: float,
    *,
    position_size: float = DEFAULT_POSITION_NOTIONAL,
) -> list[PeadTrade]:
    trades: list[PeadTrade] = []
    for ticker_key, group in events_df.groupby("ticker"):
        ticker = str(ticker_key)
        bars = price_data.get(ticker)
        if bars is None or bars.empty:
            continue

        group = group.sort_values("earnings_date")
        position: dict[str, Any] | None = None

        for _, event in group.iterrows():
            ed = pd.Timestamp(event["earnings_date"]).normalize()
            surprise = float(event["surprise_pct"])
            meets_criteria = surprise >= min_surprise

            if position is None and meets_criteria:
                post_bars = bars[bars.index > ed]
                if post_bars.empty:
                    continue
                entry_price = float(post_bars.iloc[0]["open"])
                if entry_price <= 0:
                    continue
                position = {
                    "entry_ts": post_bars.index[0],
                    "entry_price": entry_price,
                    "earnings_date": ed,
                    "surprise": surprise,
                }
            elif position is not None and not meets_criteria:
                post_bars = bars[bars.index > ed]
                if post_bars.empty:
                    exit_ts = bars.index[-1]
                    exit_price = float(bars.iloc[-1]["close"])
                else:
                    exit_ts = post_bars.index[0]
                    exit_price = float(post_bars.iloc[0]["open"])
                trades.append(
                    _dynamic_trade(
                        ticker,
                        position,
                        exit_ts,
                        exit_price,
                        bars,
                        costs,
                        slippage_bps,
                        exit_reason="criteria_failed",
                        position_size=position_size,
                    )
                )
                position = None

        if position is not None:
            trades.append(
                _dynamic_trade(
                    ticker,
                    position,
                    bars.index[-1],
                    float(bars.iloc[-1]["close"]),
                    bars,
                    costs,
                    slippage_bps,
                    exit_reason="end_of_data",
                    position_size=position_size,
                )
            )
    return trades


def compute_pead_summary(
    trades: list[PeadTrade],
    min_surprise: float,
    hold_days: int,
) -> dict:
    summary: dict[str, object] = dict(
        compute_event_trade_summary(trades, strategy="pead")
    )
    summary["min_surprise_pct"] = min_surprise
    summary["hold_days"] = hold_days
    summary["surprise_quintiles"] = surprise_quintiles(trades)
    return summary


def surprise_quintiles(trades: list[PeadTrade]) -> dict[str, dict[str, float]]:
    if len(trades) < 5:
        return {}
    df = pd.DataFrame(
        {
            "surprise": [t.surprise_pct for t in trades],
            "ret": [t.return_pct for t in trades],
        }
    )
    try:
        df["bin"] = pd.qcut(df["surprise"], 5, labels=False, duplicates="drop")
    except ValueError:
        return {}
    if df["bin"].nunique() < 2:
        return {}

    out: dict[str, dict[str, float]] = {}
    for bin_id, grp in df.groupby("bin"):
        out[f"Q{int(cast(Any, bin_id)) + 1}"] = {
            "trades": len(grp),
            "avg_surprise_pct": round(float(grp["surprise"].mean()), 4),
            "avg_return_pct": round(float(grp["ret"].mean()), 4),
            "median_return_pct": round(float(grp["ret"].median()), 4),
            "win_rate": round(float((grp["ret"] > 0).mean()) * 100, 2),
        }
    return out


__all__ = [
    "EXIT_MODES",
    "PeadTrade",
    "compute_pead_summary",
    "run_pead_backtest",
    "surprise_quintiles",
]
