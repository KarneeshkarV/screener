from __future__ import annotations

from collections.abc import Sequence
from datetime import date, datetime
from typing import Literal, Protocol, runtime_checkable

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict

TradeTime = date | datetime | pd.Timestamp
ExitReason = Literal[
    "stop",
    "target",
    "trail",
    "time",
    "exit_expr",
    "eod",
    "delisted",
    "settlement",
    "rank",
    "session",
    "expiry",
    "dte",
    "end",
]


class Trade(BaseModel):
    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    entry_date: TradeTime
    exit_date: TradeTime


@runtime_checkable
class EventTradeSummary(Protocol):
    @property
    def entry_date(self) -> date: ...

    @property
    def exit_date(self) -> date: ...

    @property
    def return_pct(self) -> float: ...

    @property
    def passed_filter(self) -> bool: ...


CALENDAR_DAYS_PER_YEAR = 365.25
TRADING_DAYS_PER_YEAR = 252.0


def positive_return_rate_pct(returns: np.ndarray) -> float:
    return round(float((returns > 0).mean()) * 100, 2)


def trade_return_sharpe_by_holding_period(
    returns: np.ndarray,
    average_holding_days: float,
    *,
    days_per_year: float = CALENDAR_DAYS_PER_YEAR,
) -> float:
    if (
        len(returns) <= 1
        or average_holding_days <= 0
        or days_per_year <= 0
        or np.std(returns) == 0
    ):
        return 0.0
    average_annualized = np.mean(returns) / average_holding_days * days_per_year
    std_annualized = (
        np.std(returns) / np.sqrt(average_holding_days) * np.sqrt(days_per_year)
    )
    return round(
        float(average_annualized / std_annualized) if std_annualized > 0 else 0.0,
        4,
    )


def _simulate_event_equity(
    trades: Sequence[EventTradeSummary],
    *,
    initial_capital: float = 1.0,
    max_slots: int | None = None,
) -> tuple[pd.Series, pd.Series]:
    if max_slots is not None and max_slots < 1:
        raise ValueError("max_slots must be >= 1")
    if initial_capital <= 0:
        raise ValueError("initial_capital must be > 0")

    taken = [trade for trade in trades if trade.passed_filter]
    if not taken:
        return (
            pd.Series(dtype=float, name="daily_return"),
            pd.Series(dtype=float, name="equity"),
        )

    spans = [
        (
            min(
                pd.Timestamp(trade.entry_date).normalize(),
                pd.Timestamp(trade.exit_date).normalize(),
            ),
            max(
                pd.Timestamp(trade.entry_date).normalize(),
                pd.Timestamp(trade.exit_date).normalize(),
            ),
            float(trade.return_pct) / 100.0,
        )
        for trade in taken
    ]
    min_day = min(lo for lo, _, _ in spans)
    max_day = max(hi for _, hi, _ in spans)

    base_days = pd.bdate_range(start=min_day, end=max_day)
    extra_days = pd.DatetimeIndex(
        [lo for lo, _, _ in spans] + [hi for _, hi, _ in spans]
    ).unique()
    calendar = pd.DatetimeIndex(
        base_days.union(extra_days).unique().sort_values().to_numpy()
    )

    entries_by_idx: dict[int, list[tuple[int, int, float]]] = {}
    for lo, hi, total_ret in spans:
        start_i = int(calendar.searchsorted(lo))
        end_i = int(calendar.searchsorted(hi))
        n_active = end_i - start_i + 1
        entries_by_idx.setdefault(start_i, []).append((end_i, n_active, total_ret))

    cash = 1.0
    open_positions: list[list[float | int]] = []
    equity_values = np.empty(len(calendar), dtype=float)
    daily_returns = np.empty(len(calendar), dtype=float)
    prev_equity = 1.0

    for day_i in range(len(calendar)):
        entering = entries_by_idx.get(day_i)
        if entering:
            k = len(entering)
            if max_slots is not None:
                free_slots = max(max_slots - len(open_positions), 0)
                if free_slots > 0 and cash > 0.0:
                    alloc = cash / max(free_slots, k)
                else:
                    alloc = 0.0
            else:
                if open_positions:
                    open_total = sum(float(pos[0]) for pos in open_positions)
                    total_now = cash + open_total
                    target_new_total = total_now * (k / (len(open_positions) + k))
                    if cash < target_new_total and open_total > 0.0:
                        need = target_new_total - cash
                        trim_frac = min(need / open_total, 1.0)
                        for pos in open_positions:
                            val = float(pos[0])
                            trimmed = val * trim_frac
                            pos[0] = val - trimmed
                            cash += trimmed
                    alloc = min(target_new_total, cash) / k
                else:
                    alloc = cash / k if cash > 0.0 else 0.0

            if alloc > 0.0:
                for end_i, n_active, total_ret in entering:
                    if 1.0 + total_ret > 0.0:
                        factor = (1.0 + total_ret) ** (1.0 / n_active)
                    else:
                        factor = 0.0
                    cash = max(cash - alloc, 0.0)
                    open_positions.append([alloc, factor, end_i])

        remaining: list[list[float | int]] = []
        open_value = 0.0
        for pos in open_positions:
            next_val = float(pos[0]) * float(pos[1])
            if int(pos[2]) == day_i:
                cash += next_val
            else:
                pos[0] = next_val
                open_value += next_val
                remaining.append(pos)
        open_positions = remaining

        total_equity = cash + open_value
        equity_values[day_i] = total_equity * float(initial_capital)
        daily_returns[day_i] = (
            total_equity / prev_equity - 1.0 if prev_equity > 0.0 else 0.0
        )
        prev_equity = total_equity

    return (
        pd.Series(daily_returns, index=calendar, dtype=float, name="daily_return"),
        pd.Series(equity_values, index=calendar, dtype=float, name="equity"),
    )


def event_daily_returns(
    trades: Sequence[EventTradeSummary],
    *,
    max_slots: int | None = None,
) -> pd.Series:
    daily, _ = _simulate_event_equity(trades, initial_capital=1.0, max_slots=max_slots)
    return daily


def build_event_equity_curve(
    trades: Sequence[EventTradeSummary],
    *,
    initial_capital: float = 1.0,
    max_slots: int | None = None,
) -> pd.Series:
    _, equity = _simulate_event_equity(
        trades, initial_capital=initial_capital, max_slots=max_slots
    )
    return equity


def _event_portfolio_metrics(
    taken: Sequence[EventTradeSummary],
) -> dict[str, float]:
    daily, equity = _simulate_event_equity(taken, initial_capital=1.0)
    if daily.empty:
        return {
            "portfolio_total_return_pct": 0.0,
            "portfolio_sharpe": 0.0,
            "portfolio_max_drawdown_pct": 0.0,
        }

    total_return_pct = (float(equity.iloc[-1]) - 1.0) * 100.0
    running_peak = np.maximum(1.0, equity.cummax())
    max_dd = float(((equity - running_peak) / running_peak).min())

    std = float(daily.std(ddof=0))
    if len(daily) > 1 and std > 1e-12:
        sharpe = float(daily.mean() / std * np.sqrt(TRADING_DAYS_PER_YEAR))
    else:
        sharpe = 0.0

    return {
        "portfolio_total_return_pct": round(total_return_pct, 4),
        "portfolio_sharpe": round(sharpe, 4),
        "portfolio_max_drawdown_pct": round(max_dd * 100.0, 4),
    }


def _aggregate_event_fees(trades: Sequence[EventTradeSummary]) -> dict[str, float]:
    if not trades:
        return {}
    first_details = getattr(trades[0], "details", None) or {}
    run_total = first_details.get("fees_paid_total")
    if isinstance(run_total, dict) and run_total:
        return {str(k): float(v) for k, v in run_total.items() if float(v) != 0.0}

    out: dict[str, float] = {}
    for trade in trades:
        if not trade.passed_filter:
            continue
        details = getattr(trade, "details", None) or {}
        fees = details.get("fees") or {}
        if not isinstance(fees, dict):
            continue
        for name, amount in fees.items():
            amt = float(amount)
            if amt > 0.0:
                out[str(name)] = out.get(str(name), 0.0) + amt
    return out


def compute_event_trade_summary(
    trades: Sequence[EventTradeSummary],
    strategy: str = "",
) -> dict[str, str | int | float]:
    if not trades:
        return {
            "total_events": 0,
            "trades_taken": 0,
            "strategy": strategy,
            "win_rate": 0.0,
            "avg_return_pct": 0.0,
            "median_return_pct": 0.0,
            "total_return_pct": 0.0,
            "max_winner_pct": 0.0,
            "max_loser_pct": 0.0,
            "profit_factor": 0.0,
            "avg_holding_days": 0.0,
            "sharpe_approx": 0.0,
            "portfolio_total_return_pct": 0.0,
            "portfolio_sharpe": 0.0,
            "portfolio_max_drawdown_pct": 0.0,
            "total_fees": 0.0,
        }

    taken = [trade for trade in trades if trade.passed_filter]
    fees_paid = _aggregate_event_fees(trades)
    fee_fields: dict[str, float] = {
        "total_fees": round(float(sum(fees_paid.values())), 6),
    }
    for name, amount in fees_paid.items():
        fee_fields[f"fee_{name}"] = round(float(amount), 6)

    if not taken:
        return {
            "total_events": len(trades),
            "trades_taken": 0,
            "strategy": strategy,
            "win_rate": 0.0,
            "avg_return_pct": 0.0,
            "median_return_pct": 0.0,
            "total_return_pct": 0.0,
            "max_winner_pct": 0.0,
            "max_loser_pct": 0.0,
            "profit_factor": 0.0,
            "avg_holding_days": 0.0,
            "sharpe_approx": 0.0,
            "portfolio_total_return_pct": 0.0,
            "portfolio_sharpe": 0.0,
            "portfolio_max_drawdown_pct": 0.0,
            **fee_fields,
        }

    returns = np.array([trade.return_pct for trade in taken])
    winners = returns[returns > 0]
    losers = returns[returns < 0]
    holding_days = [(trade.exit_date - trade.entry_date).days for trade in taken]
    average_holding = float(np.mean(holding_days)) if holding_days else 0.0
    gross_profit = float(winners.sum()) if len(winners) > 0 else 0.0
    gross_loss = abs(float(losers.sum())) if len(losers) > 0 else 0.0
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else float("inf")
    portfolio_fields = _event_portfolio_metrics(taken)

    return {
        "total_events": len(trades),
        "trades_taken": len(taken),
        "strategy": strategy,
        "win_rate": positive_return_rate_pct(returns),
        "avg_return_pct": round(float(returns.mean()), 4),
        "median_return_pct": round(float(np.median(returns)), 4),
        "total_return_pct": round(float(returns.sum()), 4),
        "max_winner_pct": round(float(returns.max()), 4),
        "max_loser_pct": round(float(returns.min()), 4),
        "profit_factor": round(profit_factor, 4),
        "avg_holding_days": round(average_holding, 2),
        "sharpe_approx": trade_return_sharpe_by_holding_period(
            returns, average_holding
        ),
        **portfolio_fields,
        **fee_fields,
    }


__all__ = [
    "CALENDAR_DAYS_PER_YEAR",
    "EventTradeSummary",
    "ExitReason",
    "TRADING_DAYS_PER_YEAR",
    "Trade",
    "TradeTime",
    "build_event_equity_curve",
    "compute_event_trade_summary",
    "event_daily_returns",
    "positive_return_rate_pct",
    "trade_return_sharpe_by_holding_period",
]
