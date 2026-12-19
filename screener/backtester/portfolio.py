from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Mapping
from datetime import date, datetime
from math import floor, ulp
from typing import Any, Union, cast

import numpy as np
import pandas as pd

from screener.backtester.costs import CostModel, FlatCommission, Side, bps_fraction
from screener.backtester.models import Position, Trade, UnresolvedHolding
from screener.ledger import ExitReason

_Stamp = Union[date, datetime]


def affordable_buy_shares(
    cost_model: CostModel,
    price: float,
    budget: float,
    *,
    maximum_shares: float | None = None,
    whole_shares: bool = False,
) -> float:
    if not np.isfinite(price) or price <= 0 or not np.isfinite(budget) or budget <= 0:
        return 0.0
    upper = budget / price
    if maximum_shares is not None:
        if not np.isfinite(maximum_shares) or maximum_shares <= 0:
            return 0.0
        upper = min(upper, maximum_shares)
    if whole_shares:
        upper = float(floor(upper))
    breakdown_fn = getattr(cost_model, "side_cost_breakdown", None)

    def buy_cost(shares: float) -> float:
        if shares <= 0:
            return 0.0
        notional = shares * price
        fees = (
            sum(
                max(float(amount), 0.0)
                for amount in breakdown_fn("buy", notional, shares).values()
            )
            if callable(breakdown_fn)
            else notional
            * max(float(cost_model.side_cost_fraction("buy", notional)), 0.0)
        )
        return notional + fees

    if buy_cost(upper) <= budget:
        return upper
    if isinstance(cost_model, FlatCommission):
        shares = budget / (price * (1.0 + max(bps_fraction(cost_model.bps), 0.0)))
        shares = min(float(floor(shares)) if whole_shares else shares, upper)

        def step(value: float, direction: float) -> float:
            if whole_shares:
                return value + direction
            return float(np.nextafter(value, direction * np.inf))

        while shares > 0 and buy_cost(shares) > budget:
            shares = step(shares, -1.0)
        while (bigger := step(shares, 1.0)) <= upper and buy_cost(bigger) <= budget:
            shares = bigger
        return max(shares, 0.0)
    lower = 0.0
    for _ in range(64):
        middle = (lower + upper) / 2.0
        if middle == lower or middle == upper:
            break
        if buy_cost(middle) <= budget:
            lower = middle
        else:
            upper = middle
    return float(floor(lower)) if whole_shares else lower


class Portfolio:
    def __init__(
        self,
        initial_capital: float,
        slot_count: int,
        cost_model: CostModel | None = None,
        *,
        compounding: bool = True,
        whole_shares: bool = False,
    ) -> None:
        if slot_count <= 0:
            raise ValueError("slot_count must be > 0")
        self.initial_capital = float(initial_capital)
        self.slot_count = slot_count
        self.compounding = compounding
        self.whole_shares = whole_shares
        self.slot_capital = self.initial_capital / slot_count
        self.cost_model = cost_model or FlatCommission()
        self.fees_paid: dict[str, float] = {}
        self._cash = self.initial_capital
        self._basis = 0.0
        self._open: dict[tuple[str, int], Position] = {}
        self._open_seq: dict[str, int] = {}
        self._open_fifo: dict[str, deque[tuple[str, int]]] = {}
        self._closed: list[Trade] = []
        self._ranks: dict[str, int] = {}
        self._signal_dates: dict[str, _Stamp] = {}
        self.unresolved_reasons: dict[str, str] = {}

    def assign(self, ticker: str, rank: int, signal_date: _Stamp) -> None:
        self._ranks[ticker] = rank
        self._signal_dates[ticker] = signal_date

    def realized_equity(self) -> float:
        return max(self._cash, 0.0) + self._basis

    def current_slot_capital(self) -> float:
        if not self.compounding:
            return self.slot_capital
        return max(self.realized_equity(), 0.0) / self.slot_count

    def entry_budget(self) -> float:
        return min(self.current_slot_capital(), max(self._cash, 0.0))

    def marked_equity(
        self,
        mark_prices: Mapping[str, float],
        *,
        as_of: _Stamp | None = None,
    ) -> float:
        equity = self._cash
        as_of_ts = pd.Timestamp(as_of) if as_of is not None else None
        for (ticker, _), position in self._open.items():
            if as_of_ts is not None and pd.Timestamp(position.entry_date) > as_of_ts:
                equity += position.slot_capital
                continue
            mark = float(mark_prices.get(ticker, position.entry_fill))
            if not np.isfinite(mark) or mark <= 0.0:
                mark = position.entry_fill
            equity += position.shares * mark
        return float(equity)

    def _charge_fees(
        self,
        side: Side,
        notional: float,
        shares: float | None = None,
    ) -> float:
        breakdown_fn = getattr(self.cost_model, "side_cost_breakdown", None)
        if callable(breakdown_fn):
            breakdown = breakdown_fn(side, notional, shares)
        else:
            frac = float(self.cost_model.side_cost_fraction(side, notional))
            frac = max(frac, 0.0)
            breakdown = {"commission": notional * frac}
        total = 0.0
        for name, amount in breakdown.items():
            amt = float(amount)
            if amt <= 0.0:
                continue
            self.fees_paid[name] = self.fees_paid.get(name, 0.0) + amt
            total += amt
        return total

    @property
    def total_fees_paid(self) -> float:
        return float(sum(self.fees_paid.values()))

    def _active_keys(self, ticker: str) -> list[tuple[str, int]]:
        fifo = self._open_fifo.get(ticker)
        return list(fifo) if fifo else []

    def _oldest_key(self, ticker: str) -> tuple[str, int] | None:
        fifo = self._open_fifo.get(ticker)
        if not fifo:
            return None
        return fifo[0]

    def open(
        self,
        ticker: str,
        entry_date: _Stamp,
        entry_price: float,
        *,
        raise_if_exists: bool = True,
        budget: float | None = None,
        shares: float | None = None,
        allow_slot_growth: bool = False,
        share_scale: float = 1.0,
    ) -> Position:
        if raise_if_exists and self._active_keys(ticker):
            raise ValueError(f"Position already open for {ticker}")
        cap = max(self._cash, 0.0) if allow_slot_growth else self.entry_budget()
        budget = cap if budget is None else min(max(float(budget), 0.0), cap)
        scale = (
            float(share_scale) if np.isfinite(share_scale) and share_scale > 0 else 1.0
        )
        if self.whole_shares and scale != 1.0:
            max_nominal = (
                None if shares is None else float(floor(shares / scale + 1e-9))
            )
            nominal_shares = affordable_buy_shares(
                self.cost_model,
                entry_price * scale,
                budget,
                maximum_shares=max_nominal,
                whole_shares=True,
            )
            shares = affordable_buy_shares(
                self.cost_model,
                entry_price,
                budget,
                maximum_shares=nominal_shares * scale,
                whole_shares=False,
            )
            if nominal_shares < 1.0:
                shares = 0.0
        else:
            shares = affordable_buy_shares(
                self.cost_model,
                entry_price,
                budget,
                maximum_shares=shares,
                whole_shares=self.whole_shares,
            )
        notional = shares * entry_price
        commission = self._charge_fees("buy", notional, shares)
        entry_cost = notional + commission
        self._cash -= entry_cost
        position = Position(
            ticker=ticker,
            entry_date=entry_date,
            entry_fill=entry_price,
            shares=shares,
            slot_capital=entry_cost,
            peak_price=entry_price,
            share_scale=scale,
        )
        self._basis += notional
        seq = self._open_seq.get(ticker, 0) + 1
        self._open_seq[ticker] = seq
        key = (ticker, seq)
        self._open[key] = position
        fifo = self._open_fifo.get(ticker)
        if fifo is None:
            self._open_fifo[ticker] = deque([key])
        else:
            fifo.append(key)
        return position

    def update_peak(self, ticker: str, high: float) -> None:
        key = self._oldest_key(ticker)
        if key is None:
            return
        pos = self._open[key]
        pos.peak_price = max(pos.peak_price, high)

    def credit_dividends(self, ticker: str, cash_per_share: float) -> float:
        if not np.isfinite(cash_per_share) or cash_per_share <= 0:
            return 0.0
        total = 0.0
        for key, pos in self._open.items():
            if key[0] != ticker or pos.shares <= 0:
                continue
            credit = pos.shares * cash_per_share
            self._cash += credit
            pos.dividend_income += credit
            total += credit
        return total

    def close(
        self,
        ticker: str,
        exit_date: _Stamp,
        exit_price: float,
        reason: ExitReason,
    ) -> Trade:
        key = self._oldest_key(ticker)
        if key is None:
            raise KeyError(f"No open position for {ticker}")
        position = self._open.pop(key)
        self._basis -= position.shares * position.entry_fill
        fifo = self._open_fifo[ticker]
        fifo.popleft()
        if not fifo:
            del self._open_fifo[ticker]
            self.unresolved_reasons.pop(ticker, None)
        proceeds = position.shares * exit_price
        commission = (
            0.0
            if reason == "settlement"
            else self._charge_fees("sell", proceeds, position.shares)
        )
        exit_value = proceeds - commission
        self._cash += exit_value
        entry_cost = position.slot_capital
        pnl = exit_value - entry_cost + position.dividend_income
        return_pct = pnl / entry_cost if entry_cost else 0.0
        trade = Trade(
            ticker=ticker,
            rank=self._ranks.get(ticker, 0),
            signal_date=self._signal_dates.get(ticker, position.entry_date),
            entry_date=position.entry_date,
            entry_price=position.entry_fill,
            exit_date=exit_date,
            exit_price=exit_price,
            exit_reason=reason,
            shares=position.shares,
            entry_cost=entry_cost,
            exit_value=exit_value,
            pnl=pnl,
            return_pct=return_pct,
            dividend_income=position.dividend_income,
            open_seq=key[1],
        )
        self._closed.append(trade)
        return trade

    def partial_exit_shares(
        self, shares: float, fraction: float, *, share_scale: float = 1.0
    ) -> float:
        quantity = shares * fraction
        if not self.whole_shares:
            return quantity
        scale = (
            float(share_scale) if np.isfinite(share_scale) and share_scale > 0 else 1.0
        )
        if scale != 1.0:
            return float(floor((shares / scale) * fraction + 1e-9)) * scale
        return float(floor(quantity + 8.0 * ulp(quantity))) if quantity > 0.0 else 0.0

    def partial_close(
        self,
        ticker: str,
        exit_date: _Stamp,
        exit_price: float,
        reason: ExitReason,
        fraction: float,
        *,
        share_scale: float | None = None,
    ) -> Trade:
        if not 0.0 < fraction <= 1.0:
            raise ValueError(f"fraction must be in (0, 1]; got {fraction}")
        if fraction >= 1.0:
            return self.close(
                ticker,
                exit_date,
                exit_price,
                reason,
            )
        key = self._oldest_key(ticker)
        if key is None:
            raise KeyError(f"No open position for {ticker}")
        position = self._open[key]
        effective_scale = (
            float(share_scale)
            if share_scale is not None
            and np.isfinite(share_scale)
            and share_scale > 0.0
            else position.share_scale
        )
        close_shares = self.partial_exit_shares(
            position.shares, fraction, share_scale=effective_scale
        )
        if close_shares <= 0:
            raise ValueError("partial exit is smaller than one whole share")
        if close_shares >= position.shares:
            return self.close(
                ticker,
                exit_date,
                exit_price,
                reason,
            )
        fraction = close_shares / position.shares
        remaining_shares = position.shares - close_shares
        pro_rata_cost = position.slot_capital * fraction
        remaining_cost = position.slot_capital - pro_rata_cost
        pro_rata_div = position.dividend_income * fraction
        remaining_div = position.dividend_income - pro_rata_div
        proceeds = close_shares * exit_price
        commission = self._charge_fees("sell", proceeds, close_shares)
        exit_value = proceeds - commission
        self._cash += exit_value
        pnl = exit_value - pro_rata_cost + pro_rata_div
        return_pct = pnl / pro_rata_cost if pro_rata_cost else 0.0
        trade = Trade(
            ticker=ticker,
            rank=self._ranks.get(ticker, 0),
            signal_date=self._signal_dates.get(ticker, position.entry_date),
            entry_date=position.entry_date,
            entry_price=position.entry_fill,
            exit_date=exit_date,
            exit_price=exit_price,
            exit_reason=reason,
            shares=close_shares,
            entry_cost=pro_rata_cost,
            exit_value=exit_value,
            pnl=pnl,
            return_pct=return_pct,
            dividend_income=pro_rata_div,
            open_seq=key[1],
        )
        self._closed.append(trade)
        self._basis -= close_shares * position.entry_fill
        position.shares = remaining_shares
        position.slot_capital = remaining_cost
        position.dividend_income = remaining_div
        position.share_scale = effective_scale
        return trade

    def open_tickers(self) -> list[str]:
        return list({k[0] for k in self._open})

    def get_position(self, ticker: str) -> Position | None:
        key = self._oldest_key(ticker)
        return self._open.get(key) if key is not None else None

    def closed_trades(self) -> list[Trade]:
        return list(self._closed)

    def unresolved_holdings(
        self,
        calendar: pd.DatetimeIndex,
        price_panel: Mapping[str, pd.DataFrame],
        warnings: list[str],
        comparison_issues: list[str],
    ) -> tuple[UnresolvedHolding, ...]:
        if not self._open:
            return ()
        sessions = calendar.normalize().unique()
        pending = []
        for (ticker, seq), position in self._open.items():
            frame = price_panel[ticker]
            marks = frame.loc[
                pd.Timestamp(position.entry_date) : calendar[-1], "close"
            ].dropna()
            last = (
                pd.Timestamp(marks.index[-1])
                if len(marks)
                else pd.Timestamp(position.entry_date)
            )
            price = float(marks.iloc[-1]) if len(marks) else position.entry_fill
            pending.append(
                UnresolvedHolding(
                    ticker=ticker,
                    open_seq=seq,
                    entry_date=position.entry_date,
                    entry_price=position.entry_fill,
                    entry_cost=position.slot_capital,
                    shares=position.shares,
                    dividend_income=position.dividend_income,
                    mark_date=last.date()
                    if not isinstance(position.entry_date, datetime)
                    else last.to_pydatetime(),
                    mark_price=price,
                    stale_sessions=len(sessions)
                    - int(sessions.searchsorted(last.normalize(), side="right")),
                    reason=self.unresolved_reasons.get(
                        ticker,
                        "missing quote" if last < calendar[-1] else "untradable bar",
                    ),
                )
            )
        comparison_issues.append("unresolved holdings at the end of the run")
        for lot in pending:
            warnings.append(
                f"{lot.ticker}: unresolved at run end ({lot.reason}), "
                f"{lot.shares:g} shares marked at {lot.mark_price:g} on {lot.mark_date} "
                f"({lot.stale_sessions} stale sessions). No cash released. Risk estimates unavailable."
            )
        return tuple(pending)

    def cash(self) -> float:
        return self._cash


def build_portfolio_curve(
    calendar: pd.DatetimeIndex,
    trades: Iterable[Trade],
    price_panel: dict[str, pd.DataFrame],
    initial_capital: float,
    price_adjustment: str = "full",
    *,
    unresolved: tuple[UnresolvedHolding, ...] = (),
) -> pd.DataFrame:
    credit_dividends = price_adjustment != "full"
    lots: list[Trade | UnresolvedHolding] = [*trades, *unresolved]
    events: list[tuple[pd.Timestamp, int, int, float]] = []
    for seq, t in enumerate(lots):
        events.append((pd.Timestamp(t.entry_date), 1, seq, -t.entry_cost))
        if not isinstance(t, UnresolvedHolding):
            events.append((pd.Timestamp(t.exit_date), 0, seq, t.exit_value))
    events.sort(key=lambda e: (e[0], e[1], e[2]))

    dividend_cash_by_day: dict[pd.Timestamp, float] = {}
    if credit_dividends:
        dividend_series_by_ticker: dict[str, pd.Series] = {}
        for t in lots:
            series = dividend_series_by_ticker.get(t.ticker)
            if series is None:
                frame = price_panel.get(t.ticker)
                if frame is None or frame.empty or "dividend" not in frame.columns:
                    continue
                dividends = frame["dividend"]
                series = dividends.loc[np.isfinite(dividends) & (dividends > 0)]
                dividend_series_by_ticker[t.ticker] = series
            entry_ts = pd.Timestamp(t.entry_date)
            exit_ts = (
                calendar[-1]
                if isinstance(t, UnresolvedHolding)
                else pd.Timestamp(t.exit_date)
            )
            if series.index.is_monotonic_increasing:
                left = int(series.index.searchsorted(entry_ts, side="right"))
                right = int(series.index.searchsorted(exit_ts, side="right"))
                window = series.iloc[left:right]
            else:
                window = series.loc[
                    (series.index > entry_ts) & (series.index <= exit_ts)
                ]
            for ex_day, div in window.items():
                div = float(cast(Any, div))
                if not np.isfinite(div) or div <= 0:
                    continue
                ex_ts = pd.Timestamp(cast(Any, ex_day))
                dividend_cash_by_day[ex_ts] = (
                    dividend_cash_by_day.get(ex_ts, 0.0) + t.shares * div
                )

    aligned_close: dict[str, np.ndarray] = {}
    mtm = np.zeros(len(calendar), dtype=float)
    for _seq, trade in sorted(
        enumerate(lots), key=lambda item: (pd.Timestamp(item[1].entry_date), item[0])
    ):
        arr = aligned_close.get(trade.ticker)
        if arr is None:
            frame = price_panel.get(trade.ticker)
            valid = (
                frame["close"].dropna()
                if frame is not None and not frame.empty
                else None
            )
            if valid is None or valid.empty:
                arr = np.full(len(calendar), np.nan)
            else:
                valid_index = valid.index
                positions = valid_index.searchsorted(calendar, side="right") - 1
                arr = np.full(len(calendar), np.nan)
                has_value = positions >= 0
                if has_value.any():
                    values = valid.to_numpy(dtype=float)
                    arr[has_value] = values[positions[has_value]]
            aligned_close[trade.ticker] = arr
        entry_ts = pd.Timestamp(trade.entry_date)
        lo = int(calendar.searchsorted(entry_ts, side="left"))
        hi = (
            len(calendar)
            if isinstance(trade, UnresolvedHolding)
            else int(calendar.searchsorted(pd.Timestamp(trade.exit_date), side="left"))
        )
        if lo >= hi:
            continue
        prices = arr[lo:hi]
        if np.isnan(prices).any():
            prices = np.where(np.isnan(prices), trade.entry_price, prices)
        mtm[lo:hi] += trade.shares * prices

    cash = float(initial_capital)
    values = np.empty(len(calendar), dtype=float)
    ev_idx = 0
    dividend_events = sorted(dividend_cash_by_day.items())
    dividend_idx = 0

    for day_idx, day in enumerate(calendar):
        while ev_idx < len(events) and events[ev_idx][0] <= day:
            cash += events[ev_idx][3]
            ev_idx += 1

        while (
            dividend_idx < len(dividend_events)
            and dividend_events[dividend_idx][0] <= day
        ):
            cash += dividend_events[dividend_idx][1]
            dividend_idx += 1

        values[day_idx] = cash + mtm[day_idx]
    return pd.DataFrame(
        {"equity": values, "holdings_value": mtm, "cash": values - mtm}, index=calendar
    )


def build_equity_curve(
    calendar: pd.DatetimeIndex,
    trades: Iterable[Trade],
    price_panel: dict[str, pd.DataFrame],
    initial_capital: float,
    price_adjustment: str = "full",
) -> pd.Series:
    curve = build_portfolio_curve(
        calendar, trades, price_panel, initial_capital, price_adjustment
    )
    return curve["equity"].rename(None)
