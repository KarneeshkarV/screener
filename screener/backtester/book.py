from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from screener.backtester.core import (
    PendingEntryOrder,
    _make_slot_state,
    _RunCaches,
    _SlotState,
)
from screener.backtester.costs import cost_model_from_config
from screener.backtester.day_loop import DayLoop
from screener.backtester.fills import FillModel, _resolve_entry_fill
from screener.backtester.models import BacktestConfig
from screener.backtester.portfolio import Portfolio
from screener.backtester.sizing import (
    entry_budget_for,
    entry_opens_no_shares,
    marked_portfolio_equity,
    sizing_allows_slot_growth,
)


def fill_pending_entries(
    *,
    day: pd.Timestamp,
    at_close: bool,
    pending_orders: dict[int, PendingEntryOrder],
    bars_by_ticker: dict[str, pd.DataFrame],
    cfg: BacktestConfig,
    portfolio: Portfolio,
    slot_states: dict[int, _SlotState | None],
    slot_bars: dict[int, pd.DataFrame],
    fill_model: FillModel,
    caches: _RunCaches,
    exit_ast,
    warnings: list[str],
    is_final_bar: bool = False,
) -> list[PendingEntryOrder]:
    if at_close != (cfg.entry_order_type == "moc"):
        return []
    if at_close and is_final_bar:
        return []
    fillable: list[tuple[int, PendingEntryOrder, int]] = []
    for slot_id, order in list(pending_orders.items()):
        bars = bars_by_ticker[order.ticker]
        if day > bars.index[-1] or (at_close and day >= bars.index[-1]):
            del pending_orders[slot_id]
            continue
        frame_cache = caches.frame(order.ticker, bars)
        index_i8 = frame_cache.index_i8
        if index_i8 is not None:
            pos = int(np.searchsorted(index_i8, day.value))
            entry_idx = (
                pos if pos < index_i8.size and index_i8[pos] == day.value else -1
            )
        else:
            entry_idx = int(bars.index.get_indexer(pd.DatetimeIndex([day]))[0])
        if day <= pd.Timestamp(order.signal_date) or entry_idx <= order.signal_idx:
            continue
        index, reference, _warn = _resolve_entry_fill(
            bars, order.signal_idx, cfg, frame_cache, entry_idx
        )
        if index is not None and reference is not None and 0 < reference < float("inf"):
            fillable.append((slot_id, order, entry_idx))
        elif index is not None or cfg.entry_order_type != "limit":
            del pending_orders[slot_id]
    if not fillable:
        return []
    grows_slots = sizing_allows_slot_growth(cfg.sizing_rule)
    current_equity = (
        marked_portfolio_equity(portfolio, bars_by_ticker, day, inclusive=at_close)
        if grows_slots
        else None
    )
    filled: list[PendingEntryOrder] = []
    for offset, (slot_id, order, entry_idx) in enumerate(fillable):
        bars = bars_by_ticker[order.ticker]
        budget = entry_budget_for(
            cfg,
            portfolio,
            bars,
            order.signal_idx,
            current_equity=current_equity,
            free_slots=len(fillable) - offset,
            series_cache=caches.frame(order.ticker, bars).sizing_series,
        )
        state, warn = _make_slot_state(
            order.ticker,
            bars,
            order.signal_idx,
            cfg,
            exit_ast,
            order.rank,
            fill_model,
            caches=caches,
            entry_budget=budget,
            limit_bar_idx=entry_idx,
        )
        if state is None or entry_opens_no_shares(budget, state.entry_shares):
            if warn:
                warnings.append(f"{order.ticker}: {warn}")
            del pending_orders[slot_id]
            continue
        portfolio.assign(order.ticker, order.rank, order.signal_date)
        position = portfolio.open(
            order.ticker,
            state.entry_date,
            state.entry_fill,
            budget=budget,
            shares=state.entry_shares,
            allow_slot_growth=grows_slots,
            share_scale=state.nominal_ratio,
        )
        if position.shares <= 0:
            raise RuntimeError("Pending entry fill created an empty position")
        slot_states[slot_id] = state
        slot_bars[slot_id] = bars
        del pending_orders[slot_id]
        filled.append(order)
    return filled


BOOK_CONFIG_FIELDS = frozenset(
    {
        "market",
        "interval",
        "price_adjustment",
        "top",
        "initial_capital",
        "risk_free_rate",
        "reserve_multiple",
        "reinvest",
        "allow_reentry",
        "max_reentries",
        "max_concurrent_per_ticker",
        "hold",
        "stop_loss",
        "take_profit",
        "trailing_stop",
        "partial_exits",
        "intraday_only",
        "rank_exit_every",
        "rank_universe_size",
        "slippage_bps",
        "commission_bps",
        "slippage_model",
        "cost_model",
        "spread_proxy",
        "gap_fills",
        "entry_order_type",
        "entry_limit_bps",
        "sizing_rule",
        "compounding",
        "sizing_risk_pct",
        "sizing_position_pct",
        "sizing_atr_window",
        "sizing_atr_multiple",
        "sizing_vol_window",
    }
)


@dataclass(frozen=True)
class Book:
    portfolio: Portfolio
    slot_states: dict[int, _SlotState | None]
    slot_bars: dict[int, pd.DataFrame]
    selection_rows: list[dict]
    fill_model: FillModel
    day_loop: DayLoop


def open_book(cfg: BacktestConfig) -> Book:
    portfolio = Portfolio(
        cfg.initial_capital,
        max(cfg.top, 1),
        cost_model=cost_model_from_config(cfg),
        compounding=cfg.compounding,
        whole_shares=cfg.market.lower() == "india",
    )
    slot_states: dict[int, _SlotState | None] = {
        slot_id: None for slot_id in range(max(cfg.top, 1))
    }
    slot_bars: dict[int, pd.DataFrame] = {}
    fill_model = FillModel(cfg, cost_model=portfolio.cost_model)
    return Book(
        portfolio=portfolio,
        slot_states=slot_states,
        slot_bars=slot_bars,
        selection_rows=[],
        fill_model=fill_model,
        day_loop=DayLoop(
            portfolio=portfolio,
            cfg=cfg,
            slot_states=slot_states,
            slot_bars=slot_bars,
            fill_model=fill_model,
        ),
    )
