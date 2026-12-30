from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from screener.backtester.core import (
    PendingEntryOrder,
    _make_slot_state,
    _RunCaches,
    _SlotState,
)
from screener.backtester.costs import cost_model_from_config
from screener.backtester.day_loop import (
    DayLoop,
    _locate_bar_or_last_prior,
    missing_sessions_elapsed,
)
from screener.backtester.fills import (
    FillModel,
    _resolve_entry_fill,
    is_limit_opening_fill,
)
from screener.backtester.models import BacktestConfig
from screener.backtester.portfolio import Portfolio
from screener.backtester.sizing import (
    entry_budget_for,
    entry_opens_no_shares,
    marked_portfolio_equity,
    sizing_needs_marked_equity,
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
    calendar_sessions: pd.DatetimeIndex | None = None,
) -> list[PendingEntryOrder]:
    if at_close != (cfg.entry_order_type == "moc"):
        return []
    if at_close and is_final_bar:
        return []
    opening_fillable: list[tuple[int, PendingEntryOrder, int]] = []
    intraday_fillable: list[tuple[int, PendingEntryOrder, int]] = []
    for slot_id, order in list(pending_orders.items()):
        bars = bars_by_ticker[order.ticker]
        if day <= pd.Timestamp(order.signal_date):
            continue
        if cfg.execution_evidence is not None:
            restriction = cfg.execution_evidence.entry_restriction(
                order.ticker, day, cfg.market, cfg.interval
            )
            if restriction:
                del pending_orders[slot_id]
                warnings.append(f"{order.ticker}: rejected entry {restriction}")
                continue
        frame_cache = caches.frame(order.ticker, bars)
        exact_idx, last_prior_idx = _locate_bar_or_last_prior(bars, day, frame_cache)
        if exact_idx is None:
            last_ts = (
                pd.Timestamp(bars.index[last_prior_idx])
                if last_prior_idx is not None
                else pd.Timestamp(order.signal_date)
            )
            if missing_sessions_elapsed(last_ts, day, calendar_sessions):
                del pending_orders[slot_id]
            continue
        entry_idx = exact_idx
        if entry_idx <= order.signal_idx:
            continue
        if (
            cfg.entry_order_type == "limit"
            and cfg.entry_limit_ttl_bars is not None
            and entry_idx - order.signal_idx > cfg.entry_limit_ttl_bars
        ):
            del pending_orders[slot_id]
            continue
        index, reference, warn = _resolve_entry_fill(
            bars, order.signal_idx, cfg, frame_cache, entry_idx
        )
        if index is not None and reference is not None and 0 < reference < float("inf"):
            if cfg.entry_order_type == "limit" and not is_limit_opening_fill(
                bars, order.signal_idx, entry_idx, cfg, frame_cache
            ):
                intraday_fillable.append((slot_id, order, entry_idx))
            else:
                opening_fillable.append((slot_id, order, entry_idx))
        elif index is not None or cfg.entry_order_type != "limit":
            if warn and index is None:
                warnings.append(f"{order.ticker}: {warn}")
            del pending_orders[slot_id]
        elif (
            cfg.entry_limit_ttl_bars is not None
            and entry_idx - order.signal_idx >= cfg.entry_limit_ttl_bars
        ):
            del pending_orders[slot_id]
    if not opening_fillable and not intraday_fillable:
        return []
    needs_marked = sizing_needs_marked_equity(cfg.sizing_rule, portfolio.compounding)
    allow_growth = cfg.sizing_rule != "equal_slot"
    current_equity = (
        marked_portfolio_equity(portfolio, bars_by_ticker, day, inclusive=at_close)
        if needs_marked
        else None
    )
    filled: list[PendingEntryOrder] = []
    for batch in (opening_fillable, intraday_fillable):
        for offset, (slot_id, order, entry_idx) in enumerate(batch):
            bars = bars_by_ticker[order.ticker]
            sizing_idx = max(order.signal_idx, entry_idx - 1)
            budget = entry_budget_for(
                cfg,
                portfolio,
                bars,
                sizing_idx,
                current_equity=current_equity,
                free_slots=len(batch) - offset,
                series_cache=caches.frame(order.ticker, bars).sizing_series,
                warnings=warnings,
                ticker=order.ticker,
            )
            if budget <= 0.0:
                del pending_orders[slot_id]
                continue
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
                allow_slot_growth=allow_growth,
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
        "membership_issue",
        "risk_free_rate",
        "evaluation_end",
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
        "stop_reentry_cooldown",
        "stop_reentry_block_entries",
        "stop_reentry_require_recovery",
        "exit_expr_min_loss",
        "slippage_bps",
        "commission_bps",
        "slippage_model",
        "cost_model",
        "spread_proxy",
        "gap_fills",
        "entry_order_type",
        "entry_limit_bps",
        "entry_limit_ttl_bars",
        "limit_fill_mode",
        "max_volume_participation",
        "block_circuit_lock_buys",
        "execution_evidence",
        "block_circuit_lock_sells",
        "max_exit_volume_participation",
        "missing_quote_policy",
        "delisting_haircut",
        "sizing_rule",
        "compounding",
        "sizing_risk_pct",
        "sizing_position_pct",
        "max_position_pct",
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


def open_book(cfg: BacktestConfig, *, warnings: list[str] | None = None) -> Book:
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
            warnings=warnings,
        ),
    )
