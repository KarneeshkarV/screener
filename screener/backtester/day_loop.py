from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol

import numpy as np
import pandas as pd

from screener.backtester.core import (
    _bar_label,
    _check_exit_at_bar,
    _exit_expr_due,
    _fire_partial_exits_at_bar,
    _maybe_credit_dividends,
    _SlotState,
    refresh_exit_liquidity,
)
from screener.backtester.fills import FillModel, is_zero_volume_bar
from screener.backtester.models import BacktestConfig
from screener.backtester.portfolio import Portfolio
from screener.ledger import ExitReason


@dataclass(frozen=True)
class FreedSlot:
    slot_id: int
    state: _SlotState


_DELISTING_MIN_MISSING_SESSIONS = 3
_DELISTING_MIN_CALENDAR_GAP = pd.Timedelta(days=5)


def _session_day(ts: pd.Timestamp) -> pd.Timestamp:
    stamp = pd.Timestamp(ts)
    if stamp.tzinfo is not None:
        stamp = stamp.tz_localize(None)
    return stamp.normalize()


def _close_slot_at_day(
    *,
    slot_id: int,
    state: _SlotState,
    bars: pd.DataFrame,
    day: pd.Timestamp,
    cfg: BacktestConfig,
    portfolio: Portfolio,
    slot_states: dict[int, _SlotState | None],
    fill_model: FillModel,
    warnings: list[str] | None = None,
    calendar_sessions: pd.DatetimeIndex | None = None,
) -> bool:
    frame_cache = state.frame_cache
    if frame_cache is not None and frame_cache.index_i8 is not None:
        index_i8 = frame_cache.index_i8
        pos = int(np.searchsorted(index_i8, day.value))
        if pos >= index_i8.size:
            return _close_ended_slot(
                slot_id=slot_id,
                state=state,
                bars=bars,
                day=day,
                cfg=cfg,
                portfolio=portfolio,
                slot_states=slot_states,
                fill_model=fill_model,
                warnings=warnings,
                calendar_sessions=calendar_sessions,
            )
        if index_i8[pos] != day.value:
            return False
        i: int = pos
    else:
        if day not in bars.index:
            if _history_ended(bars, day):
                return _close_ended_slot(
                    slot_id=slot_id,
                    state=state,
                    bars=bars,
                    day=day,
                    cfg=cfg,
                    portfolio=portfolio,
                    slot_states=slot_states,
                    fill_model=fill_model,
                    warnings=warnings,
                    calendar_sessions=calendar_sessions,
                )
            return False
        loc = bars.index.get_loc(day)
        if isinstance(loc, slice) or not isinstance(loc, int):
            return False
        i = loc
    if i < state.entry_idx:
        return False
    entry_bar = i == state.entry_idx
    if entry_bar and cfg.entry_order_type == "moc":
        return False
    if not entry_bar:
        _maybe_credit_dividends(portfolio, state, bars, i, cfg)
    if is_zero_volume_bar(bars, i, frame_cache):
        if _exit_expr_due(state, i):
            state.exit_expr_pending = True
        return False
    refresh_exit_liquidity(state, bars, i, cfg, fill_model)
    position = portfolio.get_position(state.ticker)
    if position is None:
        slot_states[slot_id] = None
        return True
    targets_allowed = not entry_bar or state.entry_at_open
    labels = state.session_labels
    session_overdue = labels is not None and labels[i] != labels[state.entry_idx]
    if (
        targets_allowed
        and cfg.gap_fills
        and not session_overdue
        and not _exit_expr_due(state, i)
    ):
        _fire_partial_exits_at_bar(
            state, bars, i, cfg, portfolio, fill_model, at_open=True
        )
        position = portfolio.get_position(state.ticker)
        if position is None:
            slot_states[slot_id] = None
            return True
    exit_ = _check_exit_at_bar(
        state,
        bars,
        i,
        cfg,
        fill_model,
        shares=position.shares,
        exit_phase="protection",
        targets_allowed=targets_allowed,
    )
    if exit_ is None:
        if targets_allowed:
            _fire_partial_exits_at_bar(state, bars, i, cfg, portfolio, fill_model)
        position = portfolio.get_position(state.ticker)
        if position is None:
            slot_states[slot_id] = None
            return True
        exit_ = _check_exit_at_bar(
            state,
            bars,
            i,
            cfg,
            fill_model,
            shares=position.shares,
            exit_phase="remaining",
            targets_allowed=targets_allowed,
        )
    if exit_ is None:
        return False
    fill, reason = exit_
    portfolio.close(
        ticker=state.ticker,
        exit_date=_bar_label(day, cfg),
        exit_price=fill,
        reason=reason,
    )
    slot_states[slot_id] = None
    return True


def _history_ended(bars: pd.DataFrame, day: pd.Timestamp) -> bool:
    if bars.empty or not bars.index.is_monotonic_increasing:
        return False
    try:
        return bool(day > bars.index[-1])
    except TypeError:
        return False


def _close_at_last_bar(
    *,
    state: _SlotState,
    bars: pd.DataFrame,
    last_idx: int,
    cfg: BacktestConfig,
    portfolio: Portfolio,
    fill_model: FillModel,
    reason: ExitReason = "eod",
    exit_day: pd.Timestamp | None = None,
    haircut: float = 0.0,
) -> None:
    refresh_exit_liquidity(state, bars, last_idx, cfg, fill_model)
    close_price = float(bars["close"].iloc[last_idx]) * (1.0 - haircut)
    fill = fill_model.exit_price(
        reason=reason,
        close=close_price,
        shares=(
            position.shares
            if (position := portfolio.get_position(state.ticker)) is not None
            else 0.0
        ),
        adv_shares=state.adv_shares,
        sigma_daily=state.sigma_daily,
        half_spread=state.half_spread,
    )
    portfolio.close(
        ticker=state.ticker,
        exit_date=_bar_label(
            exit_day if exit_day is not None else bars.index[last_idx], cfg
        ),
        exit_price=fill,
        reason=reason,
    )


def _close_ended_slot(
    *,
    slot_id: int,
    state: _SlotState,
    bars: pd.DataFrame,
    day: pd.Timestamp,
    cfg: BacktestConfig,
    portfolio: Portfolio,
    slot_states: dict[int, _SlotState | None],
    fill_model: FillModel,
    warnings: list[str] | None = None,
    calendar_sessions: pd.DatetimeIndex | None = None,
) -> bool:
    if state.entry_idx >= len(bars):
        return False
    if calendar_sessions is not None:
        last_session = _session_day(bars.index[-1])
        missing_sessions = len(calendar_sessions) - int(
            calendar_sessions.searchsorted(last_session, side="right")
        )
        is_delisted = missing_sessions >= _DELISTING_MIN_MISSING_SESSIONS
    else:
        is_delisted = (day - bars.index[-1]) >= _DELISTING_MIN_CALENDAR_GAP
    if portfolio.get_position(state.ticker) is not None:
        _close_at_last_bar(
            state=state,
            bars=bars,
            last_idx=len(bars) - 1,
            cfg=cfg,
            portfolio=portfolio,
            fill_model=fill_model,
            reason="delisted" if is_delisted else "eod",
            exit_day=day if is_delisted else bars.index[-1],
            haircut=float(cfg.delisting_haircut) if is_delisted else 0.0,
        )
        if is_delisted and warnings is not None:
            last_label = _bar_label(bars.index[-1], cfg)
            exit_label = _bar_label(day, cfg)
            suffix = (
                f" with {cfg.delisting_haircut:.2%} haircut"
                if cfg.delisting_haircut > 0.0
                else ""
            )
            warnings.append(
                f"{state.ticker}: history ended after {last_label}; closed as "
                f"delisted on {exit_label}{suffix}"
            )
    slot_states[slot_id] = None
    return True


def _force_close_open_slots(
    *,
    slot_states: dict[int, _SlotState | None],
    slot_bars: dict[int, pd.DataFrame],
    cfg: BacktestConfig,
    portfolio: Portfolio,
    end_ts: pd.Timestamp,
    fill_model: FillModel,
) -> None:
    for slot_id, state in list(slot_states.items()):
        if state is None:
            continue
        bars = slot_bars[slot_id]
        tail = bars.loc[
            (bars.index >= pd.Timestamp(state.entry_date)) & (bars.index <= end_ts)
        ]
        if tail.empty:
            continue
        _close_at_last_bar(
            state=state,
            bars=bars,
            last_idx=int(bars.index.searchsorted(tail.index[-1])),
            cfg=cfg,
            portfolio=portfolio,
            fill_model=fill_model,
        )
        slot_states[slot_id] = None


class DayLoop:
    def __init__(
        self,
        *,
        portfolio: Portfolio,
        cfg: BacktestConfig,
        slot_states: dict[int, _SlotState | None],
        slot_bars: dict[int, pd.DataFrame],
        fill_model: FillModel | None = None,
        warnings: list[str] | None = None,
    ) -> None:
        self.portfolio = portfolio
        self.cfg = cfg
        self.slot_states = slot_states
        self.slot_bars = slot_bars
        self.fill_model = fill_model if fill_model is not None else FillModel(cfg)
        self.warnings = warnings

    def process_exits_for_day(
        self,
        day: pd.Timestamp,
        *,
        calendar_sessions: pd.DatetimeIndex | None = None,
    ) -> list[FreedSlot]:
        freed: list[FreedSlot] = []
        for slot_id, state in list(self.slot_states.items()):
            if state is None:
                continue
            bars = self.slot_bars[slot_id]
            if _close_slot_at_day(
                slot_id=slot_id,
                state=state,
                bars=bars,
                day=day,
                cfg=self.cfg,
                portfolio=self.portfolio,
                slot_states=self.slot_states,
                fill_model=self.fill_model,
                warnings=self.warnings,
                calendar_sessions=calendar_sessions,
            ):
                freed.append(FreedSlot(slot_id=slot_id, state=state))
        return freed


class CandidateSource(Protocol):
    def before_exits(self, day: pd.Timestamp) -> None: ...

    def after_exits(self, day: pd.Timestamp, freed: list[FreedSlot]) -> None: ...


def run_day_loop(
    days: Iterable[pd.Timestamp],
    day_loop: DayLoop,
    source: CandidateSource,
) -> None:
    day_list = list(days)
    calendar_sessions = pd.DatetimeIndex(sorted({_session_day(d) for d in day_list}))
    for day in day_list:
        source.before_exits(day)
        freed = day_loop.process_exits_for_day(day, calendar_sessions=calendar_sessions)
        source.after_exits(day, freed)
