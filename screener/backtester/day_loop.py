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
    _FrameCache,
    _maybe_credit_dividends,
    _sell_available,
    _SlotState,
    refresh_exit_liquidity,
)
from screener.backtester.execution_evidence import bar_decision_time
from screener.backtester.fills import (
    FillModel,
    is_zero_volume_bar,
    sale_capacity,
    _nominal_price_ratio,
)
from screener.backtester.models import BacktestConfig
from screener.backtester.portfolio import Portfolio
from screener.backtester.price_frames import _snapped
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


def calendar_sessions_for(days: Iterable[pd.Timestamp]) -> pd.DatetimeIndex:
    """Return one observation time per market session, not one per bar."""
    index = pd.DatetimeIndex(list(days)).tz_localize(None).sort_values()
    return index[~index.normalize().duplicated(keep="last")]


def missing_sessions_elapsed(
    last_ts: pd.Timestamp,
    day: pd.Timestamp,
    calendar_sessions: pd.DatetimeIndex | None,
) -> bool:
    """Count completed market sessions after the last print, excluding its day."""
    if calendar_sessions is None:
        return bool(
            _session_day(day) - _session_day(last_ts) >= _DELISTING_MIN_CALENDAR_GAP
        )
    next_day = _session_day(last_ts) + pd.Timedelta(days=1)
    first = calendar_sessions.searchsorted(next_day, side="left")
    through = calendar_sessions.searchsorted(day.tz_localize(None), side="right")
    return bool(through - first >= _DELISTING_MIN_MISSING_SESSIONS)


def _locate_bar_or_last_prior(
    bars: pd.DataFrame,
    day: pd.Timestamp,
    frame_cache: _FrameCache | None,
) -> tuple[int | None, int | None]:
    if frame_cache is not None and frame_cache.index_i8 is not None:
        index_i8 = frame_cache.index_i8
        pos = int(np.searchsorted(index_i8, day.value))
        if pos < index_i8.size and index_i8[pos] == day.value:
            return pos, None
        return None, (pos - 1 if pos > 0 else None)
    if bars.empty:
        return None, None
    idx = bars.index
    if (
        isinstance(idx, pd.DatetimeIndex)
        and idx.is_monotonic_increasing
        and idx.is_unique
    ):
        try:
            snapped = _snapped(idx, day, "right")
            pos = int(idx.searchsorted(snapped, side="right")) - 1
        except TypeError:
            return None, None
        if pos < 0:
            return None, None
        if idx[pos] == day:
            return pos, None
        return None, pos
    if day in idx:
        loc = idx.get_loc(day)
        if isinstance(loc, slice) or not isinstance(loc, int):
            return None, None
        return loc, None
    try:
        prior_positions = np.flatnonzero(idx < day)
    except TypeError:
        return None, None
    if prior_positions.size == 0:
        return None, None
    return None, int(prior_positions[-1])


def _begin_sale_bar(
    state: _SlotState,
    bars: pd.DataFrame,
    idx: int,
    cfg: BacktestConfig,
    warnings: list[str] | None = None,
) -> None:
    if not cfg.constrained_exits or state.sell_bar == idx:
        return
    state.sell_bar = idx
    capacity, reason = sale_capacity(
        cfg, state.ticker, bars, idx, state.frame_cache, share_scale=state.nominal_ratio
    )
    if capacity == 0 and warnings is not None and reason != state.sell_restriction:
        warnings.append(
            f"{state.ticker}: {reason} blocked sales on {_bar_label(bars.index[idx], cfg)}"
        )
    state.sell_remaining = capacity
    state.sell_restriction = reason


def _settle_delisting(
    state: _SlotState,
    bars: pd.DataFrame,
    day: pd.Timestamp,
    cfg: BacktestConfig,
    portfolio: Portfolio,
) -> bool | None:
    """None means still listed or no contemporaneous evidence."""
    evidence = cfg.execution_evidence
    if evidence is None:
        return None
    listing = evidence.delisting_at(state.ticker, day, cfg.market, cfg.interval)
    if listing is None:
        return None
    assert listing.delisted_on is not None
    if bars.index.searchsorted(day, side="right") > bars.index.searchsorted(
        pd.Timestamp(listing.delisted_on) + pd.Timedelta(days=1), side="left"
    ):
        raise ValueError(
            f"{state.ticker}: quote after the confirmed last listing session"
        )
    payment = evidence.payments.get(listing.security_id)
    now = bar_decision_time(day, cfg.market, cfg.interval)
    if payment is None or max(payment.available_at, payment.paid_at) > now:
        portfolio.unresolved_reasons[state.ticker] = (
            "confirmed delisting awaiting settlement"
        )
        return False
    i = int(bars.index.searchsorted(day, side="right")) - 1
    scale = _nominal_price_ratio(
        bars, i, state.frame_cache, default=state.nominal_ratio
    )
    portfolio.close(
        state.ticker, _bar_label(day, cfg), payment.cash_per_share / scale, "settlement"
    )
    portfolio.unresolved_reasons.pop(state.ticker, None)
    return True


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
    settled = _settle_delisting(state, bars, day, cfg, portfolio)
    if settled is not None:
        if settled:
            slot_states[slot_id] = None
        return settled
    frame_cache = state.frame_cache
    exact_idx, last_prior_idx = _locate_bar_or_last_prior(bars, day, frame_cache)
    if exact_idx is None:
        if last_prior_idx is None or last_prior_idx < state.entry_idx:
            return False
        if not missing_sessions_elapsed(
            pd.Timestamp(bars.index[last_prior_idx]),
            day,
            calendar_sessions,
        ):
            return False
        if cfg.freeze_quotes:
            if not state.quote_gap and warnings is not None:
                warnings.append(
                    f"{state.ticker}: holding frozen after three missing sessions on {_bar_label(day, cfg)}"
                )
            state.quote_gap = True
            return False
        return _close_delisted_slot(
            slot_id=slot_id,
            state=state,
            bars=bars,
            last_idx=last_prior_idx,
            day=day,
            cfg=cfg,
            portfolio=portfolio,
            slot_states=slot_states,
            fill_model=fill_model,
            warnings=warnings,
        )
    state.quote_gap = False
    i: int = exact_idx
    if i < state.entry_idx:
        return False
    entry_bar = i == state.entry_idx
    if entry_bar and cfg.entry_order_type == "moc":
        return False
    if not entry_bar:
        _maybe_credit_dividends(portfolio, state, bars, i, cfg)
    _begin_sale_bar(state, bars, i, cfg, warnings)
    if is_zero_volume_bar(bars, i, frame_cache) and not cfg.constrained_exits:
        if _exit_expr_due(state, i):
            state.exit_expr_pending = True
        return False
    refresh_exit_liquidity(state, bars, i, cfg, fill_model)
    position = portfolio.get_position(state.ticker)
    if position is None:
        slot_states[slot_id] = None
        return True
    if state.pending_exit is not None:
        if state.sell_remaining <= 0:
            return False
        # The stop or time condition was triggered earlier. Cross at the next available open.
        fill = fill_model.exit_price(
            reason="exit_expr",
            close=float(bars["open"].iloc[i]),
            shares=min(position.shares, state.sell_remaining),
            adv_shares=state.adv_shares,
            sigma_daily=state.sigma_daily,
            half_spread=state.half_spread,
        )
        closed = _sell_available(
            state, bars, i, portfolio, _bar_label(day, cfg), fill, state.pending_exit
        )
        if closed:
            slot_states[slot_id] = None
        return closed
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
        shares=min(position.shares, state.sell_remaining),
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
            shares=min(position.shares, state.sell_remaining),
            exit_phase="remaining",
            targets_allowed=targets_allowed,
        )
    if exit_ is None:
        return False
    fill, reason = exit_
    closed = _sell_available(
        state, bars, i, portfolio, _bar_label(day, cfg), fill, reason
    )
    if closed:
        slot_states[slot_id] = None
    return closed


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
            min(position.shares, state.sell_remaining)
            if (position := portfolio.get_position(state.ticker)) is not None
            else 0.0
        ),
        adv_shares=state.adv_shares,
        sigma_daily=state.sigma_daily,
        half_spread=state.half_spread,
    )
    _sell_available(
        state,
        bars,
        last_idx,
        portfolio,
        _bar_label(exit_day if exit_day is not None else bars.index[last_idx], cfg),
        fill,
        reason,
    )


def _close_delisted_slot(
    *,
    slot_id: int,
    state: _SlotState,
    bars: pd.DataFrame,
    last_idx: int,
    day: pd.Timestamp,
    cfg: BacktestConfig,
    portfolio: Portfolio,
    slot_states: dict[int, _SlotState | None],
    fill_model: FillModel,
    warnings: list[str] | None = None,
) -> bool:
    if state.entry_idx >= len(bars) or last_idx < state.entry_idx:
        return False
    if portfolio.get_position(state.ticker) is not None:
        _close_at_last_bar(
            state=state,
            bars=bars,
            last_idx=last_idx,
            cfg=cfg,
            portfolio=portfolio,
            fill_model=fill_model,
            reason="delisted",
            exit_day=day,
            haircut=float(cfg.delisting_haircut),
        )
        if warnings is not None:
            last_label = _bar_label(bars.index[last_idx], cfg)
            exit_label = _bar_label(day, cfg)
            suffix = (
                f" with {cfg.delisting_haircut:.2%} haircut"
                if cfg.delisting_haircut > 0.0
                else ""
            )
            warnings.append(
                f"{state.ticker}: history ended after {last_label}; assumed "
                f"delisted on {exit_label}{suffix} after "
                f"{_DELISTING_MIN_MISSING_SESSIONS} missing sessions"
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
    exit_day: pd.Timestamp | None = None,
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
        last_bar_ts = pd.Timestamp(tail.index[-1])
        if cfg.freeze_quotes and (
            (exit_day is not None and last_bar_ts < exit_day)
            or is_zero_volume_bar(
                bars, int(bars.index.searchsorted(last_bar_ts)), state.frame_cache
            )
        ):
            continue
        last_idx = int(bars.index.searchsorted(last_bar_ts))
        _begin_sale_bar(state, bars, last_idx, cfg)
        close_day = (
            exit_day
            if exit_day is not None and pd.Timestamp(exit_day) > last_bar_ts
            else last_bar_ts
        )
        _close_at_last_bar(
            state=state,
            bars=bars,
            last_idx=last_idx,
            cfg=cfg,
            portfolio=portfolio,
            fill_model=fill_model,
            exit_day=close_day,
        )
        if portfolio.get_position(state.ticker) is None:
            slot_states[slot_id] = None
        elif state.sell_restriction:
            portfolio.unresolved_reasons[state.ticker] = state.sell_restriction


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
    calendar_sessions = calendar_sessions_for(day_list)
    for day in day_list:
        source.before_exits(day)
        freed = day_loop.process_exits_for_day(day, calendar_sessions=calendar_sessions)
        source.after_exits(day, freed)
