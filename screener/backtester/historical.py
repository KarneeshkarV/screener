from __future__ import annotations

from collections import deque
from datetime import date, datetime
from typing import Literal

import numpy as np
import pandas as pd

from screener.backtester.book import fill_pending_entries
from screener.backtester.core import (
    _bar_label,
    _benchmark_dividend_warning,
    _benchmark_series_from_panel,
    _eligible_reserve_signal_idx,
    _passes_entry_filters,
    _resolve_universe,
    _RunCaches,
    _SlotState,
    PendingEntryOrder,
    prepare_strategy_bars,
    strategy_required_lookback,
    execution_warnings,
    zero_cost_warning,
)
from screener.backtester.costs import cost_model_from_config
from screener.backtester.data import PriceFetcher
from screener.backtester.day_loop import (
    DayLoop,
    FreedSlot,
    _force_close_open_slots,
    _session_day,
    calendar_sessions_for,
    run_day_loop,
)
from screener.backtester.fills import FillModel, signal_reference_price
from screener.backtester.metrics import (
    completed_trades,
    compute_cost_metrics,
    compute_metrics,
    compute_regime_metrics,
    no_trades_result,
    periods_per_year_for_interval,
)
from screener.backtester.models import (
    BacktestConfig,
    BacktestResult,
)
from screener.backtester.pine import PineError, parse, required_lookback
from screener.backtester.portfolio import (
    Portfolio,
    affordable_buy_shares,
    build_portfolio_curve,
)
from screener.backtester.price_frames import _snapped, range_slice
from screener.backtester.price_panel import _merge_missing_benchmark_sessions
from screener.backtester.rolling_candidates import _apply_min_score, _setup_scores
from screener.backtester.sizing import (
    entry_budget_for,
    marked_portfolio_equity,
    sizing_needs_marked_equity,
)
from screener.backtester.warmup import _warmup_days_for_interval
from screener.options.backtest import merge_referenced_options


def select_candidates(
    bars_by_ticker: dict[str, pd.DataFrame],
    entry_ast,
    as_of: pd.Timestamp,
    top_n: int,
    lookback_required: int,
    cfg: BacktestConfig | None = None,
    caches: _RunCaches | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    rows = []
    warnings: list[str] = []
    filtered_count = 0
    stale_count = 0
    reserve_multiple = cfg.reserve_multiple if cfg is not None else 1
    pool_limit = max(top_n * max(reserve_multiple, 1), top_n)
    if caches is None:
        caches = _RunCaches()
    eligible: dict[str, int] = {}
    skipped: dict[str, str] = {}
    for ticker, bars in bars_by_ticker.items():
        if bars is None or bars.empty:
            skipped[ticker] = f"no data: {ticker}"
            continue
        bound = (
            _snapped(bars.index, as_of, "right")
            if isinstance(bars.index, pd.DatetimeIndex)
            else as_of
        )
        pos = int(bars.index.searchsorted(bound, side="right")) - 1
        if pos + 1 < lookback_required + 1:
            skipped[ticker] = f"insufficient lookback ({pos + 1} bars): {ticker}"
            continue
        if bars.index[pos] != as_of:
            stale_count += 1
            continue
        if cfg is not None:
            passes, _reason = _passes_entry_filters(bars, as_of, cfg)
            if not passes:
                filtered_count += 1
                continue
        eligible[ticker] = pos
    caches.prewarm_entry_signals(
        {ticker: bars_by_ticker[ticker] for ticker in eligible}, entry_ast
    )
    for ticker, bars in bars_by_ticker.items():
        if ticker in skipped:
            warnings.append(skipped[ticker])
            continue
        if ticker not in eligible:
            continue
        pos = eligible[ticker]
        signal = caches.entry_signal(ticker, bars, entry_ast)
        if isinstance(signal, PineError):
            warnings.append(f"entry eval failed: {ticker}: {signal}")
            continue
        if signal.empty:
            continue
        last = signal.iloc[pos]
        if pd.isna(last) or not bool(last):
            continue
        last_bar = bars.iloc[pos]
        close = float(last_bar["close"])
        if not np.isfinite(close):
            continue
        volume = float(last_bar["volume"])
        dollar_volume = float(last_bar.get("dollar_volume", close * volume))
        row = {
            "ticker": ticker,
            "as_of_close": close,
            "as_of_volume": volume,
            "as_of_dollar_vol": dollar_volume,
        }
        if "rank_score" in bars.columns:
            row["rank_score"] = float(last_bar["rank_score"])
        rows.append(row)
    if stale_count:
        warnings.append(f"skipped {stale_count} tickers with no bar at as_of")
    if filtered_count:
        warnings.append(f"filtered {filtered_count} tickers on price/liquidity filters")
    if not rows:
        return pd.DataFrame(
            columns=[
                "ticker",
                "as_of_close",
                "as_of_volume",
                "as_of_dollar_vol",
                "rank",
                "role",
            ]
        ), warnings
    df = _rank_candidates(
        pd.DataFrame(rows), cfg.min_score if cfg is not None else None
    )
    df = df.head(pool_limit).reset_index(drop=True)
    df["rank"] = df.index + 1
    df["role"] = ["active" if i < top_n else "reserve" for i in range(len(df))]
    return df, warnings


def _rank_candidates(df: pd.DataFrame, min_score: float | None) -> pd.DataFrame:
    df = df[np.isfinite(df["as_of_dollar_vol"].to_numpy(dtype=float))]
    key = "rank_score" if "rank_score" in df.columns else "as_of_dollar_vol"
    if key == "rank_score":
        df = df[np.isfinite(df["rank_score"].to_numpy(dtype=float))]
    if min_score is not None and not df.empty:
        values = df[key].to_numpy(dtype=float)
        everyone = np.ones(values.shape, dtype=bool)
        df = df[_apply_min_score(everyone, _setup_scores(values, everyone), min_score)]
    if key == "rank_score":
        order = np.lexsort(
            (
                -df["as_of_dollar_vol"].to_numpy(dtype=float),
                -df["rank_score"].to_numpy(dtype=float),
            )
        )
        df = df.iloc[order].drop(columns="rank_score")
    else:
        df = df.sort_values("as_of_dollar_vol", ascending=False, kind="stable")
    return df.reset_index(drop=True)


def _signal_nominal_close(bars: pd.DataFrame, signal_idx: int) -> float:
    close = float(bars["close"].iloc[signal_idx])
    if "raw_close" in bars.columns:
        raw = float(bars["raw_close"].iloc[signal_idx])
        if np.isfinite(raw) and raw > 0.0:
            return raw
    return close


class _ReserveRotationSource:
    def __init__(
        self,
        *,
        portfolio: Portfolio,
        cfg: BacktestConfig,
        entry_ast,
        exit_ast,
        lookback: int,
        fill_model: FillModel,
        bars_by_tv: dict[str, pd.DataFrame],
        slot_states: dict[int, _SlotState | None],
        slot_bars: dict[int, pd.DataFrame],
        reentries_left: dict[int, int],
        pending_reentry: dict[int, str],
        pending_entry_orders: dict[int, PendingEntryOrder],
        reserve_queue: deque[dict],
        taken: set[str],
        warnings: list[str],
        caches: _RunCaches,
        last_day: pd.Timestamp | None = None,
        calendar_sessions: pd.DatetimeIndex | None = None,
    ) -> None:
        self.portfolio = portfolio
        self.cfg = cfg
        self.entry_ast = entry_ast
        self.exit_ast = exit_ast
        self.lookback = lookback
        self.fill_model = fill_model
        self.bars_by_tv = bars_by_tv
        self.slot_states = slot_states
        self.slot_bars = slot_bars
        self.reentries_left = reentries_left
        self.pending_reentry = pending_reentry
        self.pending_entry_orders = pending_entry_orders
        self.reserve_queue = reserve_queue
        self.taken = taken
        self._reserve_rows = {str(row["ticker"]): row for row in reserve_queue}
        self._reentry_orders: set[int] = set()
        self._warned_exit_failures: set[str] = set()
        self.warnings = warnings
        self.caches = caches
        self._last_day: pd.Timestamp | None = (
            pd.Timestamp(last_day) if last_day is not None else None
        )
        self._calendar_sessions: pd.DatetimeIndex | None = calendar_sessions

    def _fill_pending(self, day: pd.Timestamp, *, at_close: bool) -> None:
        queued = {
            slot: order.ticker for slot, order in self.pending_entry_orders.items()
        }
        fill_pending_entries(
            day=day,
            at_close=at_close,
            pending_orders=self.pending_entry_orders,
            bars_by_ticker=self.bars_by_tv,
            cfg=self.cfg,
            portfolio=self.portfolio,
            slot_states=self.slot_states,
            slot_bars=self.slot_bars,
            fill_model=self.fill_model,
            caches=self.caches,
            exit_ast=self.exit_ast,
            warnings=self.warnings,
            is_final_bar=bool(self._last_day is not None and day >= self._last_day),
            calendar_sessions=self._calendar_sessions,
        )
        for slot_id, ticker in queued.items():
            if slot_id in self.pending_entry_orders:
                continue
            reentry = slot_id in self._reentry_orders
            self._reentry_orders.discard(slot_id)
            state = self.slot_states.get(slot_id)
            if state is None or state.ticker != ticker:
                if reentry:
                    self.pending_reentry[slot_id] = ticker
                    continue
                self.taken.discard(ticker)
                reserve = self._reserve_rows.get(ticker)
                if reserve is not None and reserve not in self.reserve_queue:
                    self.reserve_queue.append(reserve)

    def _at_comparison_end(self, day: pd.Timestamp) -> bool:
        return (
            self.cfg.evaluation_end is not None
            and self._last_day is not None
            and day >= self._last_day
        )

    def before_exits(self, day: pd.Timestamp) -> None:
        if not self._at_comparison_end(day):
            self._fill_pending(day, at_close=False)

    def after_exits(self, day: pd.Timestamp, freed_slots: list[FreedSlot]) -> None:
        if self._at_comparison_end(day):
            return
        cfg = self.cfg
        portfolio = self.portfolio
        self._fill_pending(day, at_close=True)
        needs_marked = sizing_needs_marked_equity(
            cfg.sizing_rule, portfolio.compounding
        )
        if self.pending_reentry:
            reentry_equity = (
                marked_portfolio_equity(portfolio, self.bars_by_tv, day)
                if needs_marked
                else None
            )
            pending = list(self.pending_reentry.items())
            total_pending = len(pending)
            for slot_id, ticker in pending:
                slot_frame = self.slot_bars.get(slot_id)
                if slot_frame is None or slot_frame.empty:
                    del self.pending_reentry[slot_id]
                    continue
                reentry_signal_idx = _eligible_reserve_signal_idx(
                    slot_frame,
                    day,
                    cfg,
                    self.entry_ast,
                    self.lookback,
                    ticker=ticker,
                    caches=self.caches,
                )
                if reentry_signal_idx is None:
                    continue
                new_rank = portfolio._ranks.get(ticker, 0)
                entry_budget = entry_budget_for(
                    cfg,
                    portfolio,
                    slot_frame,
                    reentry_signal_idx,
                    current_equity=reentry_equity,
                    free_slots=total_pending,
                    series_cache=self.caches.frame(ticker, slot_frame).sizing_series,
                    warnings=self.warnings,
                    ticker=ticker,
                )
                if entry_budget <= 0:
                    continue
                self.pending_entry_orders[slot_id] = PendingEntryOrder(
                    ticker=ticker,
                    signal_idx=reentry_signal_idx,
                    rank=new_rank,
                    signal_date=_bar_label(day, cfg),
                )
                self._reentry_orders.add(slot_id)
                del self.pending_reentry[slot_id]

        freed: list[int] = []
        held_for_reentry: set[int] = set()
        for freed_slot in freed_slots:
            slot_id = freed_slot.slot_id
            freed.append(slot_id)
            if cfg.allow_reentry and self.reentries_left.get(slot_id, 0) > 0:
                self.reentries_left[slot_id] -= 1
                self.pending_reentry[slot_id] = freed_slot.state.ticker
                held_for_reentry.add(slot_id)

        freed.extend(
            slot_id
            for slot_id, state in self.slot_states.items()
            if state is None
            and slot_id not in freed
            and slot_id not in self.pending_entry_orders
        )
        if not cfg.reinvest or not freed:
            return

        current_equity = (
            marked_portfolio_equity(portfolio, self.bars_by_tv, day)
            if needs_marked
            else None
        )
        refillable = [s for s in freed if s not in held_for_reentry]
        total_refillable = len(refillable)
        rejected: set[str] = set()

        for slot_id in refillable:
            deferred: deque[dict] = deque()
            while self.reserve_queue:
                reserve = self.reserve_queue.popleft()
                ticker = str(reserve["ticker"])
                if ticker in self.taken:
                    continue
                if ticker in rejected:
                    deferred.append(reserve)
                    continue
                reserve_bars = self.bars_by_tv.get(ticker)
                if reserve_bars is None or reserve_bars.empty:
                    continue
                cached_exit = self.caches.exit_signals.get(ticker)
                if isinstance(cached_exit, str):
                    if ticker not in self._warned_exit_failures:
                        self._warned_exit_failures.add(ticker)
                        warning = f"{ticker}: {cached_exit}"
                        if warning not in self.warnings:
                            self.warnings.append(warning)
                    continue
                reserve_signal_idx = _eligible_reserve_signal_idx(
                    reserve_bars,
                    day,
                    cfg,
                    self.entry_ast,
                    self.lookback,
                    ticker=ticker,
                    caches=self.caches,
                )
                if reserve_signal_idx is None:
                    rejected.add(ticker)
                    deferred.append(reserve)
                    continue
                entry_budget = entry_budget_for(
                    cfg,
                    portfolio,
                    reserve_bars,
                    reserve_signal_idx,
                    current_equity=current_equity,
                    free_slots=total_refillable,
                    series_cache=self.caches.frame(ticker, reserve_bars).sizing_series,
                    warnings=self.warnings,
                    ticker=ticker,
                )
                if entry_budget <= 0:
                    rejected.add(ticker)
                    deferred.append(reserve)
                    continue
                if (
                    cfg.market.lower() == "india"
                    and affordable_buy_shares(
                        portfolio.cost_model,
                        signal_reference_price(
                            _signal_nominal_close(reserve_bars, reserve_signal_idx),
                            cfg,
                        ),
                        entry_budget,
                        whole_shares=True,
                    )
                    <= 0
                ):
                    rejected.add(ticker)
                    deferred.append(reserve)
                    continue
                self.pending_entry_orders[slot_id] = PendingEntryOrder(
                    ticker=ticker,
                    signal_idx=reserve_signal_idx,
                    rank=int(reserve["rank"]),
                    signal_date=_bar_label(day, cfg),
                )
                self.slot_bars[slot_id] = reserve_bars
                self.taken.add(ticker)
                if self.pending_reentry.pop(slot_id, None) is not None:
                    self.reentries_left[slot_id] += 1
                break
            self.reserve_queue.extendleft(reversed(deferred))


_TimeUnit = Literal["s", "ms", "us", "ns"]


def _master_calendar(
    bars_by_tv: dict[str, pd.DataFrame],
    as_of_ts: pd.Timestamp,
    horizon_end: pd.Timestamp,
    *,
    benchmark: pd.Series | None = None,
) -> list[pd.Timestamp]:
    day_arrays: list[np.ndarray] = []
    day_unit: _TimeUnit | None = None
    naive = True
    for bars in bars_by_tv.values():
        if bars is None or bars.empty:
            continue
        idx = bars.index
        if not isinstance(idx, pd.DatetimeIndex) or idx.tz is not None:
            naive = False
            break
        if day_unit is None:
            day_unit = idx.unit
        elif idx.unit != day_unit:
            naive = False
            break
        day_arrays.append(
            idx[(idx > as_of_ts) & (idx <= horizon_end)]
            .as_unit("ns")
            .to_numpy()
            .view("i8")
        )
    if naive:
        if not day_arrays:
            return []
        ticks = np.unique(np.concatenate(day_arrays))
        stock_index = pd.DatetimeIndex(ticks).as_unit(day_unit or "ns")
    else:
        day_set: set[pd.Timestamp] = set()
        for bars in bars_by_tv.values():
            if bars is None or bars.empty:
                continue
            idx = bars.index
            day_set.update(idx[(idx > as_of_ts) & (idx <= horizon_end)])
        stock_index = pd.DatetimeIndex(sorted(day_set))
    merged = _merge_missing_benchmark_sessions(
        stock_index,
        benchmark,
        as_of_ts,
        horizon_end,
        min_session_day=_session_day(as_of_ts),
    )
    return list(merged)


def _run_event_driven_sim(
    *,
    portfolio: Portfolio,
    actives_df: pd.DataFrame,
    reserves_df: pd.DataFrame,
    bars_by_tv: dict[str, pd.DataFrame],
    as_of_ts: pd.Timestamp,
    cfg: BacktestConfig,
    entry_ast,
    exit_ast,
    lookback: int,
    warnings: list[str],
    caches: _RunCaches | None = None,
    benchmark: pd.Series | None = None,
    master_dates: list[pd.Timestamp] | None = None,
) -> list[pd.Timestamp]:
    if caches is None:
        caches = _RunCaches()
    fill_model = FillModel(cfg, cost_model=portfolio.cost_model)
    slot_states: dict[int, _SlotState | None] = {}
    slot_bars: dict[int, pd.DataFrame] = {}
    reentries_left: dict[int, int] = {}
    pending_reentry: dict[int, str] = {}
    pending_entry_orders: dict[int, PendingEntryOrder] = {}
    needs_marked = sizing_needs_marked_equity(cfg.sizing_rule, portfolio.compounding)
    initial_equity = (
        marked_portfolio_equity(portfolio, bars_by_tv, as_of_ts)
        if needs_marked
        else None
    )
    total_active_slots = len(actives_df)

    for raw_slot_id, row in actives_df.iterrows():
        slot_id = int(str(raw_slot_id))
        ticker = row["ticker"]
        bars = bars_by_tv.get(ticker)
        if bars is None or bars.empty:
            warnings.append(f"no data during sim: {ticker}")
            slot_states[slot_id] = None
            continue
        mask = bars.index <= as_of_ts
        if not mask.any():
            warnings.append(f"no history at as_of: {ticker}")
            slot_states[slot_id] = None
            continue
        signal_idx = int(np.where(mask)[0][-1])
        entry_budget = entry_budget_for(
            cfg,
            portfolio,
            bars,
            signal_idx,
            current_equity=initial_equity,
            free_slots=total_active_slots,
            series_cache=caches.frame(ticker, bars).sizing_series,
            warnings=warnings,
            ticker=ticker,
        )
        slot_states[slot_id] = None
        if entry_budget > 0:
            if (
                cfg.market.lower() == "india"
                and affordable_buy_shares(
                    portfolio.cost_model,
                    signal_reference_price(
                        _signal_nominal_close(bars, signal_idx), cfg
                    ),
                    entry_budget,
                    whole_shares=True,
                )
                <= 0
            ):
                warnings.append(
                    f"{ticker}: entry skipped: budget {entry_budget:.2f} cannot buy "
                    "1 whole share at signal reference price"
                )
            else:
                pending_entry_orders[slot_id] = PendingEntryOrder(
                    ticker=ticker,
                    signal_idx=signal_idx,
                    rank=int(row["rank"]),
                    signal_date=_bar_label(as_of_ts, cfg),
                )
                slot_bars[slot_id] = bars
        reentries_left[slot_id] = cfg.max_reentries if cfg.allow_reentry else 0

    taken = {state.ticker for state in slot_states.values() if state is not None}
    taken.update(order.ticker for order in pending_entry_orders.values())
    reserve_queue: deque[dict] = deque(reserves_df.to_dict("records"))
    if cfg.allow_reentry and cfg.max_reentries <= 0:
        warnings.append(
            "allow_reentry is on but max_reentries is 0, so no re-entry can "
            "happen; pass --max-reentries N to allow N re-entries per slot"
        )

    horizon_end = _historical_horizon_end(as_of_ts, cfg)
    if master_dates is None:
        master_dates = _master_calendar(
            bars_by_tv, as_of_ts, horizon_end, benchmark=benchmark
        )
    calendar_sessions = calendar_sessions_for(master_dates) if master_dates else None

    day_loop = DayLoop(
        portfolio=portfolio,
        cfg=cfg,
        slot_states=slot_states,
        slot_bars=slot_bars,
        fill_model=fill_model,
        warnings=warnings,
    )

    source = _ReserveRotationSource(
        portfolio=portfolio,
        cfg=cfg,
        entry_ast=entry_ast,
        exit_ast=exit_ast,
        lookback=lookback,
        fill_model=fill_model,
        bars_by_tv=bars_by_tv,
        slot_states=slot_states,
        slot_bars=slot_bars,
        reentries_left=reentries_left,
        pending_reentry=pending_reentry,
        pending_entry_orders=pending_entry_orders,
        reserve_queue=reserve_queue,
        taken=taken,
        warnings=warnings,
        caches=caches,
        last_day=master_dates[-1] if master_dates else None,
        calendar_sessions=calendar_sessions,
    )
    run_day_loop(master_dates, day_loop, source)

    _force_close_open_slots(
        slot_states=slot_states,
        slot_bars=slot_bars,
        cfg=cfg,
        portfolio=portfolio,
        end_ts=horizon_end,
        fill_model=fill_model,
        exit_day=master_dates[-1] if master_dates else None,
    )

    return master_dates


def _session_cutoff(as_of: date | datetime) -> pd.Timestamp:
    if isinstance(as_of, datetime):
        return pd.Timestamp(as_of)
    return pd.Timestamp(as_of) + pd.Timedelta(days=1) - pd.Timedelta(microseconds=1)


def _resolve_signal_bar(
    bars_by_tv: dict[str, pd.DataFrame], cutoff: pd.Timestamp
) -> pd.Timestamp | None:
    last: pd.Timestamp | None = None
    for bars in bars_by_tv.values():
        if bars is None or bars.empty:
            continue
        bound = (
            _snapped(bars.index, cutoff, "right")
            if isinstance(bars.index, pd.DatetimeIndex)
            else cutoff
        )
        pos = int(bars.index.searchsorted(bound, side="right")) - 1
        if pos >= 0:
            stamp = pd.Timestamp(bars.index[pos])
            if last is None or stamp > last:
                last = stamp
    return last


def _historical_horizon_end(as_of: pd.Timestamp, cfg: BacktestConfig) -> pd.Timestamp:
    if cfg.evaluation_end is not None:
        return _session_cutoff(cfg.evaluation_end)
    return as_of + pd.Timedelta(days=max(cfg.hold * 3 + 60, 90))


def _rolling_only_gate_warnings(cfg: BacktestConfig) -> list[str]:
    ignored = [
        name
        for name, active in (
            ("regime_filter", bool(cfg.regime_filter)),
            ("earnings_blackout_days", cfg.earnings_blackout_days is not None),
            ("fundamentals_provider", cfg.fundamentals_provider is not None),
            ("sector_neutral", cfg.sector_neutral),
            ("membership_windows", bool(cfg.membership_windows)),
            ("membership_added", bool(cfg.membership_added)),
            ("dynamic_universe_size", cfg.dynamic_universe_size is not None),
        )
        if active
    ]
    if not ignored:
        return []
    return [
        "historical backtest ignores rolling-only gates: "
        + ", ".join(ignored)
        + "; use the rolling backtest to apply them"
    ]


def _comparison_calendar(
    cfg: BacktestConfig,
    bars: dict[str, pd.DataFrame],
    benchmark: pd.Series,
    signal: pd.Timestamp,
    cutoff: pd.Timestamp,
    exchange_calendar: pd.DatetimeIndex | None,
    warnings: list[str],
    lookback: int,
) -> tuple[list[pd.Timestamp], list[str]]:
    """Use the same marks for invested and idle runs, independent of orders."""
    issues: list[str] = []
    if exchange_calendar is not None:
        if (
            exchange_calendar.tz is not None
            or not exchange_calendar.is_monotonic_increasing
            or not exchange_calendar.is_unique
            or exchange_calendar.hasnans
            or signal not in exchange_calendar
        ):
            raise ValueError(
                f"exchange_calendar must be sorted, unique, naive and include the resolved signal bar {signal}"
            )
        dates = exchange_calendar[
            (exchange_calendar > signal) & (exchange_calendar <= cutoff)
        ]
        for ticker, frame in bars.items():
            if (
                not frame.empty
                and not frame.index[frame.index > signal].isin(dates).all()
            ):
                raise ValueError(f"{ticker}: bar outside the exchange calendar")
    else:
        warnings.append(
            "Historical comparison uses observed stock and benchmark bars without an exchange calendar"
        )
        stocks = pd.DatetimeIndex(_master_calendar(bars, signal, cutoff))
        marks = benchmark.index[
            (benchmark.index > signal) & (benchmark.index <= cutoff)
        ]
        dates = stocks.union(pd.DatetimeIndex(marks)).sort_values()
        expected = pd.offsets.BDay().rollback(cutoff.normalize())
        if dates.empty or dates[-1].normalize() < expected:
            issues.append(
                "no observation at the requested end (holiday or incomplete coverage). Check the last trading session"
            )
        elif isinstance(cfg.evaluation_end, datetime) and dates[-1] < cutoff:
            issues.append("missing requested final bar")
    if dates.empty:
        issues.append("no evaluation bars after the signal")
    calendar = dates.insert(0, signal)
    values = benchmark.reindex(calendar).to_numpy(dtype=float)
    if not (np.isfinite(values) & (values > 0)).all():
        issues.append("incomplete benchmark coverage")
    history = [
        int(frame.index.searchsorted(signal, side="right"))
        for frame in bars.values()
        if signal in frame.index
    ]
    if not history:
        issues.append("no stock quote at the signal")
    elif max(history) <= lookback:
        issues.append("insufficient lookback for every stock at the signal")
    warnings.extend(f"Comparison ineligible: {issue}" for issue in issues)
    return list(dates), issues


def run_backtest(
    cfg: BacktestConfig,
    fetcher: PriceFetcher,
    *,
    exchange_calendar: pd.DatetimeIndex | None = None,
) -> BacktestResult:
    warnings: list[str] = []
    as_of_ts = pd.Timestamp(cfg.as_of)
    warnings.extend(_rolling_only_gate_warnings(cfg))
    cost_warning = zero_cost_warning(cfg)
    if cost_warning is not None:
        warnings.append(cost_warning)

    entry_ast = parse(cfg.entry_expr)
    exit_ast = parse(cfg.exit_expr) if cfg.exit_expr else None
    lookback = required_lookback(entry_ast)
    if exit_ast is not None:
        lookback = max(lookback, required_lookback(exit_ast))
    lookback = max(lookback, strategy_required_lookback(cfg.strategy_name, warnings))
    fetch_lookback = max(
        lookback,
        cfg.avg_dollar_volume_window,
        cfg.sizing_atr_window,
        cfg.sizing_vol_window + 1,
    )

    from screener.backtester.data import tv_to_yf

    tv_symbols, univ_warnings = _resolve_universe(cfg)
    warnings.extend(univ_warnings)
    warnings.extend(execution_warnings(cfg, tv_symbols))

    yf_by_tv = {tv: tv_to_yf(tv, cfg.market) for tv in tv_symbols}
    yf_symbols = list(dict.fromkeys(list(yf_by_tv.values()) + [cfg.benchmark]))

    start = (
        as_of_ts
        - pd.Timedelta(days=_warmup_days_for_interval(fetch_lookback, cfg.interval))
    ).date()
    cutoff = _historical_horizon_end(as_of_ts, cfg)
    end = cutoff.date()
    if exchange_calendar is not None and cfg.evaluation_end is None:
        raise ValueError("exchange_calendar requires evaluation_end")
    # Date-bounded providers (including StubPriceFetcher) may stop at midnight.
    fetch_end = (
        end + pd.Timedelta(days=1)
        if cfg.evaluation_end is not None and cfg.interval != "1d"
        else end
    )
    price_panel = fetcher.fetch(yf_symbols, start, fetch_end)
    if cfg.evaluation_end is not None:
        price_panel = {
            symbol: frame.loc[frame.index <= cutoff] if not frame.empty else frame
            for symbol, frame in price_panel.items()
        }

    if cfg.execution_evidence is not None:
        price_panel = cfg.execution_evidence.valid_prices(
            price_panel, yf_by_tv, warnings
        )
    if cfg.price_adjustment == "splits_only":
        from screener.backtester.data import (
            apply_splits_only_adjustment,
            warn_unadjustable_fmp_frames,
        )

        warn_unadjustable_fmp_frames(price_panel)
        price_panel = apply_splits_only_adjustment(price_panel)

    bars_by_tv = {}
    for tv in tv_symbols:
        panel_bars = price_panel.get(yf_by_tv[tv])
        bars_by_tv[tv] = pd.DataFrame() if panel_bars is None else panel_bars
    bars_by_tv = prepare_strategy_bars(
        cfg.strategy_name,
        bars_by_tv,
        price_panel,
        tv_symbols,
        start,
        end,
        fetcher,
        warnings,
        market=cfg.market,
        benchmark=cfg.benchmark,
    )
    bars_by_tv = merge_referenced_options(
        bars_by_tv,
        market=cfg.market,
        entry_ast=entry_ast,
        exit_ast=exit_ast,
        warnings=warnings,
        interval=cfg.interval,
        entry_order_type=cfg.entry_order_type,
    )

    benchmark = _benchmark_series_from_panel(price_panel, cfg.benchmark)
    signal_cutoff = _session_cutoff(cfg.as_of)
    signal_bar = _resolve_signal_bar(bars_by_tv, signal_cutoff)
    comparison_dates = None
    comparison_issues: list[str] = []
    if cfg.evaluation_end is not None:
        reference = (
            exchange_calendar if exchange_calendar is not None else benchmark.index
        )
        known = reference[reference <= signal_cutoff]
        if len(known) and (signal_bar is None or known[-1] > signal_bar):
            signal_bar = pd.Timestamp(known[-1])
        comparison_dates, comparison_issues = _comparison_calendar(
            cfg,
            bars_by_tv,
            benchmark,
            signal_bar or as_of_ts,
            cutoff,
            exchange_calendar,
            warnings,
            lookback,
        )
    if signal_bar is not None:
        as_of_ts = signal_bar

    caches = _RunCaches()
    if cfg.intraday_only:
        caches.market_index = pd.DatetimeIndex(
            np.unique(
                np.concatenate(
                    [bars.index.to_numpy() for bars in bars_by_tv.values() if len(bars)]
                    or [np.empty(0, dtype="datetime64[ns]")]
                )
            )
        )
    selection, sel_warnings = select_candidates(
        bars_by_tv, entry_ast, as_of_ts, cfg.top, lookback, cfg, caches=caches
    )
    warnings.extend(sel_warnings)

    if selection.empty and comparison_dates is None:
        return no_trades_result(
            cfg,
            calendar=pd.date_range(
                as_of_ts, as_of_ts + pd.Timedelta(days=cfg.hold * 2), freq="B"
            ),
            benchmark=benchmark,
            warnings=warnings,
            selection=selection,
        )

    actives_df = selection[selection["role"] == "active"].reset_index(drop=True)
    reserves_df = selection[selection["role"] == "reserve"].reset_index(drop=True)
    slot_count = max(cfg.top, len(actives_df))
    portfolio = Portfolio(
        cfg.initial_capital,
        slot_count,
        cost_model=cost_model_from_config(cfg),
        compounding=cfg.compounding,
        whole_shares=cfg.market.lower() == "india",
    )

    master_dates = _run_event_driven_sim(
        portfolio=portfolio,
        actives_df=actives_df,
        reserves_df=reserves_df,
        bars_by_tv=bars_by_tv,
        as_of_ts=as_of_ts,
        cfg=cfg,
        entry_ast=entry_ast,
        exit_ast=exit_ast,
        lookback=lookback,
        warnings=warnings,
        caches=caches,
        benchmark=benchmark,
        master_dates=comparison_dates,
    )

    trades = portfolio.closed_trades()
    if trades and comparison_dates is None and not portfolio.open_tickers():
        last_exit = max(pd.Timestamp(trade.exit_date) for trade in trades)
        master_dates = [d for d in master_dates if d <= last_exit]
    date_set: set[pd.Timestamp] = set(master_dates)
    date_set.add(as_of_ts)
    for trade in trades:
        frame = bars_by_tv.get(trade.ticker)
        if frame is None or frame.empty:
            continue
        entry_ts = pd.Timestamp(trade.entry_date)
        exit_ts = pd.Timestamp(trade.exit_date)
        date_set.update(range_slice(frame, entry_ts, exit_ts).index.tolist())
    if not date_set:
        date_set.update(
            pd.date_range(
                as_of_ts, as_of_ts + pd.Timedelta(days=cfg.hold * 2), freq="B"
            ).tolist()
        )
    calendar = pd.DatetimeIndex(sorted(date_set))
    unresolved = portfolio.unresolved_holdings(
        calendar, bars_by_tv, warnings, comparison_issues
    )
    portfolio_curve = build_portfolio_curve(
        calendar,
        trades,
        bars_by_tv,
        cfg.initial_capital,
        price_adjustment=cfg.price_adjustment,
        unresolved=unresolved,
    )
    equity = portfolio_curve["equity"].rename(None)

    dividend_warning = _benchmark_dividend_warning(
        price_panel, cfg.benchmark, cfg.price_adjustment
    )
    if dividend_warning is not None:
        warnings.append(dividend_warning)
    benchmark_aligned = benchmark.reindex(calendar, method="ffill").dropna()
    metrics = compute_metrics(
        equity,
        benchmark_aligned,
        trades,
        slot_count,
        periods_per_year=periods_per_year_for_interval(cfg.interval, cfg.market),
        risk_free_rate=float(cfg.risk_free_rate),
        benchmark_marks=benchmark.reindex(calendar),
        holdings_value=portfolio_curve["holdings_value"],
        unresolved=unresolved,
    )
    metrics["unique_tickers"] = len(
        {t.ticker for t in trades} | {lot.ticker for lot in unresolved}
    )
    metrics.update(
        compute_regime_metrics(benchmark, completed_trades(trades, unresolved))
    )
    metrics.update(
        compute_cost_metrics(
            portfolio.fees_paid,
            cfg.initial_capital,
            float(equity.iloc[-1]) - cfg.initial_capital
            if unresolved
            else sum(float(t.pnl) for t in trades),
        )
    )

    return BacktestResult(
        config=cfg,
        trades=trades,
        equity_curve=equity,
        benchmark_curve=benchmark_aligned,
        metrics=metrics,
        warnings=warnings,
        selection=selection,
        unresolved_holdings=unresolved,
        comparison_issues=comparison_issues,
    )


__all__ = [
    "_ReserveRotationSource",
    "_run_event_driven_sim",
    "_warmup_days_for_interval",
    "run_backtest",
    "select_candidates",
]
