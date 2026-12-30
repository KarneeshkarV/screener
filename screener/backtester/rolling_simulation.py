from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import date
from typing import Any

import numpy as np
import pandas as pd

from screener.backtester.book import BOOK_CONFIG_FIELDS, fill_pending_entries, open_book
from screener.backtester.core import (
    _active_or_pending_tickers,
    _bar_label,
    _FrameCache,
    _RunCaches,
    _SlotState,
    PendingEntryOrder,
    execution_warnings,
    zero_cost_warning,
)
from screener.backtester.data import PriceFetcher
from screener.backtester.day_loop import (
    FreedSlot,
    _force_close_open_slots,
    calendar_sessions_for,
    run_day_loop,
)
from screener.backtester.fills import FillModel, signal_reference_price
from screener.backtester.fundamentals import FundamentalFetcher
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
from screener.backtester.portfolio import (
    Portfolio,
    affordable_buy_shares,
    build_portfolio_curve,
)
from screener.backtester.price_panel import (
    PRICE_PANEL_CONFIG_FIELDS,
    PricePanelInputs,
    build_price_panel,
)
from screener.backtester.rolling_candidates import (
    _candidate_rows_for_day,
    _DayRanking,
    _materialize_candidate_rows,
    _ranked_candidates_for_day,
    _RollingCandidateMatrices,
)
from screener.backtester.signal_panel import (
    SIGNAL_PANEL_CONFIG_FIELDS,
    SignalPanelInputs,
    build_signal_panel,
    parse_signal_program,
)
from screener.backtester.sizing import (
    entry_budget_for,
    marked_portfolio_equity,
    sizing_needs_marked_equity,
)

_PREPARED_CONFIG_FIELDS = PRICE_PANEL_CONFIG_FIELDS | SIGNAL_PANEL_CONFIG_FIELDS

_BOOK_ONLY_CONFIG_FIELDS = BOOK_CONFIG_FIELDS - _PREPARED_CONFIG_FIELDS


def _preparation_fingerprint(cfg: BacktestConfig) -> dict[str, Any]:
    dumped = cfg.model_dump(mode="json", exclude=set(_BOOK_ONLY_CONFIG_FIELDS))
    return {
        name: value
        for name, value in sorted(dumped.items())
        if name in _PREPARED_CONFIG_FIELDS or name not in BOOK_CONFIG_FIELDS
    }


@dataclass(frozen=True)
class PreparedRollingBacktest:
    config_fingerprint: dict
    start_ts: pd.Timestamp
    end_ts: pd.Timestamp
    master_dates: tuple[pd.Timestamp, ...]
    candidate_matrices: _RollingCandidateMatrices | None
    bars_by_tv: dict[str, pd.DataFrame]
    benchmark: pd.Series
    exit_ast: object
    exit_signals: dict[str, pd.Series | str]
    frame_caches: dict[str, _FrameCache]
    warnings: tuple[str, ...]
    early_result: BacktestResult | None = None

    def supports(self, cfg: BacktestConfig) -> bool:
        return _preparation_fingerprint(cfg) == self.config_fingerprint


def _window_bounds(
    cfg: BacktestConfig, start_date: date, end_date: date
) -> tuple[pd.Timestamp, pd.Timestamp]:
    start_ts = pd.Timestamp(start_date).normalize()
    if cfg.interval == "1d":
        end_ts = pd.Timestamp(end_date).normalize()
    else:
        end_ts = (
            pd.Timestamp(end_date).normalize()
            + pd.Timedelta(days=1)
            - pd.Timedelta(1, "ns")
        )
    if end_ts < start_ts:
        raise ValueError("end_date must be >= start_date")
    return start_ts, end_ts


def _mark_rank_exits(
    *,
    prev_day: pd.Timestamp,
    cfg: BacktestConfig,
    candidate_matrices: _RollingCandidateMatrices,
    slot_states: dict[int, _SlotState | None],
    warnings: list[str],
) -> None:
    rows, day_warnings = _candidate_rows_for_day(
        prev_day,
        candidate_matrices,
        exclude=set(),
        limit=int(cfg.rank_universe_size),
    )
    warnings.extend(day_warnings)
    top = {str(row["ticker"]) for row in rows}
    for state in slot_states.values():
        if state is not None and not state.rank_exit:
            state.rank_exit = (
                state.ticker not in top
                and pd.Timestamp(state.signal_date) < prev_day
                and pd.Timestamp(state.entry_date) <= prev_day
            )


class _DailyRankingSource:
    def __init__(
        self,
        *,
        candidate_matrices: _RollingCandidateMatrices,
        bars_by_tv: dict[str, pd.DataFrame],
        cfg: BacktestConfig,
        exit_ast,
        fill_model: FillModel,
        portfolio: Portfolio,
        slot_states: dict[int, _SlotState | None],
        slot_bars: dict[int, pd.DataFrame],
        end_ts: pd.Timestamp,
        selection_rows: list[dict],
        warnings: list[str],
        exit_signals: dict[str, pd.Series | str],
        frame_caches: dict[str, _FrameCache],
        master_dates: tuple[pd.Timestamp, ...] = (),
    ) -> None:
        self.candidate_matrices = candidate_matrices
        self.bars_by_tv = bars_by_tv
        self.cfg = cfg
        self.exit_ast = exit_ast
        self.fill_model = fill_model
        self.portfolio = portfolio
        self.slot_states = slot_states
        self.slot_bars = slot_bars
        self.end_ts = end_ts
        self.selection_rows = selection_rows
        self.warnings = warnings
        self._day_count = 0
        self._prev_day: pd.Timestamp | None = None
        self._last_day: pd.Timestamp | None = (
            pd.Timestamp(master_dates[-1]) if master_dates else None
        )
        self._calendar_sessions: pd.DatetimeIndex | None = (
            calendar_sessions_for(master_dates) if master_dates else None
        )
        self.pending_entry_orders: dict[int, PendingEntryOrder] = {}
        self._warned_exit_failures: set[str] = set()
        self._bar_idx = -1
        self._trades_seen = 0
        self._stop_barred_until: dict[str, int] = {}
        self._entries_opened = 0
        self._stop_barred_until_entries: dict[str, int] = {}
        self._stop_recovery_price: dict[str, float] = {}
        exit_signal_values = {
            ticker: np.asarray(signal.to_numpy(), dtype=bool)
            for ticker, signal in exit_signals.items()
            if not isinstance(signal, str)
        }
        self.caches = _RunCaches(
            exit_signals=dict(exit_signals),
            exit_signal_values=exit_signal_values,
            frames=frame_caches,
            market_index=pd.DatetimeIndex(master_dates) if cfg.intraday_only else None,
        )

    def _fill_pending(self, day: pd.Timestamp, *, at_close: bool) -> None:
        filled = fill_pending_entries(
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
        for order in filled:
            if self.cfg.entry_order_type != "limit":
                continue
            bars = self.bars_by_tv[order.ticker]
            self.selection_rows.append(
                {
                    "ticker": order.ticker,
                    "signal_date": order.signal_date,
                    "as_of_close": float(bars["close"].iloc[order.signal_idx]),
                    "as_of_volume": float(bars["volume"].iloc[order.signal_idx]),
                    "as_of_dollar_vol": float(
                        self.candidate_matrices.dollar_vol_np[
                            self.candidate_matrices.row_by_day[
                                pd.Timestamp(order.signal_date)
                            ],
                            self.candidate_matrices.col_by_ticker[order.ticker],
                        ]
                    ),
                    "rank": order.rank,
                    "role": "active",
                }
            )

    def _note_stop_exits(self) -> None:
        cooldown = int(self.cfg.stop_reentry_cooldown)
        block_entries = int(self.cfg.stop_reentry_block_entries)
        trades = self.portfolio.closed_trades()
        for trade in trades[self._trades_seen :]:
            if trade.exit_reason != "stop":
                continue
            if block_entries:
                self._stop_barred_until_entries[trade.ticker] = (
                    self._entries_opened + block_entries
                )
            if self.cfg.stop_reentry_require_recovery:
                self._stop_recovery_price[trade.ticker] = float(trade.exit_price)
            if cooldown:
                # A signal on bar t fills on bar t + 1, so barring signals on
                # the exit bar through t + cooldown - 1 keeps the ticker out
                # of the book for the ``cooldown`` bars after the exit.
                self._stop_barred_until[trade.ticker] = self._bar_idx + cooldown - 1
        self._trades_seen = len(trades)

    def _stop_barred(self) -> set[str]:
        return {
            ticker
            for ticker, last in self._stop_barred_until.items()
            if self._bar_idx <= last
        } | {
            ticker
            for ticker, needed in self._stop_barred_until_entries.items()
            if self._entries_opened < needed
        }

    def before_exits(self, day: pd.Timestamp) -> None:
        self._bar_idx += 1
        self._fill_pending(day, at_close=False)
        if self.cfg.rank_exit_every is not None:
            self._day_count += 1
            if (
                self._day_count % int(self.cfg.rank_exit_every) == 0
                and self._prev_day is not None
            ):
                _mark_rank_exits(
                    prev_day=self._prev_day,
                    cfg=self.cfg,
                    candidate_matrices=self.candidate_matrices,
                    slot_states=self.slot_states,
                    warnings=self.warnings,
                )
        self._prev_day = day

    def after_exits(self, day: pd.Timestamp, freed: list[FreedSlot]) -> None:
        cfg = self.cfg
        portfolio = self.portfolio
        self._fill_pending(day, at_close=True)
        self._note_stop_exits()
        slot_states = self.slot_states
        free_slots: list[int] = [
            slot_id
            for slot_id, state in slot_states.items()
            if state is None and slot_id not in self.pending_entry_orders
        ]

        if not free_slots:
            return

        needs_marked = sizing_needs_marked_equity(
            cfg.sizing_rule, portfolio.compounding
        )
        current_equity = (
            marked_portfolio_equity(portfolio, self.bars_by_tv, day)
            if needs_marked
            else None
        )

        active_tickers = _active_or_pending_tickers(slot_states)
        active_tickers.update(
            order.ticker for order in self.pending_entry_orders.values()
        )
        rank_exclude = set(active_tickers) | self._stop_barred()

        batch_size = max(len(free_slots), int(cfg.top), 8)
        candidate_offset = 0
        candidate_queue: deque[dict] = deque()
        candidates_exhausted = False
        day_ranking: _DayRanking | None = None

        def fill_candidate_queue() -> None:
            nonlocal candidate_offset, candidates_exhausted, day_ranking
            if candidate_queue or candidates_exhausted:
                return
            if day_ranking is None:
                day_ranking, day_warnings = _ranked_candidates_for_day(
                    day,
                    self.candidate_matrices,
                    exclude=rank_exclude,
                )
                self.warnings.extend(day_warnings)
            candidates = (
                []
                if day_ranking is None
                else _materialize_candidate_rows(
                    day_ranking,
                    self.candidate_matrices,
                    limit=batch_size,
                    offset=candidate_offset,
                )
            )
            candidate_queue.extend(candidates)
            candidate_offset += len(candidates)
            candidates_exhausted = len(candidates) < batch_size

        total_free_slots = len(free_slots)
        for slot_id in free_slots:
            opened = False
            while not opened:
                fill_candidate_queue()
                if not candidate_queue:
                    break
                row = candidate_queue.popleft()
                ticker = str(row["ticker"])
                if ticker in active_tickers:
                    continue
                recovery = self._stop_recovery_price.get(ticker)
                if recovery is not None:
                    if float(row["as_of_close"]) <= recovery:
                        continue
                    del self._stop_recovery_price[ticker]
                bars = self.bars_by_tv.get(ticker)
                if bars is None or bars.empty:
                    continue
                cached_exit = self.caches.exit_signals.get(ticker)
                if isinstance(cached_exit, str):
                    if ticker not in self._warned_exit_failures:
                        self._warned_exit_failures.add(ticker)
                        warning = f"{ticker}: {cached_exit}"
                        if warning not in self.warnings:
                            self.warnings.append(warning)
                    continue
                entry_budget = entry_budget_for(
                    cfg,
                    portfolio,
                    bars,
                    int(row["signal_idx"]),
                    current_equity=current_equity,
                    free_slots=total_free_slots,
                    series_cache=self.caches.frame(ticker, bars).sizing_series,
                    warnings=self.warnings,
                    ticker=ticker,
                )
                if entry_budget <= 0:
                    continue
                signal_price = float(row["as_of_close"])
                if "raw_close" in bars.columns:
                    raw_val = float(bars["raw_close"].iloc[int(row["signal_idx"])])
                    if np.isfinite(raw_val) and raw_val > 0.0:
                        signal_price = raw_val
                if (
                    cfg.market.lower() == "india"
                    and affordable_buy_shares(
                        portfolio.cost_model,
                        signal_reference_price(signal_price, cfg),
                        entry_budget,
                        whole_shares=True,
                    )
                    <= 0
                ):
                    continue
                self.pending_entry_orders[slot_id] = PendingEntryOrder(
                    ticker=ticker,
                    signal_idx=int(row["signal_idx"]),
                    rank=int(row["rank"]),
                    signal_date=_bar_label(day, cfg),
                )
                active_tickers.add(ticker)
                self._entries_opened += 1
                opened = True
                if cfg.entry_order_type == "limit":
                    continue
                self.selection_rows.append(
                    {
                        "ticker": ticker,
                        "signal_date": _bar_label(day, cfg),
                        "as_of_close": row["as_of_close"],
                        "as_of_volume": row["as_of_volume"],
                        "as_of_dollar_vol": row["as_of_dollar_vol"],
                        "rank": row["rank"],
                        "role": "active",
                    }
                )
                opened = True


def _assemble_results(
    *,
    portfolio: Portfolio,
    master_dates: list[pd.Timestamp],
    bars_by_tv: dict[str, pd.DataFrame],
    cfg: BacktestConfig,
    benchmark: pd.Series,
    selection_rows: list[dict],
    warnings: list[str],
) -> BacktestResult:
    trades = portfolio.closed_trades()

    calendar = pd.DatetimeIndex(master_dates)
    comparison_issues: list[str] = []
    unresolved = portfolio.unresolved_holdings(
        calendar, bars_by_tv, warnings, comparison_issues
    )
    if cfg.membership_issue:
        comparison_issues.append(cfg.membership_issue)
        warnings.append(cfg.membership_issue)
    portfolio_curve = build_portfolio_curve(
        calendar,
        trades,
        bars_by_tv,
        cfg.initial_capital,
        price_adjustment=cfg.price_adjustment,
        unresolved=unresolved,
    )
    equity = portfolio_curve["equity"].rename(None)
    benchmark_aligned = benchmark.reindex(calendar, method="ffill").dropna()
    metrics = compute_metrics(
        equity,
        benchmark_aligned,
        trades,
        max(cfg.top, 1),
        periods_per_year=periods_per_year_for_interval(cfg.interval, cfg.market),
        risk_free_rate=float(cfg.risk_free_rate),
        benchmark_marks=benchmark.reindex(calendar),
        holdings_value=portfolio_curve["holdings_value"],
        unresolved=unresolved,
        withhold=bool(comparison_issues),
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

    selection = pd.DataFrame(
        selection_rows,
        columns=[
            "ticker",
            "signal_date",
            "as_of_close",
            "as_of_volume",
            "as_of_dollar_vol",
            "rank",
            "role",
        ],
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


def _historical_only_setting_warnings(cfg: BacktestConfig) -> list[str]:
    defaults = BacktestConfig.model_fields
    ignored = [
        name
        for name in (
            "reserve_multiple",
            "reinvest",
            "allow_reentry",
            "max_reentries",
            "evaluation_end",
        )
        if getattr(cfg, name) != defaults[name].default
    ]
    if not ignored:
        return []
    return [
        "rolling backtest ignores historical-only settings: "
        + ", ".join(ignored)
        + "; use the historical backtest to apply them"
    ]


def prepare_rolling_backtest(
    cfg: BacktestConfig,
    fetcher: PriceFetcher,
    *,
    start_date: date,
    end_date: date,
    earnings_blackout: dict[str, list[date]] | None = None,
    fundamental_fetcher: FundamentalFetcher | None = None,
    strict_signals: bool = False,
) -> PreparedRollingBacktest:
    if cfg.fundamentals_provider and fundamental_fetcher is None:
        raise ValueError("fundamentals_provider requires a resolved FundamentalFetcher")
    warnings: list[str] = _historical_only_setting_warnings(cfg)
    start_ts, end_ts = _window_bounds(cfg, start_date, end_date)

    signal_inputs = SignalPanelInputs.from_config(cfg)
    program = parse_signal_program(signal_inputs)
    panel = build_price_panel(
        PricePanelInputs.from_config(cfg),
        fetcher,
        entry_ast=program.entry_ast,
        exit_ast=program.exit_ast,
        lookback=program.lookback,
        start_ts=start_ts,
        end_ts=end_ts,
        warnings=warnings,
        fundamental_fetcher=fundamental_fetcher,
    )
    signals = build_signal_panel(
        signal_inputs,
        panel,
        program=program,
        start_ts=start_ts,
        end_ts=end_ts,
        warnings=warnings,
        earnings_blackout=earnings_blackout,
        strict_signals=strict_signals,
    )

    early_result: BacktestResult | None = None
    if signals.candidate_matrices is None:
        early_result = no_trades_result(
            cfg,
            calendar=pd.bdate_range(start_ts, end_ts),
            benchmark=panel.benchmark,
            warnings=warnings + ["no trading days with price data in rolling window"],
        )
    prepared_warnings = (
        tuple(early_result.warnings) if early_result is not None else tuple(warnings)
    )
    frame_caches: dict[str, _FrameCache] = {}
    return PreparedRollingBacktest(
        config_fingerprint=_preparation_fingerprint(cfg),
        start_ts=start_ts,
        end_ts=end_ts,
        master_dates=tuple(panel.master_dates),
        candidate_matrices=signals.candidate_matrices,
        bars_by_tv=panel.bars_by_tv,
        benchmark=panel.benchmark,
        exit_ast=program.exit_ast,
        exit_signals=signals.exit_signals,
        frame_caches=frame_caches,
        warnings=prepared_warnings,
        early_result=early_result,
    )


def run_prepared_rolling_backtest(
    prepared: PreparedRollingBacktest,
    cfg: BacktestConfig,
) -> BacktestResult:
    if not prepared.supports(cfg):
        raise ValueError(
            "configuration changes prepared-data fields; build a new "
            "PreparedRollingBacktest"
        )
    warnings = list(prepared.warnings)
    warnings.extend(execution_warnings(cfg, prepared.bars_by_tv))
    cost_warning = zero_cost_warning(cfg)
    if cost_warning is not None and cost_warning not in warnings:
        warnings.append(cost_warning)
    if prepared.early_result is not None:
        return no_trades_result(
            cfg,
            calendar=prepared.early_result.equity_curve.index,
            benchmark=prepared.benchmark,
            warnings=warnings,
        )

    assert prepared.candidate_matrices is not None
    book = open_book(cfg, warnings=warnings)

    source = _DailyRankingSource(
        candidate_matrices=prepared.candidate_matrices,
        bars_by_tv=prepared.bars_by_tv,
        cfg=cfg,
        exit_ast=prepared.exit_ast,
        fill_model=book.fill_model,
        portfolio=book.portfolio,
        slot_states=book.slot_states,
        slot_bars=book.slot_bars,
        end_ts=prepared.end_ts,
        selection_rows=book.selection_rows,
        warnings=warnings,
        exit_signals=prepared.exit_signals,
        frame_caches=prepared.frame_caches,
        master_dates=prepared.master_dates,
    )
    run_day_loop(prepared.master_dates, book.day_loop, source)

    _force_close_open_slots(
        slot_states=book.slot_states,
        slot_bars=book.slot_bars,
        cfg=cfg,
        portfolio=book.portfolio,
        end_ts=prepared.end_ts,
        fill_model=book.fill_model,
        exit_day=prepared.master_dates[-1] if prepared.master_dates else None,
    )

    return _assemble_results(
        portfolio=book.portfolio,
        master_dates=list(prepared.master_dates),
        bars_by_tv=prepared.bars_by_tv,
        cfg=cfg,
        benchmark=prepared.benchmark,
        selection_rows=book.selection_rows,
        warnings=warnings,
    )


def run_rolling_backtest(
    cfg: BacktestConfig,
    fetcher: PriceFetcher,
    *,
    start_date: date,
    end_date: date,
    earnings_blackout: dict[str, list[date]] | None = None,
    fundamental_fetcher: FundamentalFetcher | None = None,
) -> BacktestResult:
    prepared = prepare_rolling_backtest(
        cfg,
        fetcher,
        start_date=start_date,
        end_date=end_date,
        earnings_blackout=earnings_blackout,
        fundamental_fetcher=fundamental_fetcher,
    )
    return run_prepared_rolling_backtest(prepared, cfg)
