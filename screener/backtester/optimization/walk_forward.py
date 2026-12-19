from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from screener.backtester.data import (
    PriceFetcher,
    apply_splits_only_adjustment,
    close_series_from_panel,
    fetch_benchmark,
    warn_unadjustable_fmp_frames,
)
from screener.backtester.metrics import (
    compute_cost_metrics,
    compute_metrics,
    periods_per_year_for_interval,
    position_count,
)
from screener.backtester.models import BacktestConfig, BacktestResult, Trade
from screener.backtester.fundamentals import FundamentalFetcher
from screener.backtester.optimization.grid import (
    GridSearchResult,
    grid_search,
    fundamental_execution_kwargs,
    parameter_combinations,
    validate_optimization_grid,
)
from screener.backtester.optimization.metrics import optimization_metrics
from screener.backtester.rolling_simulation import run_rolling_backtest


class RiskFreeHurdleAmbiguity(ValueError): ...


FOLD_BOUNDARY_POLICY = "close_flat_at_fold_boundary_with_configured_costs"
CAPITAL_POLICY = "carry_ending_capital_restart_flat"
SUPPORTED_INTERVAL = "1d"
WINDOW_LENGTH_UNIT = "calendar_days"
ENGINE_SAME_BAR_DEPENDENCY = "PR156"

OOS_EVIDENCE_CRITERIA = (
    "Out-of-sample evidence requires: (1) every generated fold has a finite "
    "error-free eligible train score (NaN/inf and trade_count < max(1, min_trades) "
    "rejected; a missing eligible fold counts as insufficient); (2) combined OOS "
    "test trades >= max(1, min_trades); (3) positive finite chronological OOS "
    "equity with at least 2 returns; (4) selected OOS objective is present and "
    "finite. These are minimum data-integrity checks, not statistical proof of "
    "alpha or live-trading approval. Daily interval only; train/test/step lengths "
    "are calendar days. Each fold force-closes flat at the test boundary."
)

HOLDING_PERIOD_FIT_WARNING_PREFIX = "holding period may not fit test fold: "


class WalkForwardWindow(BaseModel):
    model_config = ConfigDict(frozen=True)

    train_start: date
    train_end: date
    test_start: date
    test_end: date


class WalkForwardResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    window: WalkForwardWindow
    best_train: GridSearchResult
    test_metrics: dict[str, float]
    test_trade_count: int


class WalkForwardSummary(BaseModel):
    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    windows: list[WalkForwardResult]
    stability_score: float
    aggregate_metrics: dict[str, float]
    overfit_flag: bool
    train_test_score_ratio: float
    oos_trades: tuple[Trade, ...] = Field(default=(), exclude=True)
    oos_equity: pd.Series | None = Field(default=None, exclude=True)
    insufficient_data: bool = False
    evidence: dict[str, Any] = Field(default_factory=dict)
    fold_boundary_policy: str = FOLD_BOUNDARY_POLICY
    capital_policy: str = CAPITAL_POLICY


def generate_walk_forward_windows(
    start_date: date,
    end_date: date,
    *,
    train_days: int,
    test_days: int,
    step_days: int | None = None,
    embargo_days: int = 0,
) -> list[WalkForwardWindow]:
    if train_days <= 0 or test_days <= 0:
        raise ValueError("train_days and test_days must be positive")
    if embargo_days < 0:
        raise ValueError("embargo_days must be non-negative")
    if step_days is None:
        step = test_days
    else:
        step = step_days
    if step <= 0:
        raise ValueError("step_days must be positive")
    windows: list[WalkForwardWindow] = []
    cursor = pd.Timestamp(start_date)
    final = pd.Timestamp(end_date)
    while True:
        train_start = cursor
        train_end = train_start + pd.Timedelta(days=train_days - 1)
        test_start = train_end + pd.Timedelta(days=1 + embargo_days)
        test_end = test_start + pd.Timedelta(days=test_days - 1)
        if test_end > final:
            break
        windows.append(
            WalkForwardWindow(
                train_start=train_start.date(),
                train_end=train_end.date(),
                test_start=test_start.date(),
                test_end=test_end.date(),
            )
        )
        cursor = cursor + pd.Timedelta(days=step)
    _assert_non_overlapping_test_windows(windows)
    return windows


def _assert_non_overlapping_test_windows(windows: list[WalkForwardWindow]) -> None:
    for prev, curr in zip(windows, windows[1:]):
        if curr.test_start <= prev.test_end:
            raise ValueError(
                "overlapping walk-forward test windows are not allowed: "
                f"{prev.test_start}..{prev.test_end} overlaps "
                f"{curr.test_start}..{curr.test_end}"
            )


def _parameter_stability(param_sets: list[dict[str, Any]]) -> float:
    if len(param_sets) <= 1:
        return 1.0
    scores: list[float] = []
    keys = sorted({key for params in param_sets for key in params})
    for key in keys:
        values = [params.get(key) for params in param_sets]
        numeric = [float(v) for v in values if isinstance(v, (int, float))]
        if len(numeric) == len(values):
            arr = np.array(numeric, dtype=float)
            denom = max(float(np.mean(np.abs(arr))), 1e-9)
            scores.append(max(0.0, 1.0 - float(np.std(arr) / denom)))
        else:
            unique = len(set(values))
            scores.append(1.0 - ((unique - 1) / max(len(values) - 1, 1)))
    return float(np.mean(scores)) if scores else 1.0


def evidence_trade_floor(min_trades: int) -> int:
    return max(1, int(min_trades))


_POS_INF_ELIGIBLE_METRICS = frozenset({"calmar", "sortino"})


def _valid_objective(value: Any, *, allow_pos_inf: bool = True) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(number) or number == float("-inf"):
        return None
    if not allow_pos_inf and not math.isfinite(number):
        return None
    return number


def _finite_objective(value: Any) -> float | None:
    return _valid_objective(value, allow_pos_inf=False)


def train_result_eligible(
    result: GridSearchResult, *, min_trades: int = 1, allow_pos_inf: bool = False
) -> bool:
    if result.error is not None:
        return False
    if int(result.trade_count) < evidence_trade_floor(min_trades):
        return False
    return _valid_objective(result.score, allow_pos_inf=allow_pos_inf) is not None


def oos_evidence_adequate(
    *,
    equity: pd.Series | None,
    trade_count: int,
    min_trades: int,
    missing_eligible_folds: int,
    generated_folds: int,
    oos_objective: float | None = None,
    ruined: bool = False,
    allow_pos_inf: bool = False,
) -> bool:
    if generated_folds <= 0:
        return False
    if missing_eligible_folds > 0:
        return False
    if trade_count < evidence_trade_floor(min_trades):
        return False
    if _valid_objective(oos_objective, allow_pos_inf=allow_pos_inf) is None:
        return False
    if equity is None or equity.empty:
        return False
    values = equity.to_numpy(dtype=float)
    if values.size < 3:
        return False
    if not np.isfinite(values).all():
        return False
    if not ruined and (values <= 0.0).any():
        return False
    return True


def require_daily_walk_forward_scope(
    cfg: BacktestConfig,
    parameter_grid: dict[str, list[Any]] | None = None,
) -> None:
    if cfg.interval != SUPPORTED_INTERVAL:
        raise ValueError(
            "walk-forward supports daily interval '1d' only "
            f"(got {cfg.interval!r}); train/test/step lengths are calendar days"
        )
    if parameter_grid and "interval" in parameter_grid:
        bad = [v for v in parameter_grid["interval"] if v != SUPPORTED_INTERVAL]
        if bad:
            raise ValueError(
                "walk-forward rejects non-daily parameter_grid interval values "
                f"{bad!r}; daily '1d' only"
            )


def _hold_values_from_grid(parameter_grid: dict[str, list[Any]]) -> list[int]:
    values: list[int] = []
    for raw in parameter_grid.get("hold") or ():
        if raw is None:
            continue
        try:
            hold = int(raw)
        except (TypeError, ValueError):
            continue
        if hold >= 1:
            values.append(hold)
    return values


def holding_period_fold_warnings(
    parameter_grid: dict[str, list[Any]],
    *,
    test_days: int,
    selected_holds: list[int] | None = None,
) -> list[str]:
    if test_days <= 0:
        return []
    holds = list(selected_holds or ())
    holds.extend(_hold_values_from_grid(parameter_grid))
    if not holds:
        return []
    max_hold = max(holds)
    max_sessions = (test_days // 7) * 5 + min(test_days % 7, 5)
    if max_hold < max_sessions:
        return []
    return [
        (
            f"{HOLDING_PERIOD_FIT_WARNING_PREFIX}"
            f"max hold={max_hold} sessions vs test_days={test_days} calendar days "
            f"(at most {max_sessions} weekdays, fewer with holidays); "
            f"folds use {FOLD_BOUNDARY_POLICY} so long holds cannot behave normally"
        )
    ]


def _fetch_walk_forward_benchmark(
    cfg: BacktestConfig,
    start_date: date,
    end_date: date,
    fetcher: PriceFetcher,
) -> pd.Series:
    if cfg.price_adjustment == "splits_only":
        panel = fetcher.fetch([cfg.benchmark], start_date, end_date)
        warn_unadjustable_fmp_frames(panel)
        panel = apply_splits_only_adjustment(panel)
        return close_series_from_panel(panel, cfg.benchmark)
    return fetch_benchmark(cfg.benchmark, start_date, end_date, fetcher)


def _session_calendar(
    fetcher: PriceFetcher,
    cfg: BacktestConfig,
    start_date: date,
    end_date: date,
) -> pd.DatetimeIndex:
    series = fetch_benchmark(cfg.benchmark, start_date, end_date, fetcher)
    if not series.empty:
        return pd.DatetimeIndex(pd.DatetimeIndex(series.index).normalize().unique())
    return pd.DatetimeIndex(pd.bdate_range(start_date, end_date))


def _oos_anchor_timestamp(
    calendar: pd.DatetimeIndex,
    first_test_start: pd.Timestamp,
) -> tuple[pd.Timestamp, bool]:
    prior = calendar[calendar < first_test_start]
    if len(prior):
        return pd.Timestamp(prior[-1]), False
    synthetic = pd.Timestamp(first_test_start) - pd.offsets.BDay(1)
    return pd.Timestamp(synthetic), True


def _prepare_daily_equity(equity: pd.Series) -> pd.Series:
    if equity.empty:
        return equity.astype(float)
    out = equity.astype(float).copy()
    idx = pd.DatetimeIndex(out.index)
    if idx.has_duplicates:
        raise ValueError("fold equity curve has duplicated timestamps")
    if not bool(idx.is_monotonic_increasing):
        raise ValueError("fold equity curve is not monotonic increasing")
    out.index = idx
    return out


def _append_idle_cash(
    pieces: list[pd.Series],
    *,
    calendar: pd.DatetimeIndex,
    after: pd.Timestamp,
    until: pd.Timestamp,
    capital: float,
) -> pd.Timestamp:
    idle_idx = calendar[(calendar > after) & (calendar < until)]
    if len(idle_idx) == 0:
        return after
    pieces.append(pd.Series(float(capital), index=idle_idx, dtype=float))
    return pd.Timestamp(idle_idx[-1])


def _append_idle_range(
    pieces: list[pd.Series],
    *,
    calendar: pd.DatetimeIndex,
    start: pd.Timestamp,
    end: pd.Timestamp,
    after: pd.Timestamp | None,
    capital: float,
) -> pd.Timestamp | None:
    idle_idx = calendar[(calendar >= start) & (calendar <= end)]
    if after is not None:
        idle_idx = idle_idx[idle_idx > after]
    if len(idle_idx) == 0:
        return after
    pieces.append(pd.Series(float(capital), index=idle_idx, dtype=float))
    return pd.Timestamp(idle_idx[-1])


def _combine_equity_pieces(pieces: list[pd.Series]) -> pd.Series:
    if not pieces:
        return pd.Series(dtype=float)
    combined = pd.concat(pieces)
    if combined.index.has_duplicates:
        raise ValueError("combined OOS equity has duplicated timestamps")
    if not bool(combined.index.is_monotonic_increasing):
        raise ValueError("combined OOS equity is not monotonic increasing")
    return pd.Series(combined.astype(float))


def _aggregate_trial_count(
    results: list[WalkForwardResult],
    *,
    n_combos: int,
    n_trials_effective: int | None,
) -> int:
    fallback_per_fold = (
        max(int(n_trials_effective), 1)
        if n_trials_effective is not None
        else max(int(n_combos), 1)
    )
    if not results:
        return fallback_per_fold
    fold_counts: list[int] = []
    any_multi = fallback_per_fold >= 2
    for result in results:
        recorded = result.best_train.metrics.get("dsr_trials")
        parsed: int | None = None
        if recorded is not None:
            try:
                value = float(recorded)
            except (TypeError, ValueError):
                value = float("nan")
            if math.isfinite(value) and value >= 1:
                parsed = int(round(value))
        if parsed is not None:
            if parsed >= 2:
                any_multi = True
            fold_counts.append(parsed)
        else:
            fold_counts.append(fallback_per_fold)
    if not any_multi:
        return 1
    return max(max(fold_counts), 1)


def _empirical_sr_trial_std(fold_sharpes: Sequence[Sequence[float]]) -> float | None:
    ss_within = 0.0
    dof = 0
    all_sharpes: list[float] = []
    for sharpes in fold_sharpes:
        finite = [float(s) for s in sharpes if math.isfinite(float(s))]
        all_sharpes.extend(finite)
        if len(finite) >= 2:
            arr = np.asarray(finite, dtype=float)
            mean = float(arr.mean())
            ss_within += float(np.sum((arr - mean) ** 2))
            dof += len(finite) - 1
    if dof >= 1:
        std = math.sqrt(ss_within / dof)
        return std if math.isfinite(std) else None
    if len(all_sharpes) >= 2:
        std = float(np.std(all_sharpes, ddof=1))
        return std if math.isfinite(std) else None
    return None


def _annualize_total_return(total_return: float, bars: int) -> float:
    if not math.isfinite(total_return):
        return total_return
    if total_return <= -1.0:
        return -1.0
    years = max(bars / 252.0, 1e-9)
    try:
        return float((1.0 + total_return) ** (1.0 / years) - 1.0)
    except OverflowError:
        return float("inf") if total_return > 0.0 else -1.0


def matched_horizon_scores(
    results: Sequence[WalkForwardResult],
    aggregate_metrics: Mapping[str, float],
    *,
    metric: str,
    oos_equity: pd.Series | None = None,
) -> tuple[float, float | None]:
    if metric != "total_return":
        allow_pos_inf = metric in _POS_INF_ELIGIBLE_METRICS
        if results:
            scores = [float(r.best_train.score) for r in results]
            if allow_pos_inf and any(math.isinf(s) and s > 0 for s in scores):
                train_avg = float("inf")
            else:
                finite_scores = [s for s in scores if math.isfinite(s)]
                train_avg = float(np.mean(finite_scores)) if finite_scores else 0.0
        else:
            train_avg = 0.0
        return train_avg, _valid_objective(
            aggregate_metrics.get(metric), allow_pos_inf=allow_pos_inf
        )

    train_rates: list[float] = []
    for item in results:
        cagr = _finite_objective(item.best_train.metrics.get("cagr"))
        if cagr is not None:
            train_rates.append(cagr)
        else:
            bars = max(
                len(pd.bdate_range(item.window.train_start, item.window.train_end)) - 1,
                1,
            )
            train_rates.append(
                _annualize_total_return(float(item.best_train.score), bars)
            )
    train_avg = float(np.mean(train_rates)) if train_rates else 0.0

    oos_cagr = _finite_objective(aggregate_metrics.get("cagr"))
    if oos_cagr is None:
        oos_total = _finite_objective(aggregate_metrics.get("total_return"))
        if oos_total is not None:
            if oos_equity is not None and len(oos_equity) >= 2:
                oos_bars = len(oos_equity) - 1
            else:
                oos_bars = max(
                    sum(
                        max(
                            len(pd.bdate_range(r.window.test_start, r.window.test_end))
                            - 1,
                            1,
                        )
                        for r in results
                    ),
                    1,
                )
            oos_cagr = _annualize_total_return(oos_total, oos_bars)
    return train_avg, oos_cagr


def _sum_fold_fee_metrics(
    results: list[WalkForwardResult],
) -> dict[str, float]:
    fees_paid: dict[str, float] = {}
    for result in results:
        for key, value in result.test_metrics.items():
            if key.startswith("fee_") and key not in {
                "fees_pct_capital",
                "fees_pct_net_pnl",
            }:
                name = key[len("fee_") :]
                fees_paid[name] = fees_paid.get(name, 0.0) + float(value)
            elif key == "total_fees" and not any(
                k.startswith("fee_")
                and k not in {"fees_pct_capital", "fees_pct_net_pnl"}
                for k in result.test_metrics
            ):
                fees_paid["total"] = fees_paid.get("total", 0.0) + float(value)
    return fees_paid


def walk_forward_optimize(
    cfg: BacktestConfig,
    fetcher: PriceFetcher,
    parameter_grid: dict[str, list[Any]],
    *,
    start_date: date,
    end_date: date,
    train_days: int,
    test_days: int,
    step_days: int | None = None,
    embargo_days: int = 0,
    metric: str = "sharpe",
    min_trades: int = 1,
    max_workers: int | None = None,
    cache_path: Path | str | None = None,
    overfit_ratio: float = 2.0,
    experiment_id: str | None = None,
    trial_db_path: Path | str | None = None,
    n_trials_effective: int | None = None,
    fundamental_fetcher: FundamentalFetcher | None = None,
) -> WalkForwardSummary:
    require_daily_walk_forward_scope(cfg, parameter_grid)
    validate_optimization_grid(
        cfg, parameter_grid, fundamental_fetcher=fundamental_fetcher
    )
    trade_floor = evidence_trade_floor(min_trades)
    windows = generate_walk_forward_windows(
        start_date,
        end_date,
        train_days=train_days,
        test_days=test_days,
        step_days=step_days,
        embargo_days=embargo_days,
    )
    if len(windows) > 1 and len(set(parameter_grid.get("risk_free_rate", []))) > 1:
        raise RiskFreeHurdleAmbiguity(
            "Walk-forward aggregate risk_free_rate is ambiguous: a multi-value "
            "risk_free_rate sweep can select hurdles that vary across folds; "
            "use a constant hurdle"
        )
    results: list[WalkForwardResult] = []
    fold_trial_sharpes: list[list[float]] = []
    selected_hurdles: set[float] = set()
    oos_trades: list[Trade] = []
    equity_pieces: list[pd.Series] = []
    missing_eligible_folds = 0
    skipped_fold_details: list[dict[str, Any]] = []
    initial_capital = float(cfg.initial_capital)
    capital = initial_capital
    ruined = False
    last_equity_ts: pd.Timestamp | None = None
    oos_anchor: dict[str, Any] | None = None
    calendar = _session_calendar(fetcher, cfg, start_date, end_date)
    n_combos = len(parameter_combinations(parameter_grid))

    for idx, window in enumerate(windows):
        if capital <= 0.0:
            ruined = True
            last_equity_ts = _append_idle_range(
                equity_pieces,
                calendar=calendar,
                start=pd.Timestamp(window.test_start),
                end=pd.Timestamp(windows[-1].test_end),
                after=last_equity_ts,
                capital=0.0,
            )
            break
        window_cache = None
        if cache_path:
            base = Path(cache_path)
            window_cache = base.with_name(f"{base.stem}_wf_{idx}{base.suffix}")
        ranked = grid_search(
            cfg,
            fetcher,
            parameter_grid,
            metric=metric,
            top_n=n_combos,
            min_trades=trade_floor,
            max_workers=max_workers,
            cache_path=window_cache,
            runner="rolling",
            start_date=window.train_start,
            end_date=window.train_end,
            experiment_id=(
                f"{experiment_id}::train:{window.train_start}:{window.train_end}"
                if experiment_id is not None
                else None
            ),
            trial_db_path=trial_db_path,
            n_trials_effective=n_trials_effective,
            **fundamental_execution_kwargs(fundamental_fetcher),
        )
        fold_sharpes = [
            float(row.metrics["sharpe"])
            for row in ranked
            if row.error is None
            and "sharpe" in row.metrics
            and math.isfinite(float(row.metrics["sharpe"]))
        ]
        if fold_sharpes:
            fold_trial_sharpes.append(fold_sharpes)
        allow_pos_inf = metric in _POS_INF_ELIGIBLE_METRICS
        best = next(
            (
                row
                for row in ranked
                if train_result_eligible(
                    row, min_trades=min_trades, allow_pos_inf=allow_pos_inf
                )
            ),
            ranked[0] if ranked else None,
        )
        test_start_ts = pd.Timestamp(window.test_start)
        test_end_ts = pd.Timestamp(window.test_end)

        if oos_anchor is None and windows:
            anchor_ts, synthetic = _oos_anchor_timestamp(calendar, test_start_ts)
            equity_pieces.append(
                pd.Series([initial_capital], index=pd.DatetimeIndex([anchor_ts]))
            )
            last_equity_ts = anchor_ts
            oos_anchor = {
                "timestamp": str(anchor_ts.date()),
                "equity": initial_capital,
                "synthetic": synthetic,
                "note": (
                    "synthetic previous business day; no prior benchmark session"
                    if synthetic
                    else "previous benchmark session before first test boundary"
                ),
            }
        elif last_equity_ts is not None:
            last_equity_ts = _append_idle_cash(
                equity_pieces,
                calendar=calendar,
                after=last_equity_ts,
                until=test_start_ts,
                capital=capital,
            )

        if best is None or not train_result_eligible(
            best, min_trades=min_trades, allow_pos_inf=allow_pos_inf
        ):
            missing_eligible_folds += 1
            skipped_score: float | None
            if best is None:
                skipped_score = None
            else:
                try:
                    raw_score = float(best.score)
                    skipped_score = raw_score if math.isfinite(raw_score) else None
                except (TypeError, ValueError):
                    skipped_score = None
            skipped_fold_details.append(
                {
                    "window": window.model_dump(mode="json"),
                    "reason": "no_finite_eligible_train_score",
                    "train_score": skipped_score,
                    "train_trade_count": None if best is None else best.trade_count,
                    "train_error": None if best is None else best.error,
                }
            )
            last_equity_ts = _append_idle_range(
                equity_pieces,
                calendar=calendar,
                start=test_start_ts,
                end=test_end_ts,
                after=last_equity_ts,
                capital=capital,
            )
            continue

        test_cfg = cfg.validated_update(
            {**best.params, "initial_capital": float(capital)}
        )
        selected_hurdle = float(test_cfg.risk_free_rate)
        if selected_hurdles and selected_hurdle not in selected_hurdles:
            raise RiskFreeHurdleAmbiguity(
                "Walk-forward aggregate risk_free_rate is ambiguous: selected "
                "risk-free hurdles vary across folds; use a constant hurdle"
            )
        selected_hurdles.add(selected_hurdle)
        test_result = run_rolling_backtest(
            test_cfg,
            fetcher,
            start_date=window.test_start,
            end_date=window.test_end,
            **fundamental_execution_kwargs(fundamental_fetcher),
        )
        if not test_result.comparison_eligible:
            # The next fold requires cash. A stale mark cannot fund its entries.
            missing_eligible_folds += len(windows) - idx
            skipped_fold_details.append(
                {
                    "window": window.model_dump(mode="json"),
                    "reason": "unresolved_test_holdings"
                    if test_result.unresolved_holdings
                    else "ineligible_test_window",
                    "issues": test_result.comparison_issues,
                    "halted": True,
                }
            )
            break
        fold_equity = _prepare_daily_equity(test_result.equity_curve)
        if fold_equity.empty:
            last_equity_ts = _append_idle_range(
                equity_pieces,
                calendar=calendar,
                start=test_start_ts,
                end=test_end_ts,
                after=last_equity_ts,
                capital=capital,
            )
        else:
            first_bar = pd.Timestamp(fold_equity.index[0])
            last_equity_ts = _append_idle_range(
                equity_pieces,
                calendar=calendar,
                start=test_start_ts,
                end=first_bar - pd.Timedelta(days=1),
                after=last_equity_ts,
                capital=capital,
            )
            if last_equity_ts is not None and first_bar <= last_equity_ts:
                raise ValueError(
                    f"fold equity overlaps prior OOS timestamps at {first_bar.date()}"
                )
            equity_pieces.append(fold_equity)
            last_equity_ts = pd.Timestamp(fold_equity.index[-1])
            raw_end_capital = float(fold_equity.iloc[-1])
            if not math.isfinite(raw_end_capital) or raw_end_capital <= 0.0:
                capital = 0.0
                ruined = True
            else:
                capital = raw_end_capital
            last_equity_ts = _append_idle_range(
                equity_pieces,
                calendar=calendar,
                start=last_equity_ts + pd.Timedelta(days=1),
                end=test_end_ts,
                after=last_equity_ts,
                capital=capital,
            )

        fold_metrics = optimization_metrics(test_result)
        count = position_count(test_result.trades)
        oos_trades.extend(test_result.trades)
        results.append(
            WalkForwardResult(
                window=window,
                best_train=best,
                test_metrics=fold_metrics,
                test_trade_count=count,
            )
        )

    combined_equity = _combine_equity_pieces(equity_pieces)
    if windows and not combined_equity.empty:
        final_test_end = pd.Timestamp(windows[-1].test_end)
        combined_equity = combined_equity[combined_equity.index <= final_test_end]

    fold_tops = [
        int(result.best_train.params.get("top", cfg.top)) for result in results
    ]
    exposure_reason: str | None = None
    if not fold_tops:
        slot_count = max(int(cfg.top), 1)
    elif len(set(fold_tops)) == 1:
        slot_count = max(fold_tops[0], 1)
    else:
        slot_count = max(int(cfg.top), 1)
        exposure_reason = (
            "exposure unavailable: selected top varies across folds "
            f"{sorted(set(fold_tops))}"
        )

    benchmark = _fetch_walk_forward_benchmark(cfg, start_date, end_date, fetcher)
    if not combined_equity.empty and not benchmark.empty:
        benchmark_aligned = benchmark.reindex(
            combined_equity.index, method="ffill"
        ).dropna()
    elif not combined_equity.empty:
        benchmark_aligned = pd.Series(
            initial_capital,
            index=combined_equity.index,
            dtype=float,
        )
    else:
        benchmark_aligned = pd.Series(dtype=float)
    benchmark_marks = (
        benchmark.reindex(combined_equity.index)
        if not combined_equity.empty and not benchmark.empty
        else None
    )
    aggregate_trials = _aggregate_trial_count(
        results,
        n_combos=n_combos,
        n_trials_effective=n_trials_effective,
    )
    sr_trial_std = _empirical_sr_trial_std(fold_trial_sharpes)

    aggregate_hurdle = next(iter(selected_hurdles), float(cfg.risk_free_rate))
    if not combined_equity.empty:
        combined_metrics = compute_metrics(
            combined_equity,
            benchmark_aligned,
            list(oos_trades),
            slot_count,
            periods_per_year=periods_per_year_for_interval(SUPPORTED_INTERVAL),
            risk_free_rate=aggregate_hurdle,
            benchmark_marks=benchmark_marks,
        )
        if exposure_reason is not None:
            combined_metrics["exposure"] = float("nan")
        fees_paid = _sum_fold_fee_metrics(results)
        if fees_paid:
            net_pnl = float(sum(float(t.pnl) for t in oos_trades))
            combined_metrics.update(
                compute_cost_metrics(fees_paid, initial_capital, net_pnl)
            )
        aggregate = optimization_metrics(
            BacktestResult(
                config=cfg.validated_update({"risk_free_rate": aggregate_hurdle}),
                trades=list(oos_trades),
                equity_curve=combined_equity,
                benchmark_curve=benchmark_aligned,
                metrics=combined_metrics,
            ),
            n_trials=aggregate_trials,
            sr_trial_std_annual=sr_trial_std,
        )
    else:
        aggregate = {}

    params = [result.best_train.params for result in results]
    stability = _parameter_stability(params)
    allow_pos_inf = metric in _POS_INF_ELIGIBLE_METRICS
    oos_objective = _valid_objective(aggregate.get(metric), allow_pos_inf=allow_pos_inf)
    train_cmp, oos_cmp = matched_horizon_scores(
        results,
        aggregate,
        metric=metric,
        oos_equity=combined_equity if not combined_equity.empty else None,
    )
    if math.isinf(train_cmp) and train_cmp > 0:
        ratio = (
            1.0
            if (oos_cmp is not None and math.isinf(oos_cmp) and oos_cmp > 0)
            else 1.0 / 1e-9
        )
    elif train_cmp > 0 and oos_cmp is not None:
        if math.isinf(oos_cmp) and oos_cmp > 0:
            ratio = 0.0
        else:
            ratio = train_cmp / oos_cmp if abs(oos_cmp) >= 1e-9 else 1.0 / 1e-9
    else:
        ratio = 0.0
    overfit = train_cmp > 0 and (
        ratio >= overfit_ratio or (oos_cmp is not None and oos_cmp <= 0)
    )

    adequate = oos_evidence_adequate(
        equity=combined_equity if not combined_equity.empty else None,
        trade_count=position_count(oos_trades),
        min_trades=min_trades,
        missing_eligible_folds=missing_eligible_folds,
        generated_folds=len(windows),
        oos_objective=oos_objective,
        ruined=ruined,
        allow_pos_inf=allow_pos_inf,
    )
    selected_holds = [
        int(result.best_train.params["hold"])
        for result in results
        if result.best_train.params.get("hold") is not None
    ]
    hold_fit_warnings = holding_period_fold_warnings(
        parameter_grid,
        test_days=test_days,
        selected_holds=selected_holds,
    )
    evidence = {
        "criteria": OOS_EVIDENCE_CRITERIA,
        "generated_folds": len(windows),
        "eligible_folds": len(results),
        "missing_eligible_folds": missing_eligible_folds,
        "skipped_folds": skipped_fold_details,
        "oos_trade_count": position_count(oos_trades),
        "min_trades": min_trades,
        "trade_floor": trade_floor,
        "oos_equity_bars": int(len(combined_equity)),
        "oos_return_count": max(int(len(combined_equity)) - 1, 0),
        "oos_objective_metric": metric,
        "oos_objective_finite": oos_objective is not None,
        "adequate": adequate,
        "fold_boundary_policy": FOLD_BOUNDARY_POLICY,
        "capital_policy": CAPITAL_POLICY,
        "aggregate_risk_free_rate": aggregate_hurdle,
        "aggregate_dsr_trials": aggregate_trials if aggregate_trials > 1 else None,
        "aggregate_sr_trial_std_annual": sr_trial_std,
        "risk_free_policy": "selected_constant_hurdle_reject_varying_folds",
        "window_length_unit": WINDOW_LENGTH_UNIT,
        "train_days": train_days,
        "test_days": test_days,
        "step_days": step_days if step_days is not None else test_days,
        "embargo_days": embargo_days,
        "ruined": ruined,
        "interval": SUPPORTED_INTERVAL,
        "oos_anchor": oos_anchor,
        "exposure_unavailable_reason": exposure_reason,
        "engine_same_bar_dependency": ENGINE_SAME_BAR_DEPENDENCY,
        "holding_period_warnings": hold_fit_warnings,
        "experiment_id": experiment_id,
        "trial_register_scope": "isolated_training_periods",
    }

    return WalkForwardSummary(
        windows=results,
        stability_score=stability,
        aggregate_metrics=aggregate,
        overfit_flag=bool(overfit),
        train_test_score_ratio=ratio,
        oos_trades=tuple(oos_trades),
        oos_equity=combined_equity if not combined_equity.empty else None,
        insufficient_data=not adequate,
        evidence=evidence,
        fold_boundary_policy=FOLD_BOUNDARY_POLICY,
        capital_policy=CAPITAL_POLICY,
    )
