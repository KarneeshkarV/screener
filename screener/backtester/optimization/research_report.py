from __future__ import annotations

import math
import statistics
import time
from collections.abc import Callable, Sequence
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
from rich.console import Console
from rich.table import Table

from screener.backtester.bootstrap import BootstrapMethod, DEFAULT_BLOCKS
from screener.backtester.data import PriceFetcher
from screener.backtester.optimization.sensitivity import print_sensitivity
from screener.backtester.fundamentals import FundamentalFetcher
from screener.backtester.metrics import format_result_value, position_count
from screener.backtester.models import BacktestConfig
from screener.backtester.optimization.grid import (
    GridSearchResult,
    grid_search,
    fundamental_execution_kwargs,
    parameter_combinations,
    validate_optimization_grid,
)
from screener.backtester.optimization.monte_carlo import (
    EquityMonteCarloResult,
    simulate_equity_monte_carlo,
    validate_equity_monte_carlo_flags,
)
from screener.backtester.optimization.reporting import (
    GRID_IN_SAMPLE_DISCLAIMER,
    format_unsigned_pct,
    write_json_report,
    write_research_html_report,
)
from screener.backtester.optimization.walk_forward import (
    _POS_INF_ELIGIBLE_METRICS,
    CAPITAL_POLICY,
    FOLD_BOUNDARY_POLICY,
    OOS_EVIDENCE_CRITERIA,
    WINDOW_LENGTH_UNIT,
    holding_period_fold_warnings,
    matched_horizon_scores,
    require_daily_walk_forward_scope,
    train_result_eligible,
    walk_forward_optimize,
)

_PLATEAU_RANGE_FRACTION = 0.15

FULL_PERIOD_GRID_NOTE = (
    "Full-period grid metrics are descriptive only. Walk-forward selects "
    "parameters on each training fold from the original complete grid and never "
    "reuses the full-period winner as OOS evidence."
)

EVIDENCE_INTEGRITY_NOTE = (
    "Explicit evidence thresholds are minimum data-integrity checks, not "
    "statistical proof of alpha or live-trading approval."
)

INSUFFICIENT_DATA_VERDICT = (
    "INSUFFICIENT DATA: missing or inadequate out-of-sample evidence"
)

PASS_VERDICT = (
    "PASS: descriptive checks passed (OOS vs IS and MC left tail within "
    "configured thresholds); not validated alpha or live approval"
)


def compute_parameter_stability(
    results: Sequence[GridSearchResult],
    parameter_grid: dict[str, list[Any]],
    *,
    metric: str = "sharpe",
) -> list[dict[str, Any]]:
    usable: list[GridSearchResult] = []
    for result in results:
        if result.error is not None:
            continue
        try:
            score = float(result.score)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(score):
            continue
        usable.append(result)
    summaries: list[dict[str, Any]] = []
    for name, values in parameter_grid.items():
        best_by_value: dict[str, float] = {}
        for value in values:
            matching = [
                float(r.score)
                for r in usable
                if _param_equal(r.params.get(name), value)
            ]
            if matching:
                best_by_value[_value_key(value)] = max(matching)
        scores = list(best_by_value.values())
        if not scores:
            summaries.append(
                {
                    "parameter": name,
                    "values_evaluated": 0,
                    "best_value": None,
                    "best_score": None,
                    "score_min": None,
                    "score_max": None,
                    "score_mean": None,
                    "score_std": None,
                    "score_range": None,
                    "shape": "empty",
                    "by_value": {},
                }
            )
            continue

        score_min = min(scores)
        score_max = max(scores)
        score_mean = float(statistics.fmean(scores))
        score_std = float(statistics.pstdev(scores)) if len(scores) > 1 else 0.0
        score_range = score_max - score_min
        best_value_key = max(best_by_value, key=best_by_value.__getitem__)
        best_score = best_by_value[best_value_key]
        if len(scores) < 2:
            shape = "flat"
        else:
            denom = max(abs(best_score), 1e-9)
            shape = (
                "plateau"
                if (score_range / denom) <= _PLATEAU_RANGE_FRACTION
                else "spike"
            )
        summaries.append(
            {
                "parameter": name,
                "values_evaluated": len(scores),
                "best_value": _parse_value_key(best_value_key),
                "best_score": best_score,
                "score_min": score_min,
                "score_max": score_max,
                "score_mean": score_mean,
                "score_std": score_std,
                "score_range": score_range,
                "shape": shape,
                "by_value": dict(best_by_value),
            }
        )
    return summaries


def _param_equal(left: Any, right: Any) -> bool:
    if left is None and right is None:
        return True
    if left is None or right is None:
        return False
    if isinstance(left, float) or isinstance(right, float):
        try:
            return abs(float(left) - float(right)) < 1e-12
        except (TypeError, ValueError):
            return bool(left == right)
    return bool(left == right)


def _value_key(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, float):
        return repr(value)
    return str(value)


def _parse_value_key(key: str) -> Any:
    if key == "null":
        return None
    try:
        if "." in key or "e" in key.lower():
            return float(key)
        return int(key)
    except ValueError:
        return key


def _banner(console: Console, title: str) -> float:
    console.print()
    console.rule(f"[bold]{title}[/bold]")
    return time.perf_counter()


def _stage_done(console: Console, started: float) -> float:
    elapsed = time.perf_counter() - started
    console.print(f"[dim]Stage completed in {elapsed:.2f}s[/dim]")
    return elapsed


def _degradation_ratio(is_metric: float, oos_metric: float) -> float:
    if math.isnan(is_metric) or math.isnan(oos_metric):
        return 1.0
    if math.isinf(oos_metric) and oos_metric > 0:
        return 0.0
    if math.isinf(is_metric) and is_metric > 0:
        return 1.0
    if not math.isfinite(is_metric) or not math.isfinite(oos_metric):
        return 1.0
    if is_metric > 0:
        return float(1.0 - (oos_metric / is_metric))
    if oos_metric >= is_metric:
        return 0.0
    return 1.0


def _verdict(
    *,
    insufficient_data: bool,
    overfit_flag: bool,
    degradation: float,
    mc_return_p05: float | None,
    oos_metric: float | None,
    ruined: bool = False,
) -> str:
    if ruined:
        return "FAIL: walk-forward OOS equity ruined"
    if insufficient_data or mc_return_p05 is None:
        return INSUFFICIENT_DATA_VERDICT
    if (
        oos_metric is None
        or math.isnan(float(oos_metric))
        or float(oos_metric) == float("-inf")
    ):
        return INSUFFICIENT_DATA_VERDICT
    if overfit_flag or degradation >= 0.75:
        return "FAIL: severe IS→OOS degradation / overfit risk"
    if oos_metric <= 0:
        if mc_return_p05 < 0:
            return "FAIL: weak OOS and left-tail MC returns negative"
        return "FAIL: non-positive OOS performance"
    if degradation >= 0.40 or mc_return_p05 < 0:
        return "CAUTION: material degradation or negative MC 5th-percentile"
    return PASS_VERDICT


def _descriptive_grid_best(
    results: Sequence[GridSearchResult],
    *,
    min_trades: int = 1,
    allow_pos_inf: bool = False,
) -> GridSearchResult | None:
    for result in results:
        if train_result_eligible(
            result, min_trades=min_trades, allow_pos_inf=allow_pos_inf
        ):
            return result
    return None


def _valid_or_none(value: Any) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(number) or number == float("-inf"):
        return None
    return number


def _finite_or_none(value: Any) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def run_research_report(
    cfg: BacktestConfig,
    fetcher: PriceFetcher,
    parameter_grid: dict[str, list[Any]],
    *,
    start_date: date,
    end_date: date,
    train_days: int = 252,
    test_days: int = 63,
    step_days: int | None = 63,
    embargo_days: int = 0,
    metric: str = "sharpe",
    min_trades: int = 1,
    max_workers: int | None = 1,
    cache_path: Path | str | None = None,
    mc_iterations: int = 1000,
    mc_seed: int = 42,
    mc_block: int = 20,
    mc_bootstrap_method: BootstrapMethod = "circular",
    mc_sensitivity_blocks: Sequence[int] = DEFAULT_BLOCKS,
    ruin_threshold: float = 0.5,
    top_n: int = 10,
    out_path: Path | str,
    console: Console | None = None,
    progress: Callable[[str], None] | None = None,
    experiment_id: str | None = None,
    trial_db_path: Path | str | None = None,
    n_trials_effective: int | None = None,
    fundamental_fetcher: FundamentalFetcher | None = None,
    universe_warnings: Sequence[str] = (),
) -> dict[str, Any]:
    console = console or Console()
    out = Path(out_path)
    timings: dict[str, float] = {}

    require_daily_walk_forward_scope(cfg, parameter_grid)
    validate_optimization_grid(
        cfg, parameter_grid, fundamental_fetcher=fundamental_fetcher
    )
    for warning in universe_warnings:
        console.print(f"[yellow]warning:[/yellow] {warning}")
    validate_equity_monte_carlo_flags(
        iterations=int(mc_iterations),
        block=int(mc_block),
        seed=int(mc_seed),
        keep_paths=0,
        method=mc_bootstrap_method,
        sensitivity_blocks=mc_sensitivity_blocks,
        ruin_threshold=float(ruin_threshold),
    )
    hold_fit_warnings = holding_period_fold_warnings(
        parameter_grid, test_days=int(test_days)
    )
    for warning in hold_fit_warnings:
        console.print(f"[yellow]warning:[/yellow] {warning}")

    started = _banner(
        console, "Stage 1/3 — Full-period grid (descriptive) & parameter stability"
    )
    if progress:
        progress("grid")
    n_combos = max(len(parameter_combinations(parameter_grid)), 1)
    grid_results = grid_search(
        cfg,
        fetcher,
        parameter_grid,
        metric=metric,
        top_n=max(int(top_n), n_combos),
        min_trades=min_trades,
        max_workers=max_workers,
        cache_path=cache_path,
        runner="rolling",
        start_date=start_date,
        end_date=end_date,
        experiment_id=(
            f"{experiment_id}::descriptive" if experiment_id is not None else None
        ),
        trial_db_path=trial_db_path,
        n_trials_effective=n_trials_effective,
        **fundamental_execution_kwargs(fundamental_fetcher),
    )
    stability = compute_parameter_stability(grid_results, parameter_grid, metric=metric)
    best = _descriptive_grid_best(
        grid_results,
        min_trades=min_trades,
        allow_pos_inf=metric in _POS_INF_ELIGIBLE_METRICS,
    )
    best_params: dict[str, Any] = dict(best.params) if best is not None else {}
    descriptive_score = _finite_or_none(best.score) if best is not None else None
    console.print(
        f"Combos evaluated (returned): {len(grid_results)}  "
        f"Descriptive best params: {best_params}  "
        f"Descriptive best {metric}: "
        f"{descriptive_score if descriptive_score is not None else 'n/a'}"
    )
    console.print(f"[dim]{FULL_PERIOD_GRID_NOTE}[/dim]")
    for row in stability:
        console.print(
            f"  stability[{row['parameter']}]: shape={row['shape']} "
            f"range={row['score_range']} best_value={row['best_value']}"
        )
    timings["grid_seconds"] = _stage_done(console, started)

    started = _banner(
        console, "Stage 2/3 — Walk-forward (per-fold grid on original parameters)"
    )
    if progress:
        progress("walk_forward")
    wf_cache = None
    if cache_path:
        base = Path(cache_path)
        wf_cache = base.with_name(f"{base.stem}_research_wf{base.suffix}")
    walk_forward = walk_forward_optimize(
        cfg,
        fetcher,
        parameter_grid,
        start_date=start_date,
        end_date=end_date,
        train_days=train_days,
        test_days=test_days,
        step_days=step_days,
        embargo_days=embargo_days,
        metric=metric,
        min_trades=min_trades,
        max_workers=max_workers,
        cache_path=wf_cache,
        experiment_id=experiment_id,
        trial_db_path=trial_db_path,
        n_trials_effective=None,
        **fundamental_execution_kwargs(fundamental_fetcher),
    )
    allow_pos_inf = metric in _POS_INF_ELIGIBLE_METRICS
    oos_metric = (
        _valid_or_none(walk_forward.aggregate_metrics.get(metric))
        if allow_pos_inf
        else _finite_or_none(walk_forward.aggregate_metrics.get(metric))
    )
    if walk_forward.windows:
        is_from_wf = float(
            sum(w.best_train.score for w in walk_forward.windows)
            / len(walk_forward.windows)
        )
        is_cmp, oos_cmp = matched_horizon_scores(
            walk_forward.windows,
            walk_forward.aggregate_metrics,
            metric=metric,
            oos_equity=walk_forward.oos_equity,
        )
    else:
        is_from_wf = float("nan")
        is_cmp, oos_cmp = float("nan"), oos_metric
    degradation = (
        _degradation_ratio(is_cmp, oos_cmp)
        if not math.isnan(is_cmp) and oos_cmp is not None
        else 1.0
    )
    metric_label = f"{metric} (annualized)" if metric == "total_return" else metric
    is_display = is_cmp if not math.isnan(is_cmp) else "n/a"
    oos_display = oos_cmp if oos_cmp is not None else "n/a"
    console.print(
        f"Windows eligible: {len(walk_forward.windows)}  "
        f"insufficient_data: {walk_forward.insufficient_data}  "
        f"IS {metric_label}: {is_display}  "
        f"OOS {metric_label}: {oos_display}  "
        f"degradation: {degradation:.3f}  "
        f"overfit_flag: {walk_forward.overfit_flag}"
    )
    timings["walk_forward_seconds"] = _stage_done(console, started)

    started = _banner(
        console,
        f"Stage 3/3 - Monte Carlo (OOS equity, {mc_bootstrap_method} bootstrap)",
    )
    if progress:
        progress("monte_carlo")
    oos_equity = walk_forward.oos_equity
    equity_bars = int(len(oos_equity)) if isinstance(oos_equity, pd.Series) else 0
    n_returns = max(equity_bars - 1, 0)
    mc_method = (
        "equity_block_bootstrap"
        if mc_bootstrap_method == "circular"
        else "equity_stationary_bootstrap"
    )
    mc_reasons: list[str] = []
    ruined = bool(walk_forward.evidence.get("ruined", False))
    if not ruined and oos_equity is not None and not oos_equity.empty:
        ruined = bool((oos_equity <= 0.0).any())
    insufficient_data = bool(walk_forward.insufficient_data)
    if oos_metric is None:
        insufficient_data = True
        mc_reasons.append("selected OOS objective missing or non-finite")
    if ruined:
        mc_reasons.append("OOS equity ruined (hit <= 0); bootstrap skipped")

    can_run_mc = (
        oos_equity is not None
        and not oos_equity.empty
        and not ruined
        and not insufficient_data
        and n_returns >= 2
    )
    if can_run_mc and int(mc_block) >= n_returns:
        insufficient_data = True
        can_run_mc = False
        mc_reasons.append(
            f"mc_block ({int(mc_block)}) must be shorter than the {n_returns} available out-of-sample returns"
        )

    if can_run_mc:
        assert oos_equity is not None
        mc_source = "walk_forward_oos_equity"
        monte_carlo: EquityMonteCarloResult = simulate_equity_monte_carlo(
            oos_equity,
            iterations=int(mc_iterations),
            block=int(mc_block),
            method=mc_bootstrap_method,
            sensitivity_blocks=mc_sensitivity_blocks,
            seed=int(mc_seed),
            ruin_threshold=float(ruin_threshold),
        )
    else:
        mc_source = "none"
        if not mc_reasons:
            if walk_forward.insufficient_data:
                mc_reasons.append("walk-forward OOS evidence inadequate")
            elif oos_equity is None or oos_equity.empty:
                mc_reasons.append("OOS equity unavailable for block bootstrap")
            else:
                mc_reasons.append("At least two out-of-sample returns are required")
        if not ruined:
            insufficient_data = True
        monte_carlo = EquityMonteCarloResult.zeroed(
            skip_reason="; ".join(mc_reasons),
            iterations=int(mc_iterations),
            seed=int(mc_seed),
            initial_capital=float(cfg.initial_capital),
            block=0,
            bootstrap_method=mc_bootstrap_method,
            requested_sensitivity_blocks=tuple(mc_sensitivity_blocks),
            bars=0,
            ruin_threshold=float(ruin_threshold),
        )
    mc_data = monte_carlo.report_payload()
    console.print(
        f"OOS equity bars: {equity_bars}  "
        f"OOS trades: {position_count(walk_forward.oos_trades)}  "
        f"MC source: {mc_source}  method: {mc_method}"
    )
    if monte_carlo.skip_reason:
        console.print(
            f"Monte Carlo skipped: {monte_carlo.skip_reason}. "
            f"0 of {mc_iterations:,} iterations completed. Risk estimates N/A."
        )
    else:
        console.print(
            f"MC p05 return: {format_result_value(monte_carlo.return_p05, 'pct')}  "
            f"P(profit): {format_unsigned_pct(monte_carlo.probability_of_profit)}  "
            f"risk_of_ruin: {format_unsigned_pct(monte_carlo.risk_of_ruin)}"
        )
    print_sensitivity(console, monte_carlo, cfg.interval)
    timings["monte_carlo_seconds"] = _stage_done(console, started)

    verdict = _verdict(
        insufficient_data=insufficient_data,
        overfit_flag=walk_forward.overfit_flag,
        degradation=degradation,
        mc_return_p05=mc_data["return_p05"],
        oos_metric=oos_metric,
        ruined=ruined,
    )

    summary_best_params = (
        dict(walk_forward.windows[-1].best_train.params)
        if walk_forward.windows
        else best_params
    )

    wf_payload = walk_forward.model_dump(mode="json")
    if walk_forward.oos_equity is not None and not walk_forward.oos_equity.empty:
        eq = walk_forward.oos_equity
        wf_payload["oos_equity_meta"] = {
            "bars": int(len(eq)),
            "start": str(eq.index[0].date())
            if hasattr(eq.index[0], "date")
            else str(eq.index[0]),
            "end": str(eq.index[-1].date())
            if hasattr(eq.index[-1], "date")
            else str(eq.index[-1]),
            "start_equity": _finite_or_none(eq.iloc[0]),
            "end_equity": _finite_or_none(eq.iloc[-1]),
        }
    if oos_metric is None:
        wf_payload.setdefault("evidence", {})
        if isinstance(wf_payload["evidence"], dict):
            wf_payload["evidence"]["oos_objective_finite"] = False
            wf_payload["evidence"]["adequate"] = False
        wf_payload["insufficient_data"] = True

    wf_hold_warnings = list(
        (wf_payload.get("evidence") or {}).get("holding_period_warnings") or []
    )
    all_hold_warnings = list(dict.fromkeys([*hold_fit_warnings, *wf_hold_warnings]))

    payload: dict[str, Any] = {
        "config": {
            "market": cfg.market,
            "missing_quote_policy": "freeze"
            if cfg.freeze_quotes
            else cfg.missing_quote_policy,
            "block_circuit_lock_sells": cfg.block_circuit_lock_sells,
            "max_exit_volume_participation": cfg.max_exit_volume_participation,
            "execution_evidence": cfg.execution_evidence is not None,
            "strategy_name": cfg.strategy_name,
            "entry_expr": cfg.entry_expr,
            "exit_expr": cfg.exit_expr,
            "start_date": start_date,
            "end_date": end_date,
            "train_days": train_days,
            "test_days": test_days,
            "step_days": step_days if step_days is not None else test_days,
            "embargo_days": embargo_days,
            "window_length_unit": WINDOW_LENGTH_UNIT,
            "fold_boundary_policy": FOLD_BOUNDARY_POLICY,
            "capital_policy": CAPITAL_POLICY,
            "metric": metric,
            "min_trades": min_trades,
            "interval": cfg.interval,
            "mc_iterations": mc_iterations,
            "mc_seed": mc_seed,
            "mc_block": mc_block,
            "mc_bootstrap_method": mc_bootstrap_method,
            "mc_sensitivity_blocks": list(mc_sensitivity_blocks),
            "parameter_grid": parameter_grid,
            "tickers": list(cfg.tickers) if cfg.tickers else None,
            "universe_file": cfg.universe_file,
            "membership_windows": cfg.membership_windows,
            "membership_added": cfg.membership_added,
            "universe_warnings": list(universe_warnings),
            "fundamentals_provider": cfg.fundamentals_provider,
            "fundamental_fields": cfg.fundamental_fields,
            "fundamental_lag_days": cfg.fundamental_lag_days,
            "initial_capital": cfg.initial_capital,
            "risk_free_rate": cfg.risk_free_rate,
            "experiment_id": experiment_id,
            "trial_db_path": str(trial_db_path) if trial_db_path else None,
            "n_trials_effective": n_trials_effective,
            "holding_period_warnings": all_hold_warnings,
            "oos_evidence_criteria": OOS_EVIDENCE_CRITERIA,
            "evidence_integrity_note": EVIDENCE_INTEGRITY_NOTE,
        },
        "grid": {
            "warning": f"{GRID_IN_SAMPLE_DISCLAIMER} {FULL_PERIOD_GRID_NOTE}",
            "role": "descriptive_full_period_only",
            "results": [r.model_dump(mode="json") for r in grid_results],
            "best_params": best_params,
            "best_score": descriptive_score,
            "stability": stability,
            "trial_register_scope": "descriptive_full_period",
        },
        "walk_forward": wf_payload,
        "monte_carlo": {
            **mc_data,
            "source": mc_source,
            "interval": cfg.interval,
            "method": mc_method,
            "equity_bars": equity_bars,
            "return_count": n_returns,
            "oos_return_count": n_returns,
            "trade_count": position_count(walk_forward.oos_trades),
            "requested_block": int(mc_block),
            "trade_source": mc_source,
        },
        "summary": {
            "best_params": summary_best_params,
            "is_metric": is_from_wf if math.isfinite(is_from_wf) else None,
            "oos_metric": oos_metric if not insufficient_data else None,
            "degradation": degradation if not insufficient_data else None,
            "train_test_score_ratio": walk_forward.train_test_score_ratio,
            "overfit_flag": walk_forward.overfit_flag,
            "insufficient_data": insufficient_data,
            "oos_evidence_criteria": OOS_EVIDENCE_CRITERIA,
            "evidence_integrity_note": EVIDENCE_INTEGRITY_NOTE,
            "window_length_unit": WINDOW_LENGTH_UNIT,
            "fold_boundary_policy": FOLD_BOUNDARY_POLICY,
            "capital_policy": CAPITAL_POLICY,
            "holding_period_warnings": all_hold_warnings,
            "mc_return_p05": mc_data["return_p05"],
            "mc_median_return": mc_data["median_return"],
            "mc_probability_of_profit": mc_data["probability_of_profit"],
            "mc_source": mc_source,
            "mc_method": mc_method,
            "mc_reason": monte_carlo.skip_reason,
            "verdict": verdict,
        },
        "timings": timings,
        "evidence_integrity_note": EVIDENCE_INTEGRITY_NOTE,
        "engine_same_bar_dependency": "PR156",
    }

    stem_path = out.with_suffix("") if out.suffix in {".json", ".html"} else out
    json_path = Path(str(stem_path) + ".json")
    html_path = Path(str(stem_path) + ".html")

    write_json_report(payload, json_path)
    write_research_html_report(payload, html_path)
    console.print(f"[green]Wrote[/green] {json_path}")
    console.print(f"[green]Wrote[/green] {html_path}")

    _print_final_summary(console, payload["summary"], metric=metric)
    return payload


def _print_final_summary(
    console: Console, summary: dict[str, Any], *, metric: str
) -> None:
    table = Table(
        title="Research Report Summary", show_header=True, header_style="bold"
    )
    table.add_column("Field")
    table.add_column("Value")
    table.add_row("Best params", str(summary.get("best_params")))
    is_metric = summary.get("is_metric")
    oos_metric = summary.get("oos_metric")
    table.add_row(
        f"IS {metric}",
        f"{float(is_metric):.4f}" if isinstance(is_metric, (int, float)) else "n/a",
    )
    table.add_row(
        f"OOS {metric}",
        f"{float(oos_metric):.4f}" if isinstance(oos_metric, (int, float)) else "n/a",
    )
    degradation = summary.get("degradation")
    table.add_row(
        "Degradation",
        f"{float(degradation):.3f}" if isinstance(degradation, (int, float)) else "n/a",
    )
    table.add_row(
        "MC 5th-pct return",
        "N/A"
        if summary.get("mc_reason")
        else format_result_value(summary.get("mc_return_p05"), "pct"),
    )
    table.add_row("MC source", str(summary.get("mc_source", "")))
    table.add_row("MC method", str(summary.get("mc_method", "")))
    table.add_row("Insufficient data", str(summary.get("insufficient_data", False)))
    table.add_row(
        "Window unit",
        str(summary.get("window_length_unit") or WINDOW_LENGTH_UNIT),
    )
    table.add_row(
        "Fold boundary",
        str(summary.get("fold_boundary_policy") or FOLD_BOUNDARY_POLICY),
    )
    table.add_row("Verdict", str(summary.get("verdict", "")))
    console.print()
    console.print(table)
    console.print(f"[bold]{summary.get('verdict', '')}[/bold]")
    note = summary.get("evidence_integrity_note")
    if note:
        console.print(f"[dim]{note}[/dim]")
