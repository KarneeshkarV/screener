"""Run one price-only strategy through a reproducible series of evidence checks."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from screener.backtester.bootstrap import BootstrapMethod, sample_return_indices
from screener.backtester.core import zero_cost_warning
from screener.backtester.data import PriceFetcher, tv_to_yf
from screener.backtester.market_replay import (
    FrozenPrices,
    MarketTape,
    freeze_daily_prices,
)
from screener.backtester.metrics import deflated_sharpe, periods_per_year_for_interval
from screener.backtester.models import (
    BacktestConfig,
    BacktestResult,
    Trade,
    UnresolvedHolding,
)
from screener.backtester.optimization.cache import (
    build_frozen_input_identity,
    code_fingerprint,
    config_fingerprint,
    dumps_strict_json,
)
from screener.backtester.optimization.walk_forward import (
    WalkForwardSummary,
    walk_forward_optimize,
)
from screener.backtester.rolling_simulation import run_rolling_backtest
from screener.backtester.slippage import CompositeSlippage, FixedBpsSlippage


class AuditSettings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    paths: int = Field(default=100, gt=0)
    block: int = Field(default=20, gt=0)
    method: BootstrapMethod = "circular"
    seed: int = Field(default=42, ge=0)
    ruin_threshold: float = Field(default=0.5, gt=0, le=1)
    train_days: int = Field(default=126, gt=0)
    test_days: int = Field(default=42, gt=0)
    embargo_days: int = Field(default=0, ge=0)
    min_trades: int = Field(default=1, gt=0)
    effective_trials: int | None = Field(default=None, gt=0)
    stress_bps: float = Field(default=10, gt=0, lt=10_000)
    capital_multiple: float = Field(default=2, gt=1)
    participation: float = Field(default=0.05, gt=0, le=1)


@dataclass(frozen=True)
class BacktestAudit:
    observed: BacktestResult
    report: dict[str, Any]


@dataclass(frozen=True)
class _Window:
    cfg: BacktestConfig
    start: date
    end: date
    settings: AuditSettings

    def run(self, prices: FrozenPrices, **updates: Any) -> BacktestResult:
        return run_rolling_backtest(
            self.cfg.validated_update(updates) if updates else self.cfg,
            prices,
            start_date=self.start,
            end_date=self.end,
        )


def ledger_difference(result: BacktestResult) -> float:
    """Independent terminal reconciliation with fees and cash dividends in each lot."""
    if result.equity_curve.empty:
        return math.nan
    realized = math.fsum(t.pnl for t in result.trades)
    open_pnl = math.fsum(
        lot.marked_value + lot.dividend_income - lot.entry_cost
        for lot in result.unresolved_holdings
    )
    return float(result.equity_curve.iloc[-1]) - (
        result.config.initial_capital + realized + open_pnl
    )


def _reconciles(result: BacktestResult) -> bool:
    return abs(ledger_difference(result)) <= max(
        1e-6, result.config.initial_capital * 1e-10
    )


def _entries(
    result: BacktestResult, cutoff: pd.Timestamp
) -> dict[tuple[str, int], tuple[Any, ...]]:
    # Combine tranches, including any remaining open quantity. Later exits are irrelevant.
    entries: dict[tuple[str, int], tuple[date, float, float]] = {}
    lots: list[Trade | UnresolvedHolding] = [
        *result.trades,
        *result.unresolved_holdings,
    ]
    for lot in lots:
        if pd.Timestamp(lot.entry_date) > cutoff:
            continue
        key = (lot.ticker, lot.open_seq)
        quantity = (entries[key][2] if key in entries else 0.0) + lot.shares
        entries[key] = (lot.entry_date, lot.entry_price, quantity)
    return entries


def _same_prefix(
    left: BacktestResult, right: BacktestResult, cutoff: pd.Timestamp
) -> bool:
    first, second = left.equity_curve.loc[:cutoff], right.equity_curve.loc[:cutoff]
    # Reconstructing a lot from later sale tranches can change the last few bits.
    if not first.index.equals(second.index) or not np.allclose(
        first.to_numpy(), second.to_numpy(), rtol=32 * np.finfo(float).eps, atol=1e-9
    ):
        return False

    def sales(result: BacktestResult) -> list[Any]:
        return [t for t in result.trades if pd.Timestamp(t.exit_date) <= cutoff]

    if sales(left) != sales(right):
        return False
    lhs, rhs = _entries(left, cutoff), _entries(right, cutoff)
    return lhs.keys() == rhs.keys() and all(
        lhs[k][:2] == rhs[k][:2]
        and math.isclose(
            lhs[k][2], rhs[k][2], rel_tol=32 * np.finfo(float).eps, abs_tol=1e-12
        )
        for k in lhs
    )


def _coverage(
    prices: FrozenPrices, window: _Window
) -> tuple[pd.DatetimeIndex, dict[str, Any]]:
    frames = prices.fetch(prices.frames, window.start, window.end)
    calendar = pd.DatetimeIndex(
        sorted({d for frame in frames.values() for d in frame.index})
    )
    traded = {tv_to_yf(t, window.cfg.market) for t in window.cfg.tickers or ()}
    missing = {}
    zero_volume = 0
    stock_dates: set[pd.Timestamp] = set()
    for symbol, frame in frames.items():
        gaps = calendar.difference(pd.DatetimeIndex(frame.index))
        if len(gaps):
            missing[symbol] = {
                "count": len(gaps),
                "first": gaps[0].date(),
                "last": gaps[-1].date(),
            }
        if symbol in traded:
            stock_dates.update(frame.index)
            zero_volume += int((frame["volume"] == 0).sum())
    return calendar, {
        "symbols_including_benchmark": len(frames),
        "marks": len(calendar),
        "stock_marks": len(stock_dates),
        "benchmark_complete": len(calendar) >= 2
        and window.cfg.benchmark not in missing,
        "first": calendar[0].date() if len(calendar) else None,
        "last": calendar[-1].date() if len(calendar) else None,
        "missing": missing,
        "missing_quotes": sum(row["count"] for row in missing.values()),
        "zero_volume_stock_bars": zero_volume,
        "weekdays_without_any_quotes": len(
            pd.bdate_range(window.start, window.end).difference(calendar)
        ),
    }


def _walk_forward(window: _Window, prices: FrozenPrices) -> WalkForwardSummary:
    s = window.settings
    # This verifies the supplied configuration. It must not add trials to a user's searches.
    with TemporaryDirectory(prefix="screener-audit-") as temp:
        return walk_forward_optimize(
            window.cfg,
            prices,
            {"hold": [window.cfg.hold]},
            start_date=window.start,
            end_date=window.end,
            train_days=s.train_days,
            test_days=s.test_days,
            embargo_days=s.embargo_days,
            metric="total_return",
            min_trades=s.min_trades,
            max_workers=1,
            trial_db_path=Path(temp) / "folds.sqlite",
        )


def _observation(name: str, result: BacktestResult) -> dict[str, Any]:
    return {
        "name": name,
        "eligible": result.comparison_eligible,
        "issues": result.comparison_issues,
        "return": result.metrics.get("total_return"),
        "max_drawdown": result.metrics.get("max_drawdown"),
        "benchmark_return": result.metrics.get("benchmark_return"),
        "trade_count": result.metrics.get("trade_count"),
        "fees": result.metrics.get("total_fees"),
        "final_equity": result.metrics.get("final_equity"),
        "unresolved": len(result.unresolved_holdings),
        "zero_recovery_equity": result.metrics.get("zero_recovery_equity"),
        "ledger_difference": ledger_difference(result),
    }


def _scenarios(window: _Window, prices: FrozenPrices) -> list[dict[str, Any]]:
    s, cfg = window.settings, window.cfg
    assert cfg.slippage_model is not None
    friction = CompositeSlippage(
        models=(cfg.slippage_model, FixedBpsSlippage(bps=s.stress_bps))
    )
    return [
        _observation(
            f"+{s.stress_bps:g} bps per side",
            window.run(prices, slippage_model=friction),
        ),
        _observation(
            f"{s.capital_multiple:g}x capital",
            window.run(
                prices, initial_capital=cfg.initial_capital * s.capital_multiple
            ),
        ),
        _observation(
            f"Participation up to {s.participation:.2%}",
            window.run(
                prices,
                max_volume_participation=min(
                    cfg.max_volume_participation or 1, s.participation
                ),
                max_exit_volume_participation=min(
                    cfg.max_exit_volume_participation or 1, s.participation
                ),
            ),
        ),
        _observation(
            "Freeze missing quotes", window.run(prices, missing_quote_policy="freeze")
        ),
    ]


def _recovery_bars(values: np.ndarray) -> int | None:
    peaks = np.maximum.accumulate(values)
    trough = int(np.argmin(values / peaks))
    recovered = np.flatnonzero(values[trough:] >= peaks[trough])
    return int(recovered[0]) if recovered.size else None


def _path_estimates(results: pd.DataFrame) -> dict[str, Any]:
    returns = results["return"]
    drawdowns = results["drawdown"]
    recovered = results["recovery"].dropna()
    return {
        "return_p05": returns.quantile(0.05),
        "median_return": returns.median(),
        "return_p95": returns.quantile(0.95),
        "drawdown_p05": drawdowns.quantile(0.05),
        "worst_drawdown": drawdowns.min(),
        "probability_of_profit": (returns > 0).mean(),
        "risk_of_ruin": results["ruined"].mean(),
        "probability_below_benchmark": (returns < results["benchmark"]).mean(),
        "probability_no_trades": (results["trades"] == 0).mean(),
        "median_trades": results["trades"].median(),
        "probability_unrecovered": results["recovery"].isna().mean(),
        "median_recovery_bars": recovered.median() if len(recovered) else None,
    }


def _replay(
    window: _Window, prices: FrozenPrices, dates: pd.DatetimeIndex, blockers: list[str]
) -> dict[str, Any]:
    s = window.settings
    report: dict[str, Any] = {
        "source": "synchronized_market_paths",
        "scope": "full_observed_window",
        "method": s.method,
        "block": s.block,
        "seed": s.seed,
        "returns": max(0, len(dates) - 1),
        "requested_iterations": s.paths,
        "completed_iterations": 0,
        "status": "skipped",
        "reason": None,
        "estimates": None,
    }
    if blockers:
        return {**report, "reason": " / ".join(blockers)}
    evidence = window.cfg.execution_evidence
    covered_ids = {
        evidence.by_ticker[t].security_id
        for t in window.cfg.tickers or ()
        if evidence and t in evidence.by_ticker
    }
    if evidence and any(
        lock.security_id in covered_ids and window.start <= lock.session <= window.end
        for lock in evidence.sell_locks
    ):
        return {
            **report,
            "reason": "Dated sell restrictions cannot be moved to another session",
        }
    if s.block >= len(dates) - 1:
        return {
            **report,
            "reason": f"Block must be shorter than {len(dates) - 1} market returns",
        }
    try:
        tape = MarketTape(prices, dates)
    except ValueError as exc:
        return {**report, "reason": str(exc)}
    rng = np.random.default_rng(s.seed)
    outcomes = []
    for path in range(s.paths):
        draws = sample_return_indices(
            rng, n=len(dates) - 1, rows=1, method=s.method, block=s.block
        )[0]
        try:
            result = window.run(tape.draw(draws))
            if not result.comparison_eligible:
                raise ValueError(
                    " / ".join(result.comparison_issues) or "Incomplete holdings"
                )
            if not result.equity_curve.index.equals(dates) or not _reconciles(result):
                raise ValueError("Replay calendar or terminal ledger mismatch")
            values = result.equity_curve.to_numpy(dtype=float)
            benchmark = float(result.metrics["benchmark_return"])
            if not np.isfinite(values).all() or not np.isfinite(benchmark):
                raise ValueError("Non-finite path or benchmark")
        except (ValueError, ArithmeticError) as exc:
            return {
                **report,
                "status": "incomplete",
                "reason": f"Path {path + 1} failed. {exc}",
                "completed_iterations": path,
            }
        outcomes.append(
            {
                "return": values[-1] / values[0] - 1,
                "benchmark": benchmark,
                "drawdown": float(np.min(values / np.maximum.accumulate(values) - 1)),
                "ruined": values[1:].min()
                <= window.cfg.initial_capital * s.ruin_threshold,
                "trades": result.metrics["trade_count"],
                "recovery": _recovery_bars(values),
            }
        )
    return {
        **report,
        "status": "completed",
        "completed_iterations": len(outcomes),
        "estimates": _path_estimates(pd.DataFrame(outcomes)),
    }


@dataclass
class _Checks:
    rows: list[dict[str, str]] = field(default_factory=list)
    blockers: list[str] = field(default_factory=list)

    def add(
        self,
        name: str,
        status: Literal["pass", "warn", "fail", "unknown"],
        detail: str,
        *,
        block: bool = False,
    ) -> None:
        self.rows.append({"name": name, "status": status, "detail": detail})
        if block:
            self.blockers.append(detail)


def _check_coverage(
    checks: _Checks,
    window: _Window,
    observed: BacktestResult,
    dates: pd.DatetimeIndex,
    coverage: dict[str, Any],
) -> None:
    cfg = window.cfg
    gaps = coverage["missing_quotes"]
    if not len(dates):
        checks.add("Price coverage", "unknown", "No observed daily bars", block=True)
    elif gaps or not dates.equals(observed.equity_curve.index):
        checks.add(
            "Price coverage",
            "warn",
            f"{gaps} missing symbol observations or incomplete simulation dates",
            block=True,
        )
    else:
        checks.add(
            "Price coverage",
            "pass",
            f"{coverage['symbols_including_benchmark']} series share all {len(dates)} observed dates",
        )
    bounds = pd.bdate_range(window.start, window.end)
    if len(dates) and len(bounds) and (dates[0] > bounds[0] or dates[-1] < bounds[-1]):
        checks.add(
            "Window endpoints",
            "unknown",
            "Requested weekday boundary has no observation. Check holidays and price coverage.",
            block=True,
        )
    if coverage["zero_volume_stock_bars"] and not cfg.freeze_quotes:
        checks.add(
            "Zero volume",
            "warn",
            "Zero-volume bars can reach assumed terminal sales. Use frozen holdings for replay.",
            block=True,
        )
    checks.add(
        "Calendar",
        "unknown",
        f"{coverage['weekdays_without_any_quotes']} weekdays with no quotes across the panel. No external holiday calendar was verified.",
    )
    if cfg.membership_windows or cfg.membership_added:
        checks.add(
            "Universe",
            "warn",
            "Dated membership stays on the original calendar. Verify announcement dates and removed names.",
        )
    else:
        checks.add(
            "Universe",
            "unknown",
            "No dated membership. Check for survivor selection and omitted delistings.",
        )


def _check_execution(
    checks: _Checks,
    window: _Window,
    prices: FrozenPrices,
    observed: BacktestResult,
    dates: pd.DatetimeIndex,
    *,
    has_quotes: bool,
) -> list[dict[str, Any]]:
    cfg = window.cfg
    if not has_quotes or observed.equity_curve.empty:
        checks.add(
            "Reconciliation", "unknown", "No closing equity to reconcile", block=True
        )
    elif _reconciles(observed):
        checks.add(
            "Reconciliation",
            "pass",
            "Realized PnL and open holdings reconcile to terminal equity",
        )
    else:
        checks.add(
            "Reconciliation",
            "fail",
            "Terminal equity differs from the ledger and open holdings",
            block=True,
        )
    if not observed.comparison_eligible:
        checks.add(
            "Execution",
            "warn",
            "Unresolved holdings or incomplete comparison",
            block=True,
        )
    elif observed.metrics.get("delisted_exits", 0):
        checks.add(
            "Execution", "warn", "Assumed liquidation affects the result", block=True
        )
    else:
        checks.add("Execution", "pass", "No unresolved holdings or assumed delistings")
    if not observed.trades:
        checks.add(
            "Closed positions",
            "unknown",
            "No completed sales in the observed window",
            block=True,
        )
    if not observed.equity_curve.empty and (observed.equity_curve <= 0).any():
        checks.add(
            "Equity", "fail", "Observed equity reached zero or below", block=True
        )
    if has_quotes and len(dates) >= 3:
        cutoff = dates[(len(dates) - 1) // 2]
        perturbed = window.run(prices.perturb_after(cutoff))
        unchanged = _same_prefix(observed, perturbed, cutoff)
        checks.add(
            "Future prices",
            "pass" if unchanged else "fail",
            f"Changing later bars {'preserved' if unchanged else 'changed'} entries, sales and equity through {cutoff.date()}",
            block=not unchanged,
        )
    else:
        checks.add(
            "Future prices",
            "unknown",
            "Too few observations to test a prefix",
            block=True,
        )

    scenarios = _scenarios(window, prices) if has_quotes else []
    checks.add(
        "Execution costs",
        "warn" if zero_cost_warning(cfg) else "pass",
        "No modeled costs in the observed run"
        if zero_cost_warning(cfg)
        else "Trading costs are enabled. Calibration remains unverified.",
    )
    if any(
        abs(row["ledger_difference"]) > max(1e-6, cfg.initial_capital * 1e-10)
        for row in scenarios
    ):
        checks.add(
            "Stress reconciliation",
            "fail",
            "A scenario has an unreconciled ledger",
            block=True,
        )
    if any(not row["eligible"] for row in scenarios):
        checks.add(
            "Stress scenarios",
            "warn",
            "One or more alternative executions could not close every holding",
        )
    return scenarios


def _check_walk_forward(
    checks: _Checks, window: _Window, prices: FrozenPrices
) -> tuple[WalkForwardSummary, bool, float | None]:
    cfg, settings = window.cfg, window.settings
    wf = _walk_forward(window, prices)
    adequate = not wf.insufficient_data and not wf.evidence.get("ruined")
    if wf.evidence.get("ruined"):
        checks.add(
            "Walk-forward",
            "fail",
            "Out-of-sample equity reached zero or below",
            block=True,
        )
    elif not adequate:
        checks.add(
            "Walk-forward",
            "unknown",
            "Insufficient walk-forward out-of-sample evidence",
            block=True,
        )
    else:
        checks.add(
            "Walk-forward",
            "pass",
            f"{len(wf.windows)} eligible folds with {wf.evidence['oos_trade_count']} out-of-sample positions",
        )
    if wf.overfit_flag:
        checks.add(
            "Generalization",
            "warn",
            "The existing walk-forward train/test degradation check flagged this run",
        )
    if not settings.effective_trials:
        checks.add(
            "Search history",
            "unknown",
            "Prior trial count unavailable. No adjustment for prior strategy searches.",
        )
    else:
        checks.add(
            "Search history",
            "warn",
            f"Declared effective trials {settings.effective_trials}. The historical search register was not verified.",
        )
    # The walk-forward grid has one fixed cell. Prior searches are an external assumption.
    declared_dsr = None
    if adequate and settings.effective_trials and wf.oos_equity is not None:
        declared_dsr = deflated_sharpe(
            wf.oos_equity,
            settings.effective_trials,
            rf=cfg.risk_free_rate,
            periods_per_year=periods_per_year_for_interval(cfg.interval, cfg.market),
            sr_trial_std_annual=0.5,
        )
    return wf, adequate, declared_dsr


def run_backtest_audit(
    cfg: BacktestConfig,
    fetcher: PriceFetcher,
    *,
    start_date: date,
    end_date: date,
    settings: AuditSettings | None = None,
    universe_note: str | None = None,
) -> BacktestAudit:
    """Audit a fixed strategy. Report descriptive scenarios independently from OOS evidence."""
    settings = settings or AuditSettings()
    warnings = [universe_note] if universe_note else []
    cfg, prices = freeze_daily_prices(cfg, fetcher, start_date, end_date, warnings)
    window = _Window(cfg, start_date, end_date, settings)
    dates, coverage = _coverage(prices, window)
    observed = window.run(prices)
    warnings.extend(observed.warnings)
    checks = _Checks()
    _check_coverage(checks, window, observed, dates, coverage)
    scenarios = _check_execution(
        checks,
        window,
        prices,
        observed,
        dates,
        has_quotes=bool(coverage["stock_marks"]),
    )
    wf, adequate, declared_dsr = _check_walk_forward(checks, window, prices)
    replay = _replay(window, prices, dates, checks.blockers)
    if replay["status"] == "completed":
        checks.add(
            "Market replay",
            "pass",
            f"All {settings.paths} synchronized paths completed",
        )
    else:
        checks.add(
            "Market replay",
            "unknown" if replay["status"] == "skipped" else "fail",
            replay["reason"],
        )
    failed = any(c["status"] == "fail" for c in checks.rows)
    status = (
        "failed"
        if failed
        else "insufficient_data"
        if replay["status"] != "completed"
        else "review"
    )
    observation = _observation("Observed", observed)
    wf_metrics = dict(wf.aggregate_metrics)
    if not coverage["stock_marks"]:
        observation.update(eligible=False, max_drawdown=None)
        observation["return"] = None
        observation["issues"] = ["No stock quotes in the requested window"]
    if not coverage["benchmark_complete"]:
        for metrics in [observation, *scenarios, wf_metrics]:
            metrics["benchmark_return"] = None
    inputs = build_frozen_input_identity(cfg, prices.frames)
    full_config = config_fingerprint(cfg)
    cfg_hash = hashlib.sha256(dumps_strict_json(full_config).encode()).hexdigest()
    full_config.pop("execution_evidence", None)
    report = {
        "schema_version": 1,
        "status": status,
        "checks": checks.rows,
        "warnings": list(dict.fromkeys(warnings)),
        "settings": settings.model_dump(),
        "inputs": {
            "start": start_date,
            "end": end_date,
            "price_hash": inputs.price_snapshot_hash,
            "universe_hash": inputs.universe_membership_identity,
            "code_hash": code_fingerprint(),
            "config_hash": cfg_hash,
            "config": full_config,
            "execution_evidence": cfg.execution_evidence is not None,
        },
        "coverage": coverage,
        "observed": {
            **observation,
            "open_holdings": [
                lot.model_dump(mode="json") for lot in observed.unresolved_holdings
            ],
        },
        "scenarios": scenarios,
        "walk_forward": {
            "adequate": adequate,
            "evidence": wf.evidence,
            "metrics": wf_metrics,
            "declared_trials_dsr": declared_dsr,
            "assumed_trial_sharpe_std": 0.5 if settings.effective_trials else None,
            "overfit_flag": wf.overfit_flag,
            "folds": [
                {
                    "dates": row.window.model_dump(mode="json"),
                    "trades": row.test_trade_count,
                    "train_return": row.best_train.metrics.get("total_return"),
                    "test_return": row.test_metrics.get("total_return"),
                }
                for row in wf.windows
            ],
        },
        "market_replay": replay,
    }
    return BacktestAudit(
        observed, json.loads(dumps_strict_json(report, sort_keys=False))
    )
