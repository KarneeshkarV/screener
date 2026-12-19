from __future__ import annotations

from typing import Any

import numpy as np

from screener.backtester.metrics import deflated_sharpe, position_count
from screener.backtester.models import BacktestResult


def risk_adjusted_return(result: BacktestResult) -> float:
    total = float(result.metrics.get("total_return", 0.0))
    dd = abs(float(result.metrics.get("max_drawdown", 0.0)))
    if dd == 0.0:
        return total
    return total / dd


def optimization_metrics(
    result: BacktestResult,
    n_trials: int = 1,
    *,
    sr_trial_std_annual: float | None = None,
) -> dict[str, float]:
    if not result.comparison_eligible:
        raise ValueError(
            "Ineligible comparison: " + ", ".join(result.comparison_issues)
        )
    values = dict(result.metrics)
    if "hit_rate" in values:
        values.setdefault("win_rate", float(values["hit_rate"]))
    values.setdefault("risk_adjusted_return", risk_adjusted_return(result))
    values.setdefault("trade_count", float(position_count(result.trades)))
    if n_trials > 1 and not result.equity_curve.empty:
        dsr_kwargs: dict[str, Any] = {
            "n_trials": n_trials,
            "rf": float(result.config.risk_free_rate),
        }
        if sr_trial_std_annual is not None:
            dsr_kwargs["sr_trial_std_annual"] = sr_trial_std_annual
        values["dsr"] = deflated_sharpe(result.equity_curve, **dsr_kwargs)
        values["dsr_trials"] = float(n_trials)
    return values


def score_result(result: BacktestResult, metric: str) -> float:
    metrics = optimization_metrics(result)
    if metric not in metrics and metric != "dsr":
        raise ValueError(
            f"Unknown optimization metric {metric!r}; "
            f"available: {', '.join(sorted(metrics))}"
        )
    score = float(metrics.get(metric, 0.0))
    if np.isnan(score):
        return float("-inf")
    return score
