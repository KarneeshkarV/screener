from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, cast, overload

import numpy as np
import pandas as pd

from screener.backtester.models import (
    BacktestConfig,
    BacktestResult,
    Trade,
    UnresolvedHolding,
)
from screener.format import fmt_money, fmt_pct, is_missing
from screener.regime import classify_regimes

TRADING_DAYS_PER_YEAR = 252
_EULER_MASCHERONI = 0.5772156649015329

_BARS_PER_SESSION = {"1d": 1, "1h": 7, "30m": 13, "15m": 26, "5m": 78, "1m": 390}
_BARS_PER_SESSION_BY_MARKET = {
    "india": {"1d": 1, "1h": 7, "30m": 13, "15m": 25, "5m": 75, "1m": 375},
}


MetricKind = Literal["pct", "money", "ratio", "count", "int"]


@dataclass(frozen=True)
class ResultViewRow:
    key: str
    label: str
    kind: MetricKind
    value: Any
    formatted: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "label": self.label,
            "kind": self.kind,
            "value": self.value,
            "formatted": self.formatted,
        }


@dataclass(frozen=True)
class ResultView(Sequence[ResultViewRow]):
    rows: tuple[ResultViewRow, ...]

    def __len__(self) -> int:
        return len(self.rows)

    @overload
    def __getitem__(self, index: int) -> ResultViewRow: ...

    @overload
    def __getitem__(self, index: slice) -> tuple[ResultViewRow, ...]: ...

    def __getitem__(
        self, index: int | slice
    ) -> ResultViewRow | tuple[ResultViewRow, ...]:
        return self.rows[index]


_RESULT_VIEW_ORDER: tuple[tuple[str, str, MetricKind], ...] = (
    ("starting_equity", "Starting Capital", "money"),
    ("final_equity", "Final Equity", "money"),
    ("unresolved_positions", "Unresolved Holdings", "count"),
    ("unresolved_mark_equity", "Value of Unresolved Holdings", "money"),
    ("zero_recovery_equity", "Equity With Zero Recovery", "money"),
    ("unrealized_pnl", "Unrealized PnL", "money"),
    ("unresolved_dividends", "Dividends on Unresolved Holdings", "money"),
    ("total_return", "Total Return", "pct"),
    ("invested_return", "Invested Return", "pct"),
    ("cagr", "CAGR", "pct"),
    ("calendar_cagr", "Calendar CAGR", "pct"),
    ("vol_annual", "Volatility (ann.)", "pct"),
    ("sharpe", "Sharpe (rf hurdle)", "ratio"),
    ("sortino", "Sortino (rf hurdle)", "ratio"),
    ("calmar", "Calmar", "ratio"),
    ("psr", "Probabilistic Sharpe", "pct"),
    ("dsr", "Deflated Sharpe", "pct"),
    ("dsr_trials", "DSR Trials", "count"),
    ("max_drawdown", "Max Drawdown", "pct"),
    ("max_drawdown_duration_days", "Longest Drawdown (days)", "int"),
    ("expected_shortfall_95", "Expected Shortfall 95", "pct"),
    ("hit_rate", "Hit Rate", "pct"),
    ("alpha_annual", "Alpha (ann.)", "pct"),
    ("beta", "Beta", "ratio"),
    ("exposure", "Avg Slot Occupancy", "pct"),
    ("avg_capital_exposure", "Avg Capital Invested", "pct"),
    ("max_capital_exposure", "Max Capital Invested", "pct"),
    ("risk_free_rate", "Risk-Free Hurdle (ann.)", "pct"),
    ("benchmark_return", "Benchmark Return", "pct"),
    ("trade_count", "Trades", "count"),
    ("unique_tickers", "Unique Tickers", "count"),
    ("median_trade_return", "Median Trade Return", "pct"),
    ("avg_trade_return", "Avg Trade Return", "pct"),
    ("best_trade_return", "Best Trade", "pct"),
    ("worst_trade_return", "Worst Trade", "pct"),
    ("profit_factor", "Profit Factor", "ratio"),
    ("expectancy", "Expectancy", "pct"),
    ("winning_trades", "Winning Trades", "count"),
    ("losing_trades", "Losing Trades", "count"),
    ("delisted_exits", "Assumed Delisting Exits", "count"),
    ("confirmed_settlements", "Confirmed Cash Settlements", "count"),
    ("mc_iterations", "MC Iterations", "int"),
    ("mc_block", "MC Block (bars)", "int"),
    ("mc_median_return", "MC Median Return", "pct"),
    ("mc_return_p05", "MC Return p05", "pct"),
    ("mc_return_p95", "MC Return p95", "pct"),
    ("mc_median_drawdown", "MC Median Drawdown", "pct"),
    ("mc_drawdown_p05", "MC Drawdown p05", "pct"),
    ("mc_worst_drawdown", "MC Worst Drawdown", "pct"),
    ("mc_probability_of_profit", "MC Probability of Profit", "pct"),
    ("mc_risk_of_ruin", "MC Risk of Ruin", "pct"),
    ("mc_ruin_threshold", "MC Ruin Threshold", "pct"),
)
_RESULT_VIEW_SPECS = {key: (label, kind) for key, label, kind in _RESULT_VIEW_ORDER}

SIZING_COMPARISON_COLUMNS = ("Equal slots", "Reinvested slots")


def sizing_comparison_rows(
    equal_slot: Mapping[str, Any],
    reinvested: Mapping[str, Any],
) -> tuple[tuple[str, ...], ...]:
    columns = (equal_slot, reinvested)
    merged: dict[str, Any] = {}
    for metrics in columns:
        merged.update(metrics)
    return tuple(
        (
            row.label,
            *(
                format_result_value(metrics.get(row.key), row.kind)
                for metrics in columns
            ),
        )
        for row in result_view(merged)
    )


def format_result_value(value: Any, kind: MetricKind) -> str:
    if is_missing(value):
        return "-"
    if kind == "pct":
        return fmt_pct(float(value) * 100)
    if kind == "money":
        return fmt_money(value)
    if kind == "count":
        return f"{int(value):,}"
    if kind == "int":
        return str(int(value))
    if isinstance(value, (float, int)):
        return f"{float(value):+.3f}"
    return str(value)


def _default_metric_spec(key: str, value: Any) -> tuple[str, MetricKind]:
    label = key.replace("_", " ").title()
    if key == "risk_adjusted_return":
        return label, "ratio"
    if (
        key.endswith("_return")
        or key.endswith("_rate")
        or key.endswith("_pct")
        or "_pct_" in key
        or key
        in {
            "cagr",
            "calendar_cagr",
            "vol_annual",
            "max_drawdown",
            "exposure",
            "expected_shortfall_95",
            "risk_free_rate",
        }
    ):
        return label, "pct"
    if key.endswith("_equity") or key == "total_fees" or key.startswith("fee_"):
        return label, "money"
    if key.endswith("_count") or key.endswith("_trades") or key.endswith("_tickers"):
        return label, "count"
    if isinstance(value, int) and not isinstance(value, bool):
        return label, "int"
    return label, "ratio"


def result_view(metrics: Mapping[str, Any]) -> ResultView:
    ordered_keys = [key for key, _, _ in _RESULT_VIEW_ORDER if key in metrics]
    ordered_keys.extend(key for key in metrics if key not in _RESULT_VIEW_SPECS)
    rows = []
    for key in ordered_keys:
        value = metrics[key]
        label, kind = _RESULT_VIEW_SPECS.get(key, _default_metric_spec(key, value))
        rows.append(
            ResultViewRow(key, label, kind, value, format_result_value(value, kind))
        )
    return ResultView(tuple(rows))


def result_view_columns(metric_sets: Iterable[Mapping[str, Any]]) -> ResultView:
    keys: dict[str, None] = {}
    for metrics in metric_sets:
        keys.update(dict.fromkeys(metrics))
    return result_view({key: 0 for key in keys})


def periods_per_year_for_interval(interval: str, market: str = "us") -> int:
    bars = _BARS_PER_SESSION_BY_MARKET.get(market.lower(), _BARS_PER_SESSION)
    return TRADING_DAYS_PER_YEAR * bars.get(interval, 1)


def bar_returns(equity: pd.Series) -> pd.Series:
    equity = equity.dropna()
    if len(equity) < 2:
        return pd.Series(dtype=float)
    # A move from a zero balance has no percentage return: drop it. pandas
    # reports that move as inf, not NaN, so ``dropna`` alone kept it.
    returns = equity.pct_change().iloc[1:]
    return returns.replace([np.inf, -np.inf], np.nan).dropna()


def _cagr(equity: pd.Series, periods_per_year: int = TRADING_DAYS_PER_YEAR) -> float:
    if equity.empty or len(equity) < 2:
        return 0.0
    start = float(equity.iloc[0])
    end = float(equity.iloc[-1])
    if start <= 0:
        return 0.0
    if end <= 0:
        return -1.0
    years = max((len(equity) - 1) / periods_per_year, 1e-9)
    try:
        return float((end / start) ** (1.0 / years) - 1.0)
    except OverflowError:
        return float("inf") if end > start else float("-inf")


def _calendar_cagr(equity: pd.Series) -> float:
    if equity.empty or len(equity) < 2:
        return 0.0
    if not isinstance(equity.index, pd.DatetimeIndex):
        return 0.0
    start = float(equity.iloc[0])
    end = float(equity.iloc[-1])
    if start <= 0:
        return 0.0
    if end <= 0:
        return -1.0
    t0 = pd.Timestamp(equity.index[0])
    t1 = pd.Timestamp(equity.index[-1])
    seconds = (t1 - t0).total_seconds()
    if seconds <= 0:
        return 0.0
    years = seconds / (365.25 * 24 * 3600)
    try:
        return float((end / start) ** (1.0 / years) - 1.0)
    except OverflowError:
        return float("inf") if end > start else float("-inf")


def _max_drawdown(equity: pd.Series) -> float:
    if equity.empty:
        return 0.0
    peak = equity.cummax()
    dd = (equity - peak) / peak
    return float(dd.min()) if not dd.empty else 0.0


def _max_drawdown_duration_days(equity: pd.Series) -> float:
    if equity.empty or len(equity) < 2:
        return 0.0
    if not isinstance(equity.index, pd.DatetimeIndex):
        return 0.0
    values = equity.to_numpy(dtype=float)
    times = pd.DatetimeIndex(equity.index)
    if (
        np.isfinite(values).all()
        and times.is_monotonic_increasing
        and not times.hasnans
    ):
        at_peak = values >= np.maximum.accumulate(values)
        peak_positions = np.flatnonzero(at_peak)
        next_positions = np.append(peak_positions[1:], len(values) - 1)
        underwater = np.append(np.diff(peak_positions) > 1, not at_peak[-1])
        if not underwater.any():
            return 0.0
        durations = times.take(next_positions[underwater]) - times.take(
            peak_positions[underwater]
        )
        return float(durations.max().total_seconds() / 86400.0)
    peak = values[0]
    peak_time = times[0]
    longest = 0.0
    in_drawdown = False
    drawdown_start = peak_time
    for idx in range(len(values)):
        value = values[idx]
        stamp = times[idx]
        if value >= peak:
            if in_drawdown:
                longest = max(
                    longest, (stamp - drawdown_start).total_seconds() / 86400.0
                )
                in_drawdown = False
            peak = value
            peak_time = stamp
            continue
        if not in_drawdown:
            in_drawdown = True
            drawdown_start = peak_time
    if in_drawdown:
        longest = max(longest, (times[-1] - drawdown_start).total_seconds() / 86400.0)
    return float(longest)


def _session_returns(equity: pd.Series) -> pd.Series:
    if equity.empty or not isinstance(equity.index, pd.DatetimeIndex):
        return bar_returns(equity)
    sessions = equity.index.normalize()
    last = equity.groupby(sessions).last()
    if len(equity) > 1 and sessions[0] == sessions[1]:
        base = pd.Series(
            [float(equity.iloc[0])], index=[last.index[0] - pd.Timedelta(days=1)]
        )
        last = pd.concat([base, last])
    return bar_returns(last)


def _expected_shortfall(daily: pd.Series, *, alpha: float = 0.95) -> float:
    if daily.empty:
        return 0.0
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha!r}")
    k = max(1, math.ceil(round((1.0 - alpha) * len(daily), 9)))
    return float(daily.nsmallest(k).mean())


def _is_constant(returns: pd.Series) -> bool:
    values = returns.dropna().to_numpy(dtype=float)
    if values.size == 0:
        return True
    scale = 1.0 + float(np.abs(values).max())
    return bool(np.ptp(values) <= 16 * np.finfo(float).eps * scale)


def equity_curve_sharpe(
    daily: pd.Series,
    rf: float = 0.0,
    periods_per_year: int = TRADING_DAYS_PER_YEAR,
) -> float:
    if daily.empty:
        return 0.0
    excess = daily - rf / periods_per_year
    if _is_constant(daily):
        return 0.0 if float(excess.mean()) == 0.0 else float("nan")
    return float(excess.mean() / excess.std(ddof=0) * np.sqrt(periods_per_year))


def _vol_annual(
    daily: pd.Series, periods_per_year: int = TRADING_DAYS_PER_YEAR
) -> float:
    if daily.empty:
        return 0.0
    return float(daily.std(ddof=0) * np.sqrt(periods_per_year))


def _paired_returns(
    equity: pd.Series, benchmark: pd.Series
) -> tuple[pd.Series, pd.Series]:
    if equity.empty or benchmark.empty:
        return pd.Series(dtype=float), pd.Series(dtype=float)
    both = pd.concat([equity, benchmark.reindex(equity.index)], axis=1)
    paired = both.pct_change(fill_method=None).iloc[1:].dropna()
    return paired.iloc[:, 0], paired.iloc[:, 1]


def _alpha_beta(
    daily: pd.Series,
    bench_daily: pd.Series,
    periods_per_year: int = TRADING_DAYS_PER_YEAR,
    rf: float = 0.0,
) -> tuple[float, float]:
    if daily.empty or bench_daily.empty:
        return 0.0, 0.0
    aligned = pd.concat([daily, bench_daily], axis=1).dropna()
    if len(aligned) < 2:
        return 0.0, 0.0
    if _is_constant(aligned.iloc[:, 1]):
        return 0.0, 0.0
    rf_per_period = rf / periods_per_year
    x = aligned.iloc[:, 1].to_numpy() - rf_per_period
    y = aligned.iloc[:, 0].to_numpy() - rf_per_period
    slope, intercept = np.polyfit(x, y, 1)
    if intercept == -1.0:
        annualized_alpha = -1.0
    elif intercept < -1.0:
        annualized_alpha = float("nan")
    else:
        log_growth = periods_per_year * np.log1p(intercept)
        max_log = np.log(np.finfo(float).max)
        annualized_alpha = (
            float("inf") if log_growth > max_log else float(np.expm1(log_growth))
        )
    return annualized_alpha, float(slope)


def _position_intervals(
    trades: Sequence[Trade],
) -> tuple[list[pd.Timestamp], list[pd.Timestamp]]:
    entries: list[pd.Timestamp] = []
    exits: list[pd.Timestamp] = []
    slot_of_lot: dict[tuple[str, int, pd.Timestamp], int] = {}
    for trade in trades:
        entry = pd.Timestamp(trade.entry_date)
        exit_ = pd.Timestamp(trade.exit_date)
        lot = (trade.ticker, trade.open_seq, entry)
        slot = slot_of_lot.get(lot) if trade.open_seq else None
        if slot is not None:
            entries[slot] = min(entries[slot], entry)
            exits[slot] = max(exits[slot], exit_)
            continue
        if trade.open_seq:
            slot_of_lot[lot] = len(entries)
        entries.append(entry)
        exits.append(exit_)
    return entries, exits


def completed_trades(
    trades: list[Trade], unresolved: tuple[UnresolvedHolding, ...]
) -> list[Trade]:
    if not unresolved:
        return trades
    held = {(lot.ticker, lot.open_seq) for lot in unresolved}
    return [t for t in trades if (t.ticker, t.open_seq) not in held]


def _exposure(
    equity_index: pd.DatetimeIndex,
    trades: Iterable[Trade],
    slot_count: int,
    unresolved: tuple[UnresolvedHolding, ...] = (),
) -> float:
    trades = list(trades)
    if (not trades and not unresolved) or len(equity_index) == 0:
        return 0.0
    changes = np.zeros(len(equity_index) + 1, dtype=np.int64)
    if unresolved:
        for lot in unresolved:
            changes[int(equity_index.searchsorted(pd.Timestamp(lot.entry_date)))] += 1
    entry_stamps, exit_stamps = _position_intervals(trades)
    entries = pd.DatetimeIndex(entry_stamps)
    exits = pd.DatetimeIndex(exit_stamps)
    starts = equity_index.searchsorted(entries, side="left")
    stops = equity_index.searchsorted(exits, side="left")
    same_bar = entries == exits
    if np.any(same_bar):
        stops = np.where(
            same_bar, equity_index.searchsorted(exits, side="right"), stops
        )
    valid = (starts < len(equity_index)) & (stops > starts)
    np.add.at(changes, starts[valid], 1)
    np.add.at(changes, np.minimum(stops[valid], len(equity_index)), -1)
    open_count = np.cumsum(changes[:-1])
    return float(open_count.mean() / max(slot_count, 1))


def _sortino(
    daily: pd.Series,
    rf: float = 0.0,
    periods_per_year: int = TRADING_DAYS_PER_YEAR,
) -> float:
    if daily.empty:
        return 0.0
    excess = daily - rf / periods_per_year
    downside_dev = float(np.sqrt(np.mean(np.minimum(excess, 0.0) ** 2)))
    if downside_dev == 0:
        return float("inf") if float(excess.mean()) > 0.0 else 0.0
    return float(excess.mean() / downside_dev * np.sqrt(periods_per_year))


def _calmar(equity: pd.Series, periods_per_year: int = TRADING_DAYS_PER_YEAR) -> float:
    if equity.empty or len(equity) < 2:
        return 0.0
    mdd = _max_drawdown(equity)
    if mdd >= 0:
        return float("inf") if _cagr(equity, periods_per_year) > 0.0 else 0.0
    return float(_cagr(equity, periods_per_year) / abs(mdd))


def _phi(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _phi_inv(p: float) -> float:
    if p <= 0.0:
        return -float("inf")
    if p >= 1.0:
        return float("inf")
    lo, hi = -8.0, 8.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if _phi(mid) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


@dataclass(frozen=True)
class SharpeMoments:
    sharpe_annual: float
    sr_per: float
    skew: float
    kurt_excess: float
    n_obs: int
    periods_per_year: int

    def as_dict(self) -> dict[str, float | int]:
        return {
            "sharpe_annual": self.sharpe_annual,
            "sr_per": self.sr_per,
            "skew": self.skew,
            "kurt_excess": self.kurt_excess,
            "n_obs": self.n_obs,
            "periods_per_year": self.periods_per_year,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SharpeMoments:
        moments = {
            key: float(data[key]) if data[key] is not None else float("nan")
            for key in ("sharpe_annual", "sr_per", "skew", "kurt_excess")
        }
        return cls(
            sharpe_annual=moments["sharpe_annual"],
            sr_per=moments["sr_per"],
            skew=moments["skew"],
            kurt_excess=moments["kurt_excess"],
            n_obs=int(data["n_obs"]),
            periods_per_year=int(data["periods_per_year"]),
        )


def sharpe_moments_from_returns(
    daily: pd.Series,
    *,
    rf: float = 0.0,
    periods_per_year: int = TRADING_DAYS_PER_YEAR,
) -> SharpeMoments | None:
    if daily.empty:
        return None
    std0 = float(daily.std(ddof=0))
    sharpe_annual = equity_curve_sharpe(daily, rf=rf, periods_per_year=periods_per_year)
    sr_per = sharpe_annual / math.sqrt(periods_per_year)
    if std0 == 0.0:
        skew = 0.0
        kurt_excess = 0.0
    else:
        skew = float(cast(Any, daily.skew()))
        kurt_excess = float(cast(Any, daily.kurt()))
    return SharpeMoments(
        sharpe_annual=float(sharpe_annual),
        sr_per=float(sr_per),
        skew=skew,
        kurt_excess=kurt_excess,
        n_obs=len(daily),
        periods_per_year=periods_per_year,
    )


def sharpe_moments_from_equity(
    equity: pd.Series,
    *,
    rf: float = 0.0,
    periods_per_year: int = TRADING_DAYS_PER_YEAR,
) -> SharpeMoments | None:
    return sharpe_moments_from_returns(
        bar_returns(equity), rf=rf, periods_per_year=periods_per_year
    )


def _psr_from_moments(
    moments: SharpeMoments,
    *,
    sr_benchmark_annual: float = 0.0,
) -> float:
    if moments.n_obs < 30:
        return 0.0
    sr_bench_per = sr_benchmark_annual / math.sqrt(moments.periods_per_year)
    denom_sq = (
        1.0
        - moments.skew * moments.sr_per
        + ((moments.kurt_excess + 2.0) / 4.0) * moments.sr_per * moments.sr_per
    )
    denom = math.sqrt(max(denom_sq, 1e-12))
    z = (moments.sr_per - sr_bench_per) * math.sqrt(max(moments.n_obs - 1, 1)) / denom
    return _phi(z)


def _validate_trial_args(
    n_trials: int, sr_trial_std_annual: float | None
) -> float | None:
    if not isinstance(n_trials, int) or isinstance(n_trials, bool) or n_trials < 1:
        raise ValueError("n_trials must be an int >= 1")
    if sr_trial_std_annual is None:
        return None
    value = float(sr_trial_std_annual)
    if not math.isfinite(value) or value < 0.0:
        raise ValueError("sr_trial_std_annual must be finite and >= 0")
    return value


def dsr_unavailable_reason(
    moments: SharpeMoments | None,
    *,
    n_trials: int,
    sr_trial_std_annual: float | None,
) -> str | None:
    if not isinstance(n_trials, int) or isinstance(n_trials, bool) or n_trials < 1:
        raise ValueError("n_trials must be an int >= 1")
    if n_trials == 1:
        return None
    if moments is None:
        return "missing_moments"
    if moments.n_obs < 30:
        return "insufficient_observations"
    if sr_trial_std_annual is None:
        return "missing_dispersion"
    value = float(sr_trial_std_annual)
    if not math.isfinite(value) or value < 0.0:
        raise ValueError("sr_trial_std_annual must be finite and >= 0")
    return None


def dsr_from_moments(
    moments: SharpeMoments | None,
    *,
    n_trials: int,
    sr_trial_std_annual: float | None,
) -> float:
    dispersion = _validate_trial_args(n_trials, sr_trial_std_annual)
    if moments is None or moments.n_obs < 30:
        return 0.0 if n_trials == 1 else float("nan")
    if n_trials == 1:
        return _psr_from_moments(moments, sr_benchmark_annual=0.0)
    if dispersion is None:
        return float("nan")
    sr0_annual = dispersion * (
        (1.0 - _EULER_MASCHERONI) * _phi_inv(1.0 - 1.0 / n_trials)
        + _EULER_MASCHERONI * _phi_inv(1.0 - 1.0 / (n_trials * math.e))
    )
    return _psr_from_moments(moments, sr_benchmark_annual=sr0_annual)


def apply_trial_context_to_metrics(
    metrics: Mapping[str, float],
    moments: SharpeMoments | None,
    *,
    n_trials: int,
    sr_trial_std_annual: float | None,
) -> dict[str, float]:
    out = {str(k): float(v) for k, v in metrics.items()}
    out.pop("dsr", None)
    out.pop("dsr_trials", None)
    if n_trials > 1:
        out["dsr"] = dsr_from_moments(
            moments, n_trials=n_trials, sr_trial_std_annual=sr_trial_std_annual
        )
        out["dsr_trials"] = float(n_trials)
    return out


def _psr(
    daily: pd.Series,
    sr_benchmark_annual: float = 0.0,
    periods_per_year: int = TRADING_DAYS_PER_YEAR,
    *,
    rf: float = 0.0,
) -> float:
    moments = sharpe_moments_from_returns(
        daily, rf=rf, periods_per_year=periods_per_year
    )
    if moments is None:
        return 0.0
    return _psr_from_moments(moments, sr_benchmark_annual=sr_benchmark_annual)


def _dsr(
    daily: pd.Series,
    n_trials: int = 1,
    sr_trial_std_annual: float | None = None,
    periods_per_year: int = TRADING_DAYS_PER_YEAR,
    *,
    rf: float = 0.0,
) -> float:
    return dsr_from_moments(
        sharpe_moments_from_returns(daily, rf=rf, periods_per_year=periods_per_year),
        n_trials=n_trials,
        sr_trial_std_annual=sr_trial_std_annual,
    )


def deflated_sharpe(
    equity: pd.Series,
    n_trials: int,
    *,
    sr_trial_std_annual: float = 0.5,
    periods_per_year: int = TRADING_DAYS_PER_YEAR,
    rf: float = 0.0,
) -> float:
    return _dsr(
        bar_returns(equity),
        n_trials=n_trials,
        sr_trial_std_annual=sr_trial_std_annual,
        periods_per_year=periods_per_year,
        rf=rf,
    )


def _invested_return(trades: Iterable[Trade]) -> float:
    trades = list(trades)
    total_cost = sum(float(t.entry_cost) for t in trades)
    total_pnl = sum(float(t.pnl) for t in trades)
    if total_cost <= 0:
        return 0.0
    return total_pnl / total_cost


def group_position_trades(trades: Iterable[Trade]) -> list[list[Trade]]:
    groups: list[list[Trade]] = []
    slot_of_lot: dict[tuple[str, int, Any], int] = {}
    for trade in trades:
        lot = (trade.ticker, trade.open_seq, trade.entry_date)
        slot = slot_of_lot.get(lot) if trade.open_seq else None
        if slot is None:
            if trade.open_seq:
                slot_of_lot[lot] = len(groups)
            groups.append([trade])
        else:
            groups[slot].append(trade)
    return groups


def position_results(trades: Iterable[Trade]) -> list[tuple[float, float]]:
    return [
        (
            sum(float(trade.pnl) for trade in group),
            sum(float(trade.entry_cost) for trade in group),
        )
        for group in group_position_trades(trades)
    ]


def position_count(trades: Iterable[Trade]) -> int:
    return len(position_results(trades))


def positive_pnl_rate(trades: Iterable[Trade]) -> float:
    positions = position_results(trades)
    return (
        float(sum(1 for pnl, _cost in positions if pnl > 0) / len(positions))
        if positions
        else 0.0
    )


def _trade_return_stats(trades: Iterable[Trade]) -> dict[str, float | int]:
    positions = position_results(trades)
    if not positions:
        return {
            "median_trade_return": 0.0,
            "avg_trade_return": 0.0,
            "best_trade_return": 0.0,
            "worst_trade_return": 0.0,
            "profit_factor": 0.0,
            "expectancy": 0.0,
            "winning_trades": 0,
            "losing_trades": 0,
        }
    returns = [pnl / cost if cost else 0.0 for pnl, cost in positions]
    profits = [pnl for pnl, _cost in positions if pnl > 0]
    losses = [abs(pnl) for pnl, _cost in positions if pnl < 0]
    gross_profit = sum(profits)
    gross_loss = sum(losses)
    if gross_loss > 0:
        profit_factor = gross_profit / gross_loss
    elif gross_profit > 0:
        profit_factor = float("inf")
    else:
        profit_factor = 0.0
    return {
        "median_trade_return": float(np.median(returns)),
        "avg_trade_return": float(np.mean(returns)),
        "best_trade_return": float(max(returns)),
        "worst_trade_return": float(min(returns)),
        "profit_factor": float(profit_factor),
        "expectancy": float(np.mean(returns)),
        "winning_trades": len(profits),
        "losing_trades": len(losses),
    }


def compute_cost_metrics(
    fees_paid: dict[str, float],
    initial_capital: float,
    net_pnl: float,
) -> dict:
    total = float(sum(float(v) for v in fees_paid.values()))
    out: dict[str, float] = {"total_fees": total}
    for name, amount in fees_paid.items():
        out[f"fee_{name}"] = float(amount)
    out["fees_pct_capital"] = total / initial_capital if initial_capital else 0.0
    out["fees_pct_net_pnl"] = total / net_pnl if net_pnl else 0.0
    return out


def compute_regime_metrics(benchmark: pd.Series, trades: list[Trade]) -> dict:
    if benchmark is None or benchmark.empty or not trades:
        return {}
    regimes = classify_regimes(benchmark)
    idx = regimes.index
    by_label: dict[str, list[float]] = {}
    for group in group_position_trades(trades):
        signal_date = group[0].signal_date
        pnl = sum(float(trade.pnl) for trade in group)
        entry_cost = sum(float(trade.entry_cost) for trade in group)
        pos = int(idx.searchsorted(pd.Timestamp(signal_date), side="right")) - 1
        label = str(regimes.iloc[pos]) if pos >= 0 else "unknown"
        by_label.setdefault(label, []).append(pnl / entry_cost if entry_cost else 0.0)
    out: dict = {}
    for label, rets in by_label.items():
        out[f"regime_{label}_trades"] = len(rets)
        out[f"regime_{label}_win_rate"] = sum(1 for r in rets if r > 0) / len(rets)
        out[f"regime_{label}_avg_return"] = sum(rets) / len(rets)
    return out


def compute_metrics(
    equity: pd.Series,
    benchmark: pd.Series,
    trades: list[Trade],
    slot_count: int,
    n_trials: int = 1,
    periods_per_year: int = TRADING_DAYS_PER_YEAR,
    sr_trial_std_annual: float | None = None,
    *,
    risk_free_rate: float = 0.0,
    holdings_value: pd.Series | None = None,
    benchmark_marks: pd.Series | None = None,
    unresolved: tuple[UnresolvedHolding, ...] = (),
    withhold: bool = False,
) -> dict:
    daily = bar_returns(equity)
    paired_daily, paired_bench = _paired_returns(
        equity, benchmark if benchmark_marks is None else benchmark_marks
    )
    starting_equity = float(equity.iloc[0]) if not equity.empty else 0.0
    final_equity = float(equity.iloc[-1]) if not equity.empty else 0.0
    total_return = (
        float(equity.iloc[-1] / equity.iloc[0] - 1.0)
        if len(equity) >= 2 and equity.iloc[0] > 0
        else 0.0
    )
    rf = float(risk_free_rate)
    alpha, beta = _alpha_beta(paired_daily, paired_bench, periods_per_year, rf)
    trades = completed_trades(trades, unresolved)
    hit_rate = positive_pnl_rate(trades)
    bench_return = (
        float(benchmark.iloc[-1] / benchmark.iloc[0] - 1.0)
        if len(benchmark) >= 2 and benchmark.iloc[0] > 0
        else 0.0
    )
    metrics = {
        "starting_equity": starting_equity,
        "final_equity": final_equity,
        "total_return": total_return,
        "cagr": _cagr(equity, periods_per_year),
        "calendar_cagr": _calendar_cagr(equity),
        "vol_annual": _vol_annual(daily, periods_per_year),
        "sharpe": equity_curve_sharpe(daily, rf=rf, periods_per_year=periods_per_year),
        "sortino": _sortino(daily, rf=rf, periods_per_year=periods_per_year),
        "calmar": _calmar(equity, periods_per_year),
        "psr": _psr(
            daily,
            sr_benchmark_annual=0.0,
            periods_per_year=periods_per_year,
            rf=rf,
        ),
        "max_drawdown": _max_drawdown(equity),
        "max_drawdown_duration_days": _max_drawdown_duration_days(equity),
        "expected_shortfall_95": _expected_shortfall(
            _session_returns(equity), alpha=0.95
        ),
        "hit_rate": hit_rate,
        "alpha_annual": alpha,
        "beta": beta,
        "exposure": _exposure(
            cast(pd.DatetimeIndex, equity.index), trades, slot_count, unresolved
        ),
        "risk_free_rate": rf,
        "benchmark_return": bench_return,
        "trade_count": position_count(trades),
        "delisted_exits": sum(1 for t in trades if t.exit_reason == "delisted"),
        "invested_return": _invested_return(trades),
    }
    settlements = sum(t.exit_reason == "settlement" for t in trades)
    if settlements:
        metrics["confirmed_settlements"] = settlements
    if unresolved:
        held_value = sum(lot.marked_value for lot in unresolved)
        metrics.update(
            unresolved_positions=len(unresolved),
            unresolved_mark_equity=held_value,
            zero_recovery_equity=final_equity - held_value,
            unrealized_pnl=sum(lot.marked_value - lot.entry_cost for lot in unresolved),
            unresolved_dividends=sum(lot.dividend_income for lot in unresolved),
        )
    if n_trials > 1:
        metrics["dsr"] = _dsr(
            daily,
            n_trials=n_trials,
            sr_trial_std_annual=sr_trial_std_annual,
            periods_per_year=periods_per_year,
            rf=rf,
        )
        metrics["dsr_trials"] = n_trials
    if holdings_value is not None:
        capital_exposure = holdings_value.reindex(equity.index).div(
            equity.where(equity > 0)
        )
        metrics["avg_capital_exposure"] = float(capital_exposure.mean())
        metrics["max_capital_exposure"] = float(capital_exposure.max())
    metrics.update(_trade_return_stats(trades))
    if unresolved or withhold:
        for key in (
            "sharpe",
            "sortino",
            "calmar",
            "psr",
            "dsr",
            "cagr",
            "calendar_cagr",
            "alpha_annual",
            "beta",
            "vol_annual",
            "max_drawdown",
            "max_drawdown_duration_days",
            "expected_shortfall_95",
        ):
            if key in metrics:
                metrics[key] = float("nan")
    return metrics


def no_trades_result(
    cfg: BacktestConfig,
    *,
    calendar: pd.Index,
    benchmark: pd.Series,
    warnings: list[str],
    selection: pd.DataFrame | None = None,
) -> BacktestResult:
    equity = pd.Series(cfg.initial_capital, index=calendar, dtype=float)
    benchmark_aligned = benchmark.reindex(calendar, method="ffill").dropna()
    metrics = compute_metrics(
        equity,
        benchmark_aligned,
        [],
        max(cfg.top, 1),
        periods_per_year=periods_per_year_for_interval(cfg.interval, cfg.market),
        risk_free_rate=float(cfg.risk_free_rate),
    )
    metrics["unique_tickers"] = 0
    return BacktestResult(
        config=cfg,
        trades=[],
        equity_curve=equity,
        benchmark_curve=benchmark_aligned,
        metrics=metrics,
        warnings=warnings,
        selection=pd.DataFrame() if selection is None else selection,
    )
