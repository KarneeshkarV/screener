from __future__ import annotations

import csv
import json
import logging
import math
from collections.abc import Callable
from datetime import date, datetime, timedelta
from functools import wraps
from pathlib import Path
from typing import Any, Literal, ParamSpec, TypeVar
from typing import cast as type_cast

import click
from pydantic import ValidationError

from screener.backtester.bootstrap import BootstrapMethod
from screener.backtester.cli_common import (
    bootstrap_options,
    execution_options,
    missing_quote_option,
    resolve_min_filters,
)
from screener.backtester.execution_evidence import ExecutionEvidence
from screener.backtester.data import PriceFetcher
from screener.backtester.fundamentals import (
    fundamental_filing_lag_days,
    FundamentalFetcher,
    referenced_fundamental_fields,
    resolve_fundamental_provider,
)
from screener.backtester.models import BacktestConfig, Trade
from screener.backtester.optimization.grid import (
    grid_search,
    parameter_combinations,
    validate_optimization_grid,
)
from screener.backtester.optimization.monte_carlo import (
    simulate_monte_carlo,
    validate_equity_monte_carlo_flags,
    validate_trade_monte_carlo_flags,
)
from screener.backtester.optimization.reporting import (
    GRID_IN_SAMPLE_DISCLAIMER,
    print_grid_table,
    print_walk_forward_table,
    write_html_report,
    write_json_report,
)
from screener.backtester.optimization.walk_forward import (
    FOLD_BOUNDARY_POLICY,
    RiskFreeHurdleAmbiguity,
    generate_walk_forward_windows,
    require_daily_walk_forward_scope,
    walk_forward_optimize,
)
from screener.ledger import ExitReason
from screener.markets import get_market
from screener.commands._options import get_price_fetcher, market_option
from screener.universes import available_universes

P = ParamSpec("P")
R = TypeVar("R")
LOG = logging.getLogger(__name__)


def _parse_values(
    raw: str | None, cast: type = float, *, allow_none: bool = True
) -> list[Any]:
    if raw is None:
        return [None] if allow_none else []
    values: list[Any] = []
    for part in raw.split(","):
        item = part.strip()
        if not item:
            continue
        if allow_none and item.lower() in {"none", "null", "off"}:
            values.append(None)
        elif ":" in item:
            pieces = item.split(":")
            if len(pieces) not in {2, 3}:
                raise click.UsageError(f"Invalid range {item!r}; use start:end[:step].")
            start = float(pieces[0])
            end = float(pieces[1])
            step = float(pieces[2]) if len(pieces) == 3 else 1.0
            if not all(math.isfinite(value) for value in (start, end, step)):
                raise click.UsageError(
                    "Parameter range bounds and step must be finite."
                )
            if step <= 0:
                raise click.UsageError("Range step must be positive.")
            current = start
            while current <= end + step / 1_000_000:
                values.append(cast(current))
                current += step
        else:
            values.append(cast(item))
    return values


def _validate_hold_values(values: list[Any]) -> list[Any]:
    for value in values:
        if value is None or int(value) < 1:
            raise click.BadParameter(f"{value!r} must be >= 1", param_hint="--hold")
    return values


def _validate_n_trials_effective(value: int | None) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or int(value) < 1:
        raise click.BadParameter(
            f"{value!r} must be an int >= 1",
            param_hint="--n-trials-effective",
        )
    return int(value)


def _validate_experiment_id(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = value.strip()
    if not cleaned:
        raise click.BadParameter(
            "must be a non-empty string when provided",
            param_hint="--experiment-id",
        )
    return cleaned


def _pop_trial_identity(kwargs: dict[str, Any]) -> dict[str, Any]:
    return {
        "experiment_id": _validate_experiment_id(kwargs.pop("experiment_id", None)),
        "trial_db_path": kwargs.pop("trial_db_path", None),
        "n_trials_effective": _validate_n_trials_effective(
            kwargs.pop("n_trials_effective", None)
        ),
    }


def _check_effective_trials_fit_grid(
    trial_identity: dict[str, Any], parameter_grid: dict[str, list[Any]]
) -> None:
    effective = trial_identity.get("n_trials_effective")
    if effective is None:
        return
    nominal = len(parameter_combinations(parameter_grid))
    if effective > nominal:
        raise click.BadParameter(
            f"{effective} exceeds the {nominal} parameter combinations in the grid",
            param_hint="--n-trials-effective",
        )


def _parameter_grid(
    stop_loss, take_profit, trailing_stop, hold
) -> dict[str, list[Any]]:
    grid = {
        "stop_loss": _parse_values(stop_loss),
        "take_profit": _parse_values(take_profit),
        "trailing_stop": _parse_values(trailing_stop),
        "hold": _validate_hold_values(_parse_values(hold, int, allow_none=False)),
    }
    return {key: value for key, value in grid.items() if value}


def _base_config(
    *,
    market: str,
    end_date: date,
    hold: int,
    top: int,
    entry_expr: str | None,
    exit_expr: str | None,
    strategy_name: str | None,
    tickers: str | None,
    universe_file: str | None,
    max_universe: int,
    stop_loss: float | None,
    take_profit: float | None,
    trailing_stop: float | None,
    slippage_bps: float,
    commission_bps: float,
    initial_capital: float,
    benchmark: str | None,
    min_price: float | None,
    min_avg_dollar_volume: float | None,
    adv_window: int,
    compounding: bool,
    execution_evidence: ExecutionEvidence | None = None,
    block_circuit_lock_sells: bool = False,
    max_exit_volume_participation: float | None = None,
    missing_quote_policy: Literal["assume_delisted", "freeze"] = "assume_delisted",
    risk_free_rate: float = 0.0,
) -> BacktestConfig:
    from screener.strategies.expressions import resolve_strategy

    if strategy_name:
        strategy = resolve_strategy(strategy_name)
        entry_expr = entry_expr or strategy.entry
        exit_expr = exit_expr or strategy.exit
    if not entry_expr:
        raise click.UsageError("--entry or --strategy is required.")
    ticker_tuple = (
        tuple(t.strip() for t in tickers.split(",") if t.strip()) if tickers else None
    )
    resolved_min_price, resolved_min_adv = resolve_min_filters(
        market, min_price, min_avg_dollar_volume
    )
    if not ticker_tuple and not universe_file:
        raise click.UsageError(
            "Pass --tickers or --universe-file for optimization runs."
        )
    return BacktestConfig(
        market=market,
        as_of=end_date,
        benchmark=benchmark or get_market(market).benchmark,
        tickers=ticker_tuple,
        universe_file=universe_file,
        max_universe=int(max_universe),
        strategy_name=strategy_name,
        entry_expr=entry_expr,
        exit_expr=exit_expr,
        hold=int(hold),
        stop_loss=stop_loss,
        take_profit=take_profit,
        trailing_stop=trailing_stop,
        slippage_bps=float(slippage_bps),
        commission_bps=float(commission_bps),
        top=int(top),
        initial_capital=float(initial_capital),
        min_price=resolved_min_price,
        min_avg_dollar_volume=resolved_min_adv,
        avg_dollar_volume_window=int(adv_window),
        reinvest=True,
        missing_quote_policy=missing_quote_policy,
        execution_evidence=execution_evidence,
        block_circuit_lock_sells=block_circuit_lock_sells,
        max_exit_volume_participation=max_exit_volume_participation,
        compounding=bool(compounding),
        risk_free_rate=float(risk_free_rate),
        fundamental_fields=tuple(
            sorted(referenced_fundamental_fields(entry_expr, exit_expr))
        ),
    )


def _optimization_collaborators(
    cfg: BacktestConfig,
    parameter_grid: dict[str, list[Any]],
    provider: str | None,
    lag_days: int | None,
) -> tuple[BacktestConfig, FundamentalFetcher | None]:
    try:
        resolved = resolve_fundamental_provider(provider)
        if lag_days is None:
            lag_days = fundamental_filing_lag_days(resolved)
        fields = set(cfg.fundamental_fields)
        for params in parameter_combinations(parameter_grid):
            test_cfg = cfg.validated_update(params)
            fields |= referenced_fundamental_fields(
                test_cfg.entry_expr, test_cfg.exit_expr
            )
        if fields and resolved is None:
            raise ValueError(
                "Fundamental optimization requires --fundamentals-provider; "
                "no provider is enabled by default"
            )
        cfg = cfg.validated_update(
            {
                "fundamentals_provider": resolved,
                "fundamental_fields": tuple(sorted(fields)),
                "fundamental_lag_days": lag_days,
            }
        )
        from screener.backtester.fundamentals import build_fundamental_fetcher

        collaborator = build_fundamental_fetcher(
            resolved,
            market=cfg.market,
            fields=cfg.fundamental_fields,
            lag_days=lag_days,
        )
        validate_optimization_grid(
            cfg, parameter_grid, fundamental_fetcher=collaborator
        )
    except ValueError as exc:
        raise click.UsageError(str(exc)) from exc
    return cfg, collaborator


def _resolve_dates(start_arg, end_arg, years) -> tuple[date, date]:
    end_date = (
        end_arg.date() if isinstance(end_arg, datetime) else (end_arg or date.today())
    )
    start_date = (
        start_arg.date()
        if isinstance(start_arg, datetime)
        else (start_arg or (end_date - timedelta(days=365 * int(years))))
    )
    return start_date, end_date


def _fetcher() -> PriceFetcher:
    from screener.backtester.data import build_price_fetcher

    return get_price_fetcher(
        click.get_current_context().obj, builder=build_price_fetcher
    )


@click.group(name="optimize")
def optimize() -> None:
    """Optimize and validate backtest parameters."""


def _common_options(fn: Callable[P, R]) -> Callable[P, R]:
    options = [
        market_option(default="us"),
        execution_options,
        missing_quote_option("rolling"),
        click.option(
            "--start",
            "start_arg",
            type=click.DateTime(formats=["%Y-%m-%d"]),
            default=None,
        ),
        click.option(
            "--end", "end_arg", type=click.DateTime(formats=["%Y-%m-%d"]), default=None
        ),
        click.option("--years", type=int, default=1, show_default=True),
        click.option("--top", type=int, default=10, show_default=True),
        click.option("--entry", "entry_expr", default=None),
        click.option("--exit", "exit_expr", default=None),
        click.option("--strategy", "strategy_name", default=None),
        click.option(
            "--fundamentals-provider",
            default=None,
            help="Explicit fundamental provider; disabled by default.",
        ),
        click.option(
            "--fundamental-lag-days",
            type=click.IntRange(min=0),
            default=None,
            help="Reporting lag in days; defaults to the provider's filing lag.",
        ),
        click.option("--tickers", default=None),
        click.option("--universe-file", default=None),
        click.option("--max-universe", type=int, default=200, show_default=True),
        click.option("--stop-loss", default="none,0.05,0.08,0.10"),
        click.option("--take-profit", default="none,0.10,0.15,0.20"),
        click.option("--trailing-stop", default="none,0.08,0.10"),
        click.option("--hold", default="10,20,30"),
        click.option("--slippage-bps", type=float, default=0.0),
        click.option("--commission-bps", type=float, default=0.0),
        click.option("--initial-capital", type=float, default=100_000.0),
        click.option(
            "--risk-free-rate",
            type=float,
            default=0.0,
            show_default=True,
            help=(
                "Annual risk-free hurdle for excess-return Sharpe/Sortino/PSR/DSR "
                "(fraction). Default 0.0. Not cash interest on idle balances."
            ),
        ),
        click.option(
            "--compounding/--no-compounding",
            default=True,
            show_default=True,
            help=(
                "Grow the per-slot budget with realized equity, matching the "
                "backtest commands. Pass --no-compounding to tune against a "
                "frozen-slot baseline."
            ),
        ),
        click.option("--benchmark", default=None),
        click.option("--min-price", type=float, default=None),
        click.option(
            "--min-avg-dollar-volume",
            type=float,
            default=None,
            help="Minimum rolling turnover in market currency (INR for India; close*volume).",
        ),
        click.option("--adv-window", type=int, default=20),
        click.option(
            "--metric",
            type=click.Choice(
                [
                    "sharpe",
                    "sortino",
                    "profit_factor",
                    "risk_adjusted_return",
                    "calmar",
                    "total_return",
                ]
            ),
            default="sharpe",
        ),
        click.option("--min-trades", type=int, default=1, show_default=True),
        click.option("--top-n", type=int, default=10, show_default=True),
        click.option("--workers", type=int, default=1, show_default=True),
        click.option(
            "--cache", "cache_path", type=click.Path(path_type=Path), default=None
        ),
        click.option(
            "--experiment-id",
            default=None,
            help=(
                "Explicit research-family id for the trial register. Reuse the "
                "same value across repeated searches so rejected trials share "
                "one history. Default auto-id fragments when base settings change."
            ),
        ),
        click.option(
            "--trial-db",
            "trial_db_path",
            type=click.Path(path_type=Path),
            default=None,
            help=(
                "SQLite trial-register path. Reuse with --experiment-id for one "
                "family history. Default: ~/.screener/optimizer_trials.db "
                "(or SCREENER_OPTIMIZER_TRIALS_DB)."
            ),
        ),
        click.option(
            "--n-trials-effective",
            type=int,
            default=None,
            help=(
                "Optional correlated-trial count for Deflated Sharpe (int >= 1). "
                "Must not exceed registered nominal trials at DSR time. Omit to "
                "use the register's nominal count."
            ),
        ),
        click.option(
            "--json", "json_path", type=click.Path(path_type=Path), default=None
        ),
        click.option(
            "--html", "html_path", type=click.Path(path_type=Path), default=None
        ),
    ]

    @wraps(fn)
    def checked_command(*args: P.args, **kwargs: P.kwargs) -> R:
        try:
            return fn(*args, **kwargs)
        except RiskFreeHurdleAmbiguity as exc:
            raise click.ClickException(str(exc)) from exc
        except ValidationError as exc:
            raise click.UsageError(str(exc)) from exc

    wrapped = checked_command
    for option in reversed(options):
        wrapped = option(wrapped)
    return wrapped


@optimize.command(name="grid")
@_common_options
def optimize_grid(**kwargs) -> None:
    """Run exhaustive grid search over parameter ranges."""
    start_date, end_date = _resolve_dates(
        kwargs.pop("start_arg"), kwargs.pop("end_arg"), kwargs.pop("years")
    )
    trial_identity = _pop_trial_identity(kwargs)
    parameter_grid = _parameter_grid(
        kwargs["stop_loss"],
        kwargs["take_profit"],
        kwargs["trailing_stop"],
        kwargs["hold"],
    )
    _check_effective_trials_fit_grid(trial_identity, parameter_grid)
    cfg = _base_config(
        market=kwargs["market"],
        end_date=end_date,
        hold=_parse_values(kwargs["hold"], int, allow_none=False)[0],
        top=kwargs["top"],
        entry_expr=kwargs["entry_expr"],
        exit_expr=kwargs["exit_expr"],
        strategy_name=kwargs["strategy_name"],
        tickers=kwargs["tickers"],
        universe_file=kwargs["universe_file"],
        max_universe=kwargs["max_universe"],
        stop_loss=None,
        take_profit=None,
        trailing_stop=None,
        slippage_bps=kwargs["slippage_bps"],
        commission_bps=kwargs["commission_bps"],
        initial_capital=kwargs["initial_capital"],
        benchmark=kwargs["benchmark"],
        min_price=kwargs["min_price"],
        min_avg_dollar_volume=kwargs["min_avg_dollar_volume"],
        adv_window=kwargs["adv_window"],
        compounding=kwargs["compounding"],
        missing_quote_policy=kwargs["missing_quote_policy"],
        block_circuit_lock_sells=kwargs["block_circuit_lock_sells"],
        max_exit_volume_participation=kwargs["max_exit_volume_participation"],
        execution_evidence=kwargs["execution_evidence"],
        risk_free_rate=kwargs["risk_free_rate"],
    )
    cfg, fundamental_fetcher = _optimization_collaborators(
        cfg,
        parameter_grid,
        kwargs["fundamentals_provider"],
        kwargs["fundamental_lag_days"],
    )
    results = grid_search(
        cfg,
        _fetcher(),
        parameter_grid,
        metric=kwargs["metric"],
        top_n=kwargs["top_n"],
        min_trades=kwargs["min_trades"],
        max_workers=kwargs["workers"],
        cache_path=kwargs["cache_path"],
        runner="rolling",
        start_date=start_date,
        end_date=end_date,
        fundamental_fetcher=fundamental_fetcher,
        **trial_identity,
    )
    print_grid_table(results)
    payload = [result.model_dump(mode="json") for result in results]
    if kwargs["json_path"]:
        write_json_report(
            {"warning": GRID_IN_SAMPLE_DISCLAIMER, "results": payload},
            kwargs["json_path"],
        )
    if kwargs["html_path"]:
        write_html_report(
            payload,
            kwargs["html_path"],
            "Grid Search Report",
            disclaimer=GRID_IN_SAMPLE_DISCLAIMER,
        )


@optimize.command(name="walk-forward")
@_common_options
@click.option(
    "--train-days",
    type=int,
    default=252,
    show_default=True,
    help="Training window length in calendar days (not sessions).",
)
@click.option(
    "--test-days",
    type=int,
    default=63,
    show_default=True,
    help=(
        "Test window length in calendar days (not sessions). Each fold "
        f"force-closes flat ({FOLD_BOUNDARY_POLICY})."
    ),
)
@click.option(
    "--step-days",
    type=int,
    default=None,
    help="Step between folds in calendar days (default: test-days).",
)
@click.option(
    "--embargo-days",
    type=int,
    default=0,
    show_default=True,
    help="Gap in calendar days between train_end and test_start.",
)
def optimize_walk_forward(
    train_days, test_days, step_days, embargo_days, **kwargs
) -> None:
    """Run rolling train/test walk-forward optimization.

    Daily interval only. Train/test/step lengths are calendar days.
    Each fold force-closes flat at the test boundary; the next fold restarts
    flat at carried capital. Trial register records training-fold searches
    only; test scores are not written into DSR context.
    """
    start_date, end_date = _resolve_dates(
        kwargs.pop("start_arg"), kwargs.pop("end_arg"), kwargs.pop("years")
    )
    trial_identity = _pop_trial_identity(kwargs)
    parameter_grid = _parameter_grid(
        kwargs["stop_loss"],
        kwargs["take_profit"],
        kwargs["trailing_stop"],
        kwargs["hold"],
    )
    _check_effective_trials_fit_grid(trial_identity, parameter_grid)
    cfg = _base_config(
        market=kwargs["market"],
        end_date=end_date,
        hold=_parse_values(kwargs["hold"], int, allow_none=False)[0],
        top=kwargs["top"],
        entry_expr=kwargs["entry_expr"],
        exit_expr=kwargs["exit_expr"],
        strategy_name=kwargs["strategy_name"],
        tickers=kwargs["tickers"],
        universe_file=kwargs["universe_file"],
        max_universe=kwargs["max_universe"],
        stop_loss=None,
        take_profit=None,
        trailing_stop=None,
        slippage_bps=kwargs["slippage_bps"],
        commission_bps=kwargs["commission_bps"],
        initial_capital=kwargs["initial_capital"],
        benchmark=kwargs["benchmark"],
        min_price=kwargs["min_price"],
        min_avg_dollar_volume=kwargs["min_avg_dollar_volume"],
        adv_window=kwargs["adv_window"],
        compounding=kwargs["compounding"],
        missing_quote_policy=kwargs["missing_quote_policy"],
        block_circuit_lock_sells=kwargs["block_circuit_lock_sells"],
        max_exit_volume_participation=kwargs["max_exit_volume_participation"],
        execution_evidence=kwargs["execution_evidence"],
        risk_free_rate=kwargs["risk_free_rate"],
    )
    try:
        require_daily_walk_forward_scope(cfg, parameter_grid)
        generate_walk_forward_windows(
            start_date,
            end_date,
            train_days=train_days,
            test_days=test_days,
            step_days=step_days,
            embargo_days=embargo_days,
        )
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc
    cfg, fundamental_fetcher = _optimization_collaborators(
        cfg,
        parameter_grid,
        kwargs["fundamentals_provider"],
        kwargs["fundamental_lag_days"],
    )
    summary = walk_forward_optimize(
        cfg,
        _fetcher(),
        parameter_grid,
        start_date=start_date,
        end_date=end_date,
        train_days=train_days,
        test_days=test_days,
        step_days=step_days,
        embargo_days=embargo_days,
        metric=kwargs["metric"],
        min_trades=kwargs["min_trades"],
        max_workers=kwargs["workers"],
        cache_path=kwargs["cache_path"],
        fundamental_fetcher=fundamental_fetcher,
        **trial_identity,
    )
    print_walk_forward_table(summary)
    payload = summary.model_dump(mode="json")
    if kwargs["json_path"]:
        write_json_report(payload, kwargs["json_path"])
    if kwargs["html_path"]:
        write_html_report(payload, kwargs["html_path"], "Walk-Forward Report")


def _ledger_stamp(value: object) -> date | datetime:
    text = str(value).strip()
    try:
        return date.fromisoformat(text)
    except ValueError:
        return datetime.fromisoformat(text)


def _opt_float(value: Any, default: float = 0.0) -> float:
    if value is None:
        return default
    if isinstance(value, str):
        value = value.strip()
        if not value:
            return default
    return float(value)


def _opt_int(value: Any, default: int = 0) -> int:
    if value is None:
        return default
    if isinstance(value, bool):
        raise ValueError(f"Expected integer value, got {value!r}")
    if isinstance(value, str):
        value = value.strip()
        if not value:
            return default
        try:
            return int(value)
        except ValueError:
            parsed = float(value)
            if math.isfinite(parsed) and parsed.is_integer():
                return int(parsed)
            raise ValueError(f"Expected integer value, got {value!r}") from None
    if isinstance(value, float):
        if math.isfinite(value) and value.is_integer():
            return int(value)
        raise ValueError(f"Expected integer value, got {value!r}")
    return int(value)


def _load_trades(path: Path) -> list[Trade]:
    rows: list[dict[str, Any]]
    if path.suffix.lower() == ".json":
        data = json.loads(path.read_text())
        if isinstance(data, dict) and data.get("unresolved_holdings"):
            raise ValueError("Cannot validate a ledger with unresolved holdings")
        rows = data.get("trades", data) if isinstance(data, dict) else data
        if any(row.get("unresolved_holdings") for row in rows):
            raise ValueError("Cannot validate a ledger with unresolved holdings")
    else:
        with path.open(newline="") as fh:
            reader = csv.DictReader(fh)
            fieldnames = reader.fieldnames or []
            rows = list(reader)
        if "unresolved_holdings" in fieldnames:
            raise ValueError("Cannot validate a ledger with unresolved holdings")
        if rows and "open_seq" not in fieldnames:
            LOG.warning(
                "Trade CSV %s has no 'open_seq' column; partial-exit tranches "
                "cannot be collapsed into positions and will be treated as "
                "separate trades.",
                path,
            )
    trades: list[Trade] = []
    for idx, row in enumerate(rows, start=1):
        trades.append(
            Trade(
                ticker=str(row.get("ticker", "")),
                rank=_opt_int(row.get("rank"), idx),
                signal_date=_ledger_stamp(
                    row.get("signal_date") or row.get("entry_date")
                ),
                entry_date=_ledger_stamp(row.get("entry_date")),
                entry_price=_opt_float(row.get("entry_price")),
                exit_date=_ledger_stamp(row.get("exit_date")),
                exit_price=_opt_float(row.get("exit_price")),
                exit_reason=type_cast(
                    ExitReason, str(row.get("exit_reason") or "time")
                ),
                shares=_opt_float(row.get("shares")),
                entry_cost=_opt_float(row.get("entry_cost")),
                exit_value=_opt_float(row.get("exit_value")),
                pnl=_opt_float(row.get("pnl")),
                return_pct=_opt_float(row.get("return_pct")),
                dividend_income=_opt_float(row.get("dividend_income")),
                open_seq=_opt_int(row.get("open_seq")),
            )
        )
    return trades


_VALIDATE_FLAG_FOR_FIELD = {
    "iterations": "--iterations",
    "seed": "--seed",
    "initial_capital": "--initial-capital",
    "ruin_threshold": "--ruin-threshold",
    "slot_count": "--slot-count",
}


def _validate_flag_message(error: ValueError) -> str:
    message = str(error)
    for field, flag in _VALIDATE_FLAG_FOR_FIELD.items():
        if message.startswith(field):
            return flag + message[len(field) :]
    return message


@optimize.command(name="validate")
@click.option(
    "--trades",
    "trades_path",
    type=click.Path(path_type=Path, exists=True),
    required=True,
)
@click.option("--iterations", type=int, default=5000, show_default=True)
@click.option("--seed", type=int, default=42, show_default=True)
@click.option("--initial-capital", type=float, default=100_000.0, show_default=True)
@click.option("--ruin-threshold", type=float, default=0.5, show_default=True)
@click.option(
    "--slot-count",
    "--slots",
    "slot_count",
    type=int,
    default=None,
    help="Concurrent portfolio slots for return weighting; defaults to peak concurrent open positions in the ledger.",
)
@click.option("--json", "json_path", type=click.Path(path_type=Path), default=None)
def optimize_validate(
    trades_path,
    iterations,
    seed,
    initial_capital,
    ruin_threshold,
    slot_count,
    json_path,
) -> None:
    """Run Monte Carlo stress testing on an existing trade ledger."""
    from rich.console import Console
    from rich.table import Table

    try:
        validate_trade_monte_carlo_flags(
            iterations=iterations,
            seed=seed,
            initial_capital=float(initial_capital),
            ruin_threshold=float(ruin_threshold),
            slot_count=slot_count,
        )
    except ValueError as exc:
        raise click.UsageError(_validate_flag_message(exc)) from exc

    try:
        trades = _load_trades(trades_path)
        result = simulate_monte_carlo(
            trades,
            iterations=iterations,
            seed=seed,
            initial_capital=initial_capital,
            ruin_threshold=ruin_threshold,
            slot_count=slot_count,
        )
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc
    table = Table(title="Monte Carlo Validation", show_header=True, header_style="bold")
    table.add_column("Metric")
    table.add_column("Value", justify="right")
    payload = {
        **result.report_payload(),
        "source": "trade_ledger",
        "method": "position_bootstrap",
        "ruin_threshold": ruin_threshold,
    }
    for key, value in payload.items():
        if value is None:
            table.add_row(key, "N/A")
        elif isinstance(value, float):
            table.add_row(key, f"{value:.4f}")
        else:
            table.add_row(key, str(value))
    Console().print(table)
    if json_path:
        write_json_report(payload, json_path)


def _parse_param_specs(params: tuple[str, ...]) -> dict[str, list[Any]]:
    grid: dict[str, list[Any]] = {}
    for spec in params:
        if "=" not in spec:
            raise click.UsageError(
                f"Invalid --param {spec!r}; expected name=v1,v2[,...]."
            )
        name, raw = spec.split("=", 1)
        name = name.strip()
        if not name:
            raise click.UsageError(f"Invalid --param {spec!r}; missing name.")
        if name not in BacktestConfig.model_fields:
            raise click.UsageError(f"Unknown optimization parameter {name!r}.")
        cast: type = int if name in {"hold", "top"} else float
        allow_none = name not in {"hold", "top"}
        values = _parse_values(raw, cast, allow_none=allow_none)
        if not values:
            raise click.UsageError(f"No values parsed from --param {spec!r}.")
        if name == "hold":
            _validate_hold_values(values)
        grid[name] = values
    return grid


def pit_active_membership(
    symbols: tuple[str, ...],
    windows: tuple[tuple[str, date, date | None], ...],
    *,
    start_date: date,
    end_date: date,
) -> tuple[tuple[str, ...], tuple[tuple[str, date, date | None], ...]]:
    if not windows:
        return symbols, windows
    known = set(symbols)
    active_windows = tuple(
        window
        for window in windows
        if window[0] in known
        and window[1] <= end_date
        and (window[2] is None or window[2] > start_date)
    )
    active = {symbol for symbol, _from, _until in active_windows}
    return tuple(symbol for symbol in symbols if symbol in active), active_windows


def _resolve_universe_tickers(
    *,
    market: str,
    tickers: str | None,
    universe_file: str | None,
    universe: str | None,
    end_date: date,
    max_universe: int,
) -> tuple[str | None, str | None]:
    if tickers or universe_file:
        return tickers, universe_file
    if universe is None:
        return tickers, universe_file
    from screener.universes import (
        UniverseRequest,
        UniverseSource,
        resolve_universe,
    )

    symbols = resolve_universe(
        UniverseRequest(
            source=UniverseSource.INDEX_PIT,
            index_name=universe,
            as_of=end_date,
        )
    )
    if max_universe and max_universe > 0:
        symbols = symbols[: int(max_universe)]
    if not symbols:
        raise click.UsageError(f"Universe {universe!r} resolved to zero symbols.")
    return ",".join(symbols), None


@optimize.command(name="research-report")
@_common_options
@click.option(
    "--param",
    "param_specs",
    multiple=True,
    help='Parameter grid entry as name=v1,v2 (e.g. "hold=5,10"). Repeatable. '
    "When set, replaces the default stop/take/trail/hold grid.",
)
@click.option(
    "--universe",
    type=click.Choice(list(available_universes())),
    default=None,
    help="Index universe when --tickers/--universe-file are omitted.",
)
@click.option(
    "--point-in-time/--no-point-in-time",
    default=True,
    show_default=True,
    help=(
        "Gate --universe candidates on point-in-time membership. On by default "
        "and downgraded with a warning when no membership history is available; "
        "pass it explicitly to make that an error instead."
    ),
)
@click.option(
    "--train-days",
    type=int,
    default=252,
    show_default=True,
    help="Training window length in calendar days (not sessions).",
)
@click.option(
    "--test-days",
    type=int,
    default=63,
    show_default=True,
    help=(
        "Test window length in calendar days (not sessions). Each fold "
        f"force-closes flat ({FOLD_BOUNDARY_POLICY})."
    ),
)
@click.option(
    "--step-days",
    type=int,
    default=63,
    show_default=True,
    help="Step between folds in calendar days.",
)
@click.option(
    "--embargo-days",
    type=int,
    default=0,
    show_default=True,
    help="Gap in calendar days between train_end and test_start.",
)
@click.option("--mc-iterations", type=int, default=1000, show_default=True)
@click.option("--mc-seed", type=int, default=42, show_default=True)
@click.option("--mc-block", type=int, default=20, show_default=True)
@bootstrap_options(research=True)
@click.option("--ruin-threshold", type=float, default=0.5, show_default=True)
@click.option(
    "--out",
    "out_path",
    type=click.Path(path_type=Path),
    required=True,
    help="Output path stem; writes <out>.json and <out>.html.",
)
def research_report(
    param_specs: tuple[str, ...],
    universe: str | None,
    point_in_time: bool,
    train_days: int,
    test_days: int,
    step_days: int,
    embargo_days: int,
    mc_iterations: int,
    mc_seed: int,
    mc_block: int,
    mc_bootstrap_method: BootstrapMethod,
    mc_sensitivity_blocks: tuple[int, ...],
    ruin_threshold: float,
    out_path: Path,
    **kwargs: Any,
) -> None:
    """One-command research report: grid → walk-forward → Monte Carlo.

    Full-period grid is descriptive only. Walk-forward selects parameters on
    each training fold from the original complete grid. Monte Carlo uses the
    equity block bootstrap on the combined OOS equity path. Inadequate OOS
    evidence yields INSUFFICIENT DATA rather than PASS. Daily interval only;
    train/test/step are calendar days; folds force-close flat. Evidence
    thresholds are data-integrity checks, not alpha proof.

    Reuses a single price fetcher across all stages. Writes ``<out>.json`` and
    ``<out>.html`` plus a concise stdout summary.
    """
    from screener.backtester.optimization.research_report import run_research_report

    start_date, end_date = _resolve_dates(
        kwargs.pop("start_arg"), kwargs.pop("end_arg"), kwargs.pop("years")
    )
    kwargs.pop("json_path", None)
    kwargs.pop("html_path", None)
    trial_identity = _pop_trial_identity(kwargs)

    if param_specs:
        parameter_grid = _parse_param_specs(param_specs)
    else:
        parameter_grid = _parameter_grid(
            kwargs["stop_loss"],
            kwargs["take_profit"],
            kwargs["trailing_stop"],
            kwargs["hold"],
        )
    if not parameter_grid:
        raise click.UsageError(
            "Empty parameter grid; pass --param and/or hold/stop/take/trail ranges."
        )

    _check_effective_trials_fit_grid(trial_identity, parameter_grid)

    hold_values = parameter_grid.get("hold") or _validate_hold_values(
        _parse_values(kwargs["hold"], int, allow_none=False)
    )
    hold0 = int(hold_values[0])
    top_values = parameter_grid.get("top")
    top0 = int(top_values[0]) if top_values else int(kwargs["top"])

    point_in_time_was_explicit = (
        click.get_current_context().get_parameter_source("point_in_time")
        is not click.core.ParameterSource.DEFAULT
    )
    membership_windows: tuple[tuple[str, date, date | None], ...] = ()
    membership_added: tuple[tuple[str, date], ...] = ()
    universe_warnings: tuple[str, ...] = ()
    tickers_csv, universe_file = kwargs["tickers"], kwargs["universe_file"]
    if universe and not tickers_csv and not universe_file:
        from screener.universes import load_sp500_membership, load_universe_selection

        try:
            selection = load_universe_selection(
                universe,
                market=kwargs["market"],
                as_of=end_date,
                start=start_date,
                point_in_time=point_in_time,
            )
        except ValueError as exc:
            raise click.UsageError(str(exc)) from exc
        symbols = selection.symbols
        universe_warnings = selection.warnings
        membership_windows = selection.membership_windows
        if membership_windows:
            symbols, membership_windows = pit_active_membership(
                symbols,
                membership_windows,
                start_date=start_date,
                end_date=end_date,
            )
            if not symbols:
                raise click.UsageError(
                    f"Universe {universe!r} had no point-in-time member eligible "
                    f"between {start_date.isoformat()} and {end_date.isoformat()}."
                )
        max_universe = int(kwargs["max_universe"])
        if max_universe > 0:
            if membership_windows and len(symbols) > max_universe:
                universe_warnings += (
                    f"--max-universe {max_universe} ignored for point-in-time "
                    f"membership; kept all {len(symbols)} symbols with windows "
                    f"overlapping {start_date.isoformat()}..{end_date.isoformat()} "
                    "because capping would drop later index additions.",
                )
            else:
                symbols = symbols[:max_universe]
        if not symbols:
            raise click.UsageError(f"Universe {universe!r} resolved to zero symbols.")
        tickers_csv = ",".join(symbols)
        membership_windows = tuple(w for w in membership_windows if w[0] in symbols)
        if not point_in_time:
            universe_warnings += (
                "Point-in-time membership is off; using a static universe with survivorship bias.",
            )
        elif not membership_windows:
            if point_in_time_was_explicit:
                raise click.UsageError(
                    f"--point-in-time is unavailable: universe {universe!r} served "
                    "no membership history for this window."
                )
            if universe == "sp500":
                try:
                    added_by_symbol = load_sp500_membership(as_of=end_date)
                except (OSError, ValueError, RuntimeError) as exc:
                    added_by_symbol = {}
                    universe_warnings += (
                        f"'date added' membership is unavailable ({exc}).",
                    )
                membership_added = tuple(
                    (symbol, added)
                    for symbol, added in added_by_symbol.items()
                    if added is not None and symbol in symbols
                )
            if membership_added:
                universe_warnings += (
                    "Point-in-time membership unavailable; gating entries on the "
                    "'date added' column, so removed ex-members are not "
                    "reconstructed (survivorship bias).",
                )
            else:
                universe_warnings += (
                    "Point-in-time membership unavailable; using a static universe with survivorship bias.",
                )
    cfg = _base_config(
        market=kwargs["market"],
        end_date=end_date,
        hold=hold0,
        top=top0,
        entry_expr=kwargs["entry_expr"],
        exit_expr=kwargs["exit_expr"],
        strategy_name=kwargs["strategy_name"],
        tickers=tickers_csv,
        universe_file=universe_file,
        max_universe=kwargs["max_universe"],
        stop_loss=None,
        take_profit=None,
        trailing_stop=None,
        slippage_bps=kwargs["slippage_bps"],
        commission_bps=kwargs["commission_bps"],
        initial_capital=kwargs["initial_capital"],
        benchmark=kwargs["benchmark"],
        min_price=kwargs["min_price"],
        min_avg_dollar_volume=kwargs["min_avg_dollar_volume"],
        adv_window=kwargs["adv_window"],
        compounding=kwargs["compounding"],
        missing_quote_policy=kwargs["missing_quote_policy"],
        block_circuit_lock_sells=kwargs["block_circuit_lock_sells"],
        max_exit_volume_participation=kwargs["max_exit_volume_participation"],
        execution_evidence=kwargs["execution_evidence"],
        risk_free_rate=kwargs["risk_free_rate"],
    )
    cfg = cfg.validated_update(
        {
            "membership_windows": membership_windows,
            "membership_added": membership_added,
        }
    )
    cfg, fundamental_fetcher = _optimization_collaborators(
        cfg,
        parameter_grid,
        kwargs["fundamentals_provider"],
        kwargs["fundamental_lag_days"],
    )
    try:
        require_daily_walk_forward_scope(cfg, parameter_grid)
        generate_walk_forward_windows(
            start_date,
            end_date,
            train_days=train_days,
            test_days=test_days,
            step_days=step_days,
            embargo_days=embargo_days,
        )
        validate_equity_monte_carlo_flags(
            iterations=int(mc_iterations),
            block=int(mc_block),
            seed=int(mc_seed),
            keep_paths=0,
            ruin_threshold=float(ruin_threshold),
        )
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc
    run_research_report(
        cfg,
        _fetcher(),
        parameter_grid,
        start_date=start_date,
        end_date=end_date,
        train_days=train_days,
        test_days=test_days,
        step_days=step_days,
        embargo_days=embargo_days,
        metric=kwargs["metric"],
        min_trades=kwargs["min_trades"],
        max_workers=kwargs["workers"],
        cache_path=kwargs["cache_path"],
        mc_iterations=mc_iterations,
        mc_seed=mc_seed,
        mc_block=mc_block,
        mc_bootstrap_method=mc_bootstrap_method,
        mc_sensitivity_blocks=mc_sensitivity_blocks,
        ruin_threshold=ruin_threshold,
        fundamental_fetcher=fundamental_fetcher,
        universe_warnings=universe_warnings,
        top_n=kwargs["top_n"],
        out_path=out_path,
        **trial_identity,
    )
