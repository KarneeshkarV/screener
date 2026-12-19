from __future__ import annotations

from pathlib import Path
from typing import Any

import click

from screener import agentio
from screener.backtester.cli_common import (
    bootstrap_options,
    resolve_report_path,
    write_tearsheet,
)
from screener.backtester.display import print_backtest, print_ledger_csv
from screener.backtester.rolling import rolling_run_options
from screener.backtester.rolling_simulation import run_rolling_backtest
from screener.backtester.workflow import BacktestRequest, resolve_backtest_run

__all__ = ["backtest_monte_carlo"]

_FLAG_FOR_FIELD = {
    "iterations": "--iterations",
    "block": "--block",
    "seed": "--seed",
    "keep_paths": "--paths",
    "ruin_threshold": "--ruin-threshold",
}


def _flag_message(error: ValueError) -> str:
    message = str(error)
    for field, flag in _FLAG_FOR_FIELD.items():
        if message.startswith(field):
            return flag + message[len(field) :]
    return message


@click.command(name="backtest-monte-carlo")
@rolling_run_options
@bootstrap_options()
@click.option(
    "--iterations",
    "mc_iterations",
    type=int,
    default=5000,
    show_default=True,
    help="Number of synthetic equity paths to draw.",
)
@click.option(
    "--block",
    "mc_block",
    type=int,
    default=20,
    show_default=True,
    help=(
        "Primary block length in bars, or the mean for stationary draws. "
        "Use 1 for independent sampling."
    ),
)
@click.option(
    "--seed",
    "mc_seed",
    type=int,
    default=42,
    show_default=True,
    help="Random seed, so a run is reproducible.",
)
@click.option(
    "--ruin-threshold",
    "mc_ruin_threshold",
    type=float,
    default=0.5,
    show_default=True,
    help="Fraction of starting capital that counts as ruin when touched.",
)
@click.option(
    "--paths",
    "mc_keep_paths",
    type=int,
    default=1000,
    show_default=True,
    help=(
        "Individual simulated paths kept to overlay on the report's fan chart. "
        "Percentile bands are computed from all iterations; 0 omits the "
        "individual path lines while still rendering the bands and realized curve."
    ),
)
@click.option(
    "--json",
    "json_path",
    type=click.Path(dir_okay=False, path_type=Path),
    default=None,
    help="Also write the raw Monte Carlo result to this JSON file.",
)
def backtest_monte_carlo(**params: Any) -> None:
    """Run a rolling backtest, then block-bootstrap its equity curve."""
    from screener.backtester.optimization.monte_carlo import (
        equity_monte_carlo_metrics,
        simulate_equity_monte_carlo_paths,
        validate_equity_monte_carlo_flags,
    )

    from screener.backtester.optimization.sensitivity import print_sensitivity

    method = params.pop("mc_bootstrap_method")
    blocks = params.pop("mc_sensitivity_blocks")
    iterations = params.pop("mc_iterations")
    block = params.pop("mc_block")
    seed = params.pop("mc_seed")
    ruin_threshold = params.pop("mc_ruin_threshold")
    keep_paths = params.pop("mc_keep_paths")
    json_path = params.pop("json_path")

    try:
        validate_equity_monte_carlo_flags(
            iterations=iterations,
            block=block,
            seed=seed,
            keep_paths=keep_paths,
            ruin_threshold=ruin_threshold,
        )
    except ValueError as exc:
        raise click.UsageError(f"{_flag_message(exc)}.") from exc

    ctx = click.get_current_context()
    request = BacktestRequest(
        mode="rolling",
        context_obj=ctx.obj,
        adv_window_was_explicit=(
            ctx.get_parameter_source("adv_window")
            == click.core.ParameterSource.COMMANDLINE
        ),
        point_in_time_was_explicit=(
            ctx.get_parameter_source("point_in_time")
            is not click.core.ParameterSource.DEFAULT
        ),
        **params,
    )
    run = resolve_backtest_run(request)
    assert run.start_date is not None and run.end_date is not None
    result = run_rolling_backtest(
        run.config,
        run.price_fetcher,
        start_date=run.start_date,
        end_date=run.end_date,
        fundamental_fetcher=run.fundamental_fetcher,
    )
    if not result.comparison_eligible:
        raise click.ClickException(
            "Cannot resample incomplete equity: " + ", ".join(result.comparison_issues)
        )
    try:
        mc, mc_paths = simulate_equity_monte_carlo_paths(
            result.equity_curve,
            iterations=iterations,
            method=method,
            sensitivity_blocks=blocks,
            block=block,
            seed=seed,
            ruin_threshold=ruin_threshold,
            keep_paths=keep_paths,
        )
    except ValueError as exc:
        raise click.ClickException(_flag_message(exc)) from exc
    result.metrics.update(equity_monte_carlo_metrics(mc))
    if mc.skip_reason:
        result.warnings.append(
            f"Monte Carlo skipped: {mc.skip_reason}. Risk estimates N/A."
        )

    generated_report = resolve_report_path(
        params["report_path"],
        params["output_csv"],
        "backtest-monte-carlo",
        open_report=bool(params["open_report"]),
    )
    if generated_report:
        write_tearsheet(
            result,
            generated_report,
            title="Monte Carlo Backtest Tear Sheet",
            extra_notes=[run.universe_note] if run.universe_note else [],
            monte_carlo=(mc, mc_paths),
        )
    if json_path:
        from screener.backtester.optimization.reporting import write_json_report

        write_json_report(
            {
                **mc.report_payload(),
                "requested_block": block,
                "source": "rolling_equity",
                "return_count": max(len(result.equity_curve) - 1, 0),
                "interval": run.config.interval,
            },
            json_path,
        )
    if params["output_csv"]:
        print_ledger_csv(result)
        return

    console = agentio.get_console()
    console.print(
        f"[dim]Rolling window: {run.start_date.isoformat()} "
        f"to {run.end_date.isoformat()}[/dim]"
    )
    if run.universe_note:
        console.print(f"[dim]Universe: {run.universe_note}[/dim]")
    console.print(f"Rolling equity - {method} bootstrap, {run.config.interval} bars")
    if mc.skip_reason:
        console.print(
            f"Monte Carlo: 0 of {mc.iterations:,} iterations completed. Risk estimates N/A."
        )
    else:
        console.print(
            f"[dim]Monte Carlo: {mc.iterations:,} iterations, {mc.bars:,} bars, "
            f"block {mc.block}, seed {mc.seed}[/dim]"
        )
    print_sensitivity(console, mc, run.config.interval)
    print_backtest(result, show_ledger=False)
    if generated_report:
        from screener.reporting import windows_report_path

        console.print(f"[green]Report:[/green] {generated_report}")
        windows_report = windows_report_path(generated_report)
        if windows_report:
            console.print(f"[green]Windows:[/green] {windows_report}")
        if params["open_report"]:
            from screener.reporting import open_report as open_report_file

            open_report_file(generated_report)
    if json_path:
        console.print(f"[green]JSON:[/green] {json_path}")
