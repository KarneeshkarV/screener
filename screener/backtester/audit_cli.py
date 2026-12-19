from __future__ import annotations

from pathlib import Path
from typing import Any

import click

from screener import agentio
from screener.backtester.audit import AuditSettings, run_backtest_audit
from screener.backtester.audit_report import print_audit, write_audit_html
from screener.backtester.cli_common import resolve_report_path
from screener.backtester.display import print_ledger_csv
from screener.backtester.optimization.reporting import write_json_report
from screener.backtester.pine import PineError
from screener.backtester.rolling import rolling_request, rolling_run_options
from screener.backtester.workflow import resolve_backtest_run


@click.command(name="backtest-audit")
@rolling_run_options
@click.option(
    "--market-paths",
    "paths",
    type=click.IntRange(min=1),
    default=100,
    show_default=True,
    help="Number of full rolling simulations, run sequentially.",
)
@click.option(
    "--block",
    type=click.IntRange(min=1),
    default=20,
    show_default=True,
    help="Fixed or mean block length in trading bars.",
)
@click.option(
    "--bootstrap-method",
    "method",
    type=click.Choice(["circular", "stationary"]),
    default="circular",
    show_default=True,
)
@click.option("--seed", type=click.IntRange(min=0), default=42, show_default=True)
@click.option(
    "--ruin-threshold",
    type=click.FloatRange(0, 1, min_open=True),
    default=0.5,
    show_default=True,
)
@click.option(
    "--train-days", type=click.IntRange(min=1), default=126, show_default=True
)
@click.option("--test-days", type=click.IntRange(min=1), default=42, show_default=True)
@click.option(
    "--embargo-days", type=click.IntRange(min=0), default=0, show_default=True
)
@click.option("--min-trades", type=click.IntRange(min=1), default=1, show_default=True)
@click.option(
    "--effective-trials",
    type=click.IntRange(min=1),
    help="Declared prior search count for a separate deflated Sharpe estimate.",
)
@click.option(
    "--stress-bps",
    type=click.FloatRange(0, 10000, min_open=True, max_open=True),
    default=10.0,
    show_default=True,
    help="Additional slippage on each side in the cost scenario.",
)
@click.option(
    "--capital-multiple",
    type=click.FloatRange(min=1, min_open=True),
    default=2.0,
    show_default=True,
)
@click.option(
    "--stress-participation",
    "participation",
    type=click.FloatRange(0, 1, min_open=True),
    default=0.05,
    show_default=True,
    help=(
        "Cap entry and exit participation. Freeze holdings during quote gaps. "
        "Sales require positive current and trailing volume."
    ),
)
@click.option("--json", "json_path", type=click.Path(dir_okay=False, path_type=Path))
def backtest_audit(json_path: Path | None, **params: Any) -> None:
    """Audit a fixed daily price strategy and rerun it on synchronized OHLCV paths.

    Uses one price snapshot and calendar-day walk-forward folds. Inadequate evidence
    withholds market estimates. Fundamentals, earnings, sectors and options need separate inputs.
    """
    if (
        json_path
        and params["report_path"]
        and json_path.resolve() == params["report_path"].resolve()
    ):
        raise click.UsageError("Use different paths for --report and --json.")
    try:
        settings = AuditSettings.model_validate(
            {name: params.pop(name) for name in AuditSettings.model_fields}
        )
        run = resolve_backtest_run(rolling_request(params))
        assert run.start_date is not None and run.end_date is not None
        audit = run_backtest_audit(
            run.config,
            run.price_fetcher,
            start_date=run.start_date,
            end_date=run.end_date,
            settings=settings,
            universe_note=run.universe_note,
        )
    except (PineError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc
    report = resolve_report_path(
        params["report_path"],
        params["output_csv"],
        "backtest-audit",
        open_report=params["open_report"],
    )
    if json_path:
        write_json_report(audit.report, json_path)
    if report:
        write_audit_html(audit, report)
    failed = audit.report["status"] == "failed"
    if params["output_csv"]:
        print_ledger_csv(audit.observed)
        if failed:
            raise click.exceptions.Exit(1)
        return
    console = agentio.get_console()
    print_audit(audit, console)
    if json_path:
        console.print(f"JSON  {json_path}", markup=False)
    if report:
        console.print(f"Report  {report}", markup=False)
        if params["open_report"]:
            from screener.reporting import open_report

            open_report(report)
    if failed:
        raise click.exceptions.Exit(1)
