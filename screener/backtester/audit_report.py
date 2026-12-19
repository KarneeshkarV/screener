"""Console and standalone HTML views of the same strict audit payload."""

from __future__ import annotations

import json
from html import escape
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.table import Table

from screener.backtester.audit import BacktestAudit
from screener.html_report import html_page
from screener.report_theme import chart_html, line_chart

_STATUS = {
    "failed": "Failed checks",
    "insufficient_data": "Insufficient data",
    "unsupported": "Unsupported market replay",
    "review": "Review assumptions",
}
_METRICS = {
    "return_p05": "Return p05",
    "median_return": "Median return",
    "return_p95": "Return p95",
    "drawdown_p05": "Drawdown p05",
    "worst_drawdown": "Worst drawdown",
    "probability_of_profit": "Probability of profit",
    "risk_of_ruin": "Ruin probability",
    "probability_below_benchmark": "Below benchmark",
    "probability_no_trades": "No trades",
    "probability_unrecovered": "Unrecovered drawdown",
    "median_recovery_bars": "Recovery bars if recovered",
    "median_trades": "Median positions",
}


def _pct(value: float | None) -> str:
    return f"{value:.2%}" if value is not None else "N/A"


def _num(value: float | None) -> str:
    return f"{value:,.2f}" if value is not None else "N/A"


def _summary(report: dict[str, Any]) -> dict[str, str]:
    observed, wf, replay = (
        report["observed"],
        report["walk_forward"],
        report["market_replay"],
    )
    return {
        "Observed return": _pct(observed["return"]),
        "Benchmark": _pct(observed["benchmark_return"]),
        "Out-of-sample return": _pct(wf["metrics"].get("total_return"))
        if wf["integrity_passed"]
        else "N/A",
        "Eligible folds": f"{len(wf['folds'])} / {wf['evidence']['generated_folds']}",
        "Completed paths": f"{replay['completed_iterations']} / {replay['requested_iterations']}",
    }


def _path_metrics(replay: dict[str, Any]) -> dict[str, str]:
    estimates = replay["estimates"]
    if estimates is None:
        return {}
    return {
        label: (_num if key in ("median_recovery_bars", "median_trades") else _pct)(
            estimates[key]
        )
        for key, label in _METRICS.items()
    }


def print_audit(audit: BacktestAudit, console: Console) -> None:
    report = audit.report
    console.print(f"Backtest audit - {_STATUS[report['status']]}", style="bold")
    for name, value in _summary(report).items():
        console.print(f"{name}  {value}")
    table = Table("Check", "Status", "Evidence")
    for row in report["checks"]:
        table.add_row(row["name"], row["status"].upper(), row["detail"])
    console.print(table)
    replay = report["market_replay"]
    console.print(
        f"Full-window market replay - {replay['method']}, block {replay['block']}, seed {replay['seed']}"
    )
    if replay["reason"]:
        console.print("Risk estimates N/A. " + replay["reason"], markup=False)
    else:
        for name, value in _path_metrics(replay).items():
            console.print(f"{name}  {value}")
    for scenario in report["scenarios"]:
        status = _pct(scenario["return"]) if scenario["eligible"] else "Unresolved"
        console.print(f"{scenario['name']}  {status}")
    for warning in report["warnings"]:
        console.print(warning, markup=False)


_CSS = """
main { display: grid; gap: var(--gap); grid-template-columns: repeat(2, minmax(0, 1fr)); }
main > *, header, .check { overflow-wrap: anywhere; }
h2 { font-size: 17px; }
.check { display: grid; grid-template-columns: 96px 184px minmax(0,1fr); gap: 10px;
    border-bottom: 1px solid var(--line-soft); padding: 9px 0; font-size: 13px; align-items: baseline; }
.check .badge { justify-self: start; text-transform: uppercase; white-space: nowrap; }
.badge.unknown { background: var(--surface-2); color: var(--muted); }
.pair { display: flex; justify-content: space-between; gap: 8px; font-size: 13px;
    border-bottom: 1px solid var(--line-soft); padding: 6px 0; font-variant-numeric: tabular-nums; }
.pair strong { white-space: nowrap; }
#scenarios .data-table td:first-child { width: 40%; min-width: 160px; white-space: normal; }
summary { cursor: pointer; font-weight: 600; }
pre { white-space: pre-wrap; }
@media(max-width: 800px) {
  main { grid-template-columns: minmax(0,1fr); }
  .metrics .metric:last-child { grid-column: 1 / -1; }
  .check { grid-template-columns: 96px minmax(0,1fr); gap: 4px; }
  .check span:last-child { grid-column: 1 / -1; }
}
"""


def _pairs(metrics: dict[str, str]) -> str:
    return "".join(
        f'<div class="pair"><span>{escape(name)}</span><strong>{escape(value)}</strong></div>'
        for name, value in metrics.items()
    )


def _checks(report: dict[str, Any]) -> str:
    colors = {
        "pass": "good",
        "fail": "critical",
        "unknown": "unknown",
        "warn": "warning",
    }
    return "".join(
        f'<div class="check"><span class="badge {colors[c["status"]]}">{escape(c["status"])}</span>'
        f"<strong>{escape(c['name'])}</strong><span>{escape(c['detail'])}</span></div>"
        for c in report["checks"]
    )


def _table(headers: tuple[str, ...], rows: list[tuple[str, ...]]) -> str:
    if not rows:
        return '<p class="empty">No eligible rows.</p>'
    head = "".join(f"<th>{escape(h)}</th>" for h in headers)
    body = "".join(
        "<tr>" + "".join(f"<td>{escape(cell)}</td>" for cell in row) + "</tr>"
        for row in rows
    )
    return f'<div class="table-wrap"><table class="data-table"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def _observed_chart(audit: BacktestAudit) -> str:
    curve = audit.observed.equity_curve
    if curve.empty or not audit.report["coverage"]["stock_marks"]:
        return '<p class="empty">No observed marks.</p>'
    returns = curve / curve.iloc[0] - 1
    series = [{"name": "Strategy", "values": returns.to_list()}]
    bench = audit.observed.benchmark_curve.reindex(curve.index)
    if (
        audit.report["coverage"]["benchmark_complete"]
        and not bench.isna().any()
        and bench.iloc[0] > 0
    ):
        series.append(
            {"name": "Benchmark", "values": (bench / bench.iloc[0] - 1).to_list()}
        )
    option = line_chart(
        [d.date().isoformat() for d in curve.index],
        series,
        value_format="pct2",
        end_labels=False,
    )
    return chart_html("audit-observed", option, height=260)


def write_audit_html(audit: BacktestAudit, path: Path) -> None:
    data = audit.report
    inputs, s = data["inputs"], data["settings"]
    replay, wf = data["market_replay"], data["walk_forward"]
    coverage = data["coverage"]
    counts = "".join(
        f'<div class="metric"><span>{escape(name)}</span><strong>{escape(value)}</strong></div>'
        for name, value in _summary(data).items()
    )
    scenarios = _table(
        ("Scenario", "Return", "Drawdown", "Trades", "Fees", "Open"),
        [
            (
                row["name"],
                _pct(row["return"]),
                _pct(row["max_drawdown"]),
                str(row["trade_count"]),
                _num(row["fees"]),
                str(row["unresolved"]),
            )
            for row in [data["observed"], *data["scenarios"]]
        ],
    )
    folds = _table(
        ("Test window", "Train return", "Test return", "Trades"),
        [
            (
                f"{row['dates']['test_start']} to {row['dates']['test_end']}",
                _pct(row["train_return"]),
                _pct(row["test_return"]),
                str(row["trades"]),
            )
            for row in wf["folds"]
        ],
    )
    estimates = _pairs(_path_metrics(replay))
    if replay["reason"]:
        estimates = (
            f'<p class="callout">Risk estimates N/A. {escape(replay["reason"])}</p>'
        )
    warnings = "".join(f"<li>{escape(note)}</li>" for note in data["warnings"])
    wf_metrics = wf["metrics"] if wf["integrity_passed"] else {}
    oos = _pairs(
        {
            "Out-of-sample positions": str(wf["evidence"]["oos_trade_count"]),
            "Sharpe": _num(wf_metrics.get("sharpe")),
            "Probabilistic Sharpe": _pct(wf_metrics.get("psr")),
            "Declared effective trials": str(s["effective_trials"] or "Unknown"),
            "Deflated Sharpe": _pct(wf["declared_trials_dsr"]),
        }
    )
    metadata = escape(
        json.dumps(
            {
                "inputs": inputs,
                "settings": s,
                "coverage": coverage,
                "future_signal_cutoffs": data["future_signal_cutoffs"],
                "future_execution_cutoffs": data["future_execution_cutoffs"],
                "walk_forward_evidence": wf["evidence"],
                "open_holdings": data["observed"]["open_holdings"],
            },
            indent=2,
        )
    )
    body = f"""
<header>
  <div class="eyebrow">Daily backtest audit</div>
  <h1>{_STATUS[data["status"]]}</h1>
  <div class="subhead"><span>{inputs["start"]} to {inputs["end"]}</span>
  <span>{coverage["marks"]} observed dates</span><span>{escape(inputs["config"]["benchmark"])} benchmark</span></div>
</header>
<main>
  <div class="metrics wide">{counts}</div>
  <section class="panel wide"><h2>Observed cumulative return</h2>{_observed_chart(audit)}</section>
  <section class="panel wide" id="checks"><h2>Evidence checks</h2>
    <p class="empty">Passing a check establishes only the condition named. The future-price probe keeps dates fixed. It cannot detect leaks based only on which dates have quotes.</p>
    {_checks(data)}
  </section>
  <section class="panel" id="market-replay"><h2>Market replay</h2>
    <p class="empty">Full-window scenarios with synchronized {s["method"]} draws. Block {s["block"]} bars, seed {s["seed"]}.
    Each path reruns the strategy. Probabilities are frequencies in this sample. Ruin means reaching {_pct(s["ruin_threshold"])} of initial capital or less.</p>
    {estimates}
    <p class="empty">Recovery starts at the deepest drawdown and ends on regaining the preceding peak.</p>
  </section>
  <section class="panel" id="walk-forward"><h2>Walk-forward evidence</h2>
    <p class="empty">This checks minimum data requirements for a fixed configuration. It cannot establish statistical significance.
    Fold lengths in calendar days are {s["train_days"]} for training,
    {s["embargo_days"]} for the embargo and {s["test_days"]} for testing. Holdings close at the fold boundary.</p>
    {oos}
    <p class="empty">The declared-trial adjustment assumes a 0.5 standard deviation of annual Sharpe across trials.</p>
    {folds}
  </section>
  <section class="panel wide" id="scenarios"><h2>Execution and capacity scenarios</h2>
    <p class="empty">Each scenario starts from the observed settings. Participation caps freeze holdings during quote gaps. Sales then require positive volume on the current bar and a positive trailing average. Open holdings use their last price.</p>
    {scenarios}
  </section>
  <section class="panel wide"><h2>Data and assumptions</h2><ul class="warnings">{warnings}</ul>
    <details><summary>Inputs, coverage, fold evidence and fingerprints</summary><pre>{metadata}</pre></details>
  </section>
</main>"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        html_page("Backtest audit", _CSS, body, charts=bool(coverage["stock_marks"])),
        encoding="utf-8",
    )
