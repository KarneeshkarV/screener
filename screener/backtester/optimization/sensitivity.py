"""Common presentation for rolling and out-of-sample sensitivity runs."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from html import escape
from typing import Any

from rich.console import Console
from rich.table import Table

from screener.backtester.optimization.monte_carlo import EquityMonteCarloResult

_COLUMNS = (
    ("return_p05", "Return p05"),
    ("drawdown_p05", "Drawdown p05"),
    ("probability_of_profit", "P(profit)"),
    ("risk_of_ruin", "P(ruin)"),
)


def _values(row: Mapping[str, Any]) -> list[str]:
    return [
        f"{row[key]:.2%}" if row.get(key) is not None else "N/A" for key, _ in _COLUMNS
    ]


def print_sensitivity(
    console: Console, mc: EquityMonteCarloResult, interval: str
) -> None:
    if mc.sensitivity_reason:
        console.print("Block comparisons require a completed primary estimate.")
    if not mc.sensitivity:
        return
    table = Table(
        title=f"Block sensitivity - {mc.bootstrap_method}, {mc.bars} returns ({interval}), seed {mc.seed}",
        caption=f"Primary block {mc.block}. Sensitivity does not change the primary estimate.",
    )
    table.add_column("Block")
    for _, title in _COLUMNS:
        table.add_column(title, justify="right")
    for row in mc.sensitivity:
        table.add_row(str(row.block), *_values(row.model_dump()))
    console.print(table)
    for row in mc.sensitivity:
        if row.reason:
            console.print(f"Skipped block {row.block}. {row.reason}.")


def sensitivity_html(rows: Sequence[Mapping[str, Any]]) -> str:
    if not rows:
        return ""
    cards = []
    for row in rows:
        reason = row.get("reason")
        if reason:
            detail = f'<p class="empty">Skipped. {escape(str(reason))}.</p>'
        else:
            values = "".join(
                f"<tr><th>{title}</th><td>{value}</td></tr>"
                for (_, title), value in zip(_COLUMNS, _values(row), strict=True)
            )
            detail = f'<table class="data-table">{values}</table>'
        cards.append(
            f"<div><strong>Block {escape(str(row['block']))}</strong>{detail}</div>"
        )
    return (
        '<section class="panel wide" id="monte-carlo-sensitivity"><h2>Block sensitivity</h2>'
        '<p class="empty">Each comparison uses the same returns, method, seed and iteration count. '
        "The primary estimate stays fixed. Stationary blocks use the requested length as a mean.</p>"
        '<div class="sensitivity-grid">' + "".join(cards) + "</div></section>"
    )
