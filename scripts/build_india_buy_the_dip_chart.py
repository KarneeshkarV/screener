#!/usr/bin/env python
"""Generate a self-contained, theme-aware HTML chart from buy-the-dip results."""

from __future__ import annotations

import argparse
import html
import json
import math
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RESULTS = ROOT / "reports" / "india_buy_the_dip_52wh" / "results.json"
DEFAULT_OUT = ROOT / "reports" / "india_buy_the_dip_52wh" / "dashboard.html"


def _fmt_inr_lakh(val: float) -> str:
    if val >= 100_000:
        return f"₹{val / 100_000:.2f}L"
    return f"₹{val / 1_000:.0f}k"


def _build_decile_bar_svg(pit: dict[str, Any], surv: dict[str, Any]) -> str:
    w, h = 680, 260
    pad_l, pad_r, pad_t, pad_b = 44, 18, 26, 46
    pw = w - pad_l - pad_r
    ph = h - pad_t - pad_b

    y_min, y_max = -10.0, 25.0

    def y_px(v: float) -> float:
        return pad_t + (y_max - v) / (y_max - y_min) * ph

    parts: list[str] = [
        f'<svg viewBox="0 0 {w} {h}" width="100%" height="{h}" '
        f'role="img" aria-label="10-decile net CAGR comparison">',
    ]

    # Grid lines
    for tick in (-10, -5, 0, 5, 10, 15, 20, 25):
        yp = y_px(float(tick))
        stroke = "var(--foreground)" if tick == 0 else "var(--border)"
        op = "0.45" if tick == 0 else "0.55"
        dash = "" if tick == 0 else ' stroke-dasharray="3 3"'
        parts.append(
            f'<line x1="{pad_l}" y1="{yp:.1f}" x2="{w - pad_r}" y2="{yp:.1f}" '
            f'stroke="{stroke}" stroke-opacity="{op}" stroke-width="1"{dash}/>'
        )
        parts.append(
            f'<text x="{pad_l - 6}" y="{yp + 3.5:.1f}" text-anchor="end" '
            f'fill="var(--muted-foreground)" font-size="10" font-family="var(--font-mono)">'
            f"{tick:+d}%</text>"
        )

    # EW universe reference line
    ew_cagr = float(pit["benchmarks"]["EW_Universe"]["cagr_pct"])
    y_ew = y_px(ew_cagr)
    parts.append(
        f'<line x1="{pad_l}" y1="{y_ew:.1f}" x2="{w - pad_r}" y2="{y_ew:.1f}" '
        f'stroke="var(--chart-3)" stroke-width="1.2" stroke-dasharray="5 3"/>'
    )
    parts.append(
        f'<text x="{pad_l + 4}" y="{y_ew - 4:.1f}" text-anchor="start" '
        f'fill="var(--chart-3)" font-size="9.5" font-weight="600" font-family="var(--font-mono)">'
        f"EW Top-960 {ew_cagr:.1f}%</text>"
    )

    slot = pw / 10.0
    bar_w = slot * 0.44
    for i, d in enumerate(range(1, 11)):
        cx = pad_l + (i + 0.5) * slot
        r_pit = float(pit["deciles"][f"D{d}"]["net_cagr_pct"])
        r_surv = float(surv["deciles"][f"D{d}"]["net_cagr_pct"])
        t_fair = float(pit["deciles"][f"D{d}"]["t_vs_fair_iid"])

        # PIT bar
        y_top = y_px(max(r_pit, 0.0))
        y_bot = y_px(min(r_pit, 0.0))
        fill = (
            "var(--destructive)"
            if r_pit < 0
            else ("var(--success)" if d in (9, 10) else "var(--chart-1)")
        )
        bx = cx - bar_w / 2.0 - 4.0
        parts.append(
            f'<rect x="{bx:.1f}" y="{y_top:.1f}" width="{bar_w:.1f}" '
            f'height="{max(y_bot - y_top, 1.5):.1f}" rx="3" fill="{fill}" fill-opacity="0.9"/>'
        )

        # Survivor-only marker bar (thin right bar)
        ys_top = y_px(max(r_surv, 0.0))
        ys_bot = y_px(min(r_surv, 0.0))
        sx = cx + bar_w / 2.0 - 2.0
        parts.append(
            f'<rect x="{sx:.1f}" y="{ys_top:.1f}" width="7" '
            f'height="{max(ys_bot - ys_top, 1.5):.1f}" rx="2" '
            f'fill="var(--warning)" fill-opacity="0.72"/>'
        )

        # Value label
        lbl_y = (y_top - 5.0) if r_pit >= 0 else (y_bot + 11.0)
        parts.append(
            f'<text x="{bx + bar_w / 2.0:.1f}" y="{lbl_y:.1f}" text-anchor="middle" '
            f'fill="var(--foreground)" font-size="9.5" font-weight="600" '
            f'font-family="var(--font-mono)">{r_pit:+.1f}%</text>'
        )

        # X axis decile label + t-stat on extremes
        parts.append(
            f'<text x="{cx:.1f}" y="{h - 24}" text-anchor="middle" '
            f'fill="var(--foreground)" font-size="10.5" font-weight="600" '
            f'font-family="var(--font-mono)">D{d}</text>'
        )
        t_color = (
            "var(--destructive)"
            if t_fair <= -2.0
            else ("var(--success)" if t_fair >= 2.0 else "var(--muted-foreground)")
        )
        parts.append(
            f'<text x="{cx:.1f}" y="{h - 10}" text-anchor="middle" '
            f'fill="{t_color}" font-size="9" font-family="var(--font-mono)">'
            f"t={t_fair:+.1f}</text>"
        )

    parts.append("</svg>")
    return "\n".join(parts)


def _build_wealth_svg(pit: dict[str, Any], surv: dict[str, Any]) -> str:
    w, h = 680, 270
    pad_l, pad_r, pad_t, pad_b = 50, 128, 18, 28
    pw = w - pad_l - pad_r
    ph = h - pad_t - pad_b

    series_defs = [
        ("D9 Near-High", pit["equity_curves"]["D9"], "var(--chart-2)", "2.0", ""),
        ("D10 Top 52W", pit["equity_curves"]["D10"], "var(--success)", "2.2", ""),
        (
            "EW Top-960",
            pit["equity_curves"]["EW_Universe"],
            "var(--chart-3)",
            "1.5",
            "4 3",
        ),
        (
            "NIFTY 50 PR",
            pit["equity_curves"]["NIFTY_50_PR"],
            "var(--muted-foreground)",
            "1.5",
            "2 2",
        ),
        ("D1 Survivors", surv["equity_curves"]["D1"], "var(--warning)", "1.6", "5 3"),
        ("D1 Dip (PIT)", pit["equity_curves"]["D1"], "var(--destructive)", "2.3", ""),
    ]

    months = sorted(pit["equity_curves"]["D10"].keys())
    n = len(months)
    # Log10 scale from ₹30k to ₹12L
    lv_min = math.log10(25_000.0)
    lv_max = math.log10(1_200_000.0)

    def x_px(i: int) -> float:
        return pad_l + (i / max(n - 1, 1)) * pw

    def y_px(val: float) -> float:
        lv = math.log10(max(val, 25_000.0))
        return pad_t + (lv_max - lv) / (lv_max - lv_min) * ph

    parts: list[str] = [
        f'<svg viewBox="0 0 {w} {h}" width="100%" height="{h}" '
        f'role="img" aria-label="Growth of 1 lakh INR log scale">',
    ]

    for tick in (30_000, 50_000, 100_000, 300_000, 500_000, 1_000_000):
        yp = y_px(float(tick))
        is_base = tick == 100_000
        stroke = "var(--foreground)" if is_base else "var(--border)"
        op = "0.4" if is_base else "0.5"
        dash = "" if is_base else ' stroke-dasharray="3 3"'
        parts.append(
            f'<line x1="{pad_l}" y1="{yp:.1f}" x2="{w - pad_r}" y2="{yp:.1f}" '
            f'stroke="{stroke}" stroke-opacity="{op}" stroke-width="1"{dash}/>'
        )
        lbl = _fmt_inr_lakh(float(tick))
        parts.append(
            f'<text x="{pad_l - 6}" y="{yp + 3.5:.1f}" text-anchor="end" '
            f'fill="var(--muted-foreground)" font-size="9.5" font-family="var(--font-mono)">'
            f"{lbl}</text>"
        )

    # X axis year markers
    seen_years: set[str] = set()
    for i, m in enumerate(months):
        yr = m[:4]
        if yr not in seen_years and (m.endswith("-01") or i == 0):
            seen_years.add(yr)
            xp = x_px(i)
            parts.append(
                f'<line x1="{xp:.1f}" y1="{pad_t}" x2="{xp:.1f}" y2="{h - pad_b}" '
                f'stroke="var(--border)" stroke-opacity="0.3" stroke-width="1"/>'
            )
            if int(yr) % 2 == 1 or yr == "2026":
                parts.append(
                    f'<text x="{xp:.1f}" y="{h - 10}" text-anchor="middle" '
                    f'fill="var(--muted-foreground)" font-size="9.5" font-family="var(--font-mono)">'
                    f"{yr}</text>"
                )

    # Collect right-side labels to de-overlap
    label_items: list[tuple[float, str, str, float]] = []
    for name, curve, color, sw, dash in series_defs:
        pts = [
            f"{x_px(i):.1f},{y_px(float(curve[m])):.1f}"
            for i, m in enumerate(months)
            if m in curve
        ]
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(
            f'<polyline fill="none" stroke="{color}" stroke-width="{sw}"{dash_attr} '
            f'points="{" ".join(pts)}"/>'
        )
        last_val = float(curve[months[-1]])
        label_items.append((y_px(last_val), name, color, last_val))

    # Simple vertical spacing pass for right-edge labels
    label_items.sort(key=lambda t: t[0])
    min_gap = 14.0
    placed: list[tuple[float, str, str, float]] = []
    for yp, name, color, val in label_items:
        if placed and yp - placed[-1][0] < min_gap:
            yp = placed[-1][0] + min_gap
        placed.append((yp, name, color, val))

    for yp, name, color, val in placed:
        parts.append(
            f'<text x="{w - pad_r + 6}" y="{yp + 3.5:.1f}" '
            f'fill="{color}" font-size="9.5" font-weight="600" font-family="var(--font-mono)">'
            f"{html.escape(name)} {_fmt_inr_lakh(val)}</text>"
        )

    parts.append("</svg>")
    return "\n".join(parts)


def _build_drawdown_svg(pit: dict[str, Any]) -> str:
    w, h = 680, 190
    pad_l, pad_r, pad_t, pad_b = 44, 18, 14, 26
    pw = w - pad_l - pad_r
    ph = h - pad_t - pad_b

    months = sorted(pit["drawdown_curves"]["D10"].keys())
    n = len(months)

    def x_px(i: int) -> float:
        return pad_l + (i / max(n - 1, 1)) * pw

    def y_px(dd_pct: float) -> float:
        return pad_t + (0.0 - dd_pct) / 95.0 * ph

    parts: list[str] = [
        f'<svg viewBox="0 0 {w} {h}" width="100%" height="{h}" '
        f'role="img" aria-label="Underwater drawdown curves">',
    ]

    for tick in (0, -20, -40, -60, -80):
        yp = y_px(float(tick))
        dash = ' stroke-dasharray="3 3"' if tick != 0 else ""
        parts.append(
            f'<line x1="{pad_l}" y1="{yp:.1f}" x2="{w - pad_r}" y2="{yp:.1f}" '
            f'stroke="var(--border)" stroke-opacity="0.55" stroke-width="1"{dash}/>'
        )
        parts.append(
            f'<text x="{pad_l - 6}" y="{yp + 3.5:.1f}" text-anchor="end" '
            f'fill="var(--muted-foreground)" font-size="9.5" font-family="var(--font-mono)">'
            f"{tick}%</text>"
        )

    dd_series = [
        ("D1", pit["drawdown_curves"]["D1"], "var(--destructive)", "0.14", "1.8"),
        (
            "NIFTY_50_PR",
            pit["drawdown_curves"]["NIFTY_50_PR"],
            "var(--muted-foreground)",
            "0.0",
            "1.3",
        ),
        ("D10", pit["drawdown_curves"]["D10"], "var(--success)", "0.14", "1.9"),
    ]
    for _, curve, color, fill_op, sw in dd_series:
        pts = [
            f"{x_px(i):.1f},{y_px(float(curve[m])):.1f}"
            for i, m in enumerate(months)
            if m in curve
        ]
        if float(fill_op) > 0:
            poly = (
                f"{pad_l:.1f},{y_px(0.0):.1f} "
                + " ".join(pts)
                + f" {w - pad_r:.1f},{y_px(0.0):.1f}"
            )
            parts.append(
                f'<polygon points="{poly}" fill="{color}" fill-opacity="{fill_op}"/>'
            )
        parts.append(
            f'<polyline fill="none" stroke="{color}" stroke-width="{sw}" points="{" ".join(pts)}"/>'
        )

    seen_years: set[str] = set()
    for i, m in enumerate(months):
        yr = m[:4]
        if yr not in seen_years and (m.endswith("-01") or i == 0):
            seen_years.add(yr)
            if int(yr) % 2 == 1 or yr == "2026":
                parts.append(
                    f'<text x="{x_px(i):.1f}" y="{h - 8}" text-anchor="middle" '
                    f'fill="var(--muted-foreground)" font-size="9.5" font-family="var(--font-mono)">'
                    f"{yr}</text>"
                )

    parts.append("</svg>")
    return "\n".join(parts)


def _build_calendar_table(pit: dict[str, Any]) -> str:
    years = sorted(pit["deciles"]["D10"]["calendar_years"].keys())
    rows_spec = [
        ("D10 Nearest 52W", pit["deciles"]["D10"]["calendar_years"]),
        ("D9 Near-High", pit["deciles"]["D9"]["calendar_years"]),
        ("EW Top-960", pit["benchmarks"]["EW_Universe"]["calendar_years"]),
        ("NIFTY 50 PR", pit["benchmarks"]["NIFTY_50_PR"]["calendar_years"]),
        ("D1 Deepest Dip", pit["deciles"]["D1"]["calendar_years"]),
    ]
    ths = "".join(f"<th>{y[2:]}</th>" for y in years)
    body_rows: list[str] = []
    for label, cal in rows_spec:
        cells = []
        for y in years:
            v = float(cal.get(y, 0.0))
            cls = (
                "pos-hi"
                if v >= 20
                else ("pos" if v > 0 else ("neg-hi" if v <= -20 else "neg"))
            )
            cells.append(f'<td class="{cls}">{v:+.0f}%</td>')
        body_rows.append(
            f'<tr><td class="row-lbl">{html.escape(label)}</td>{"".join(cells)}</tr>'
        )
    return (
        f'<table class="cal-tbl"><thead><tr><th>Cohort</th>{ths}</tr></thead>'
        f"<tbody>{''.join(body_rows)}</tbody></table>"
    )


def build_html(results: dict[str, Any]) -> str:
    pit = results["top960_pit_cc"]
    surv = results["top960_survivor_only_cc"]
    d1 = pit["deciles"]["D1"]
    d9 = pit["deciles"]["D9"]
    d10 = pit["deciles"]["D10"]
    d1_s = surv["deciles"]["D1"]
    n50 = pit["benchmarks"]["NIFTY_50_PR"]
    rolling = results.get("rolling_engine", [])

    decile_svg = _build_decile_bar_svg(pit, surv)
    wealth_svg = _build_wealth_svg(pit, surv)
    dd_svg = _build_drawdown_svg(pit)
    cal_html = _build_calendar_table(pit)

    rolling_rows = ""
    if rolling:
        r_trs = []
        for row in rolling:
            cagr_cls = "neg-txt" if row["cagr_pct"] < 0 else "pos-txt"
            tag = "Survivor-only" if row["survivor_only"] else "PIT BHAV"
            r_trs.append(
                f"<tr>"
                f'<td class="row-lbl">{html.escape(row["label"])}</td>'
                f'<td><span class="pill {"pill-warn" if row["survivor_only"] else "pill-ok"}">{tag}</span></td>'
                f'<td class="{cagr_cls}">{row["cagr_pct"]:+.2f}%</td>'
                f"<td>{_fmt_inr_lakh(row['wealth_1l_inr'])}</td>"
                f"<td>{row['sharpe']:.2f}</td>"
                f"<td>{row['max_dd_pct']:.1f}%</td>"
                f"<td>{row['trades']:,}</td>"
                f"</tr>"
            )
        rolling_rows = f"""
  <section class="panel">
    <div class="panel-hd">
      <h3>Executable Rolling Backtests (<code>screener</code> Engine, <code>india_turnover750_pit</code>)</h3>
      <span class="meta">Next-open fills · India delivery costs + 10 bps slip · monthly rank exit</span>
    </div>
    <table class="roll-tbl">
      <thead><tr><th>Run</th><th>Data</th><th>CAGR</th><th>₹1L →</th><th>Sharpe</th><th>Max DD</th><th>Trades</th></tr></thead>
      <tbody>{"".join(r_trs)}</tbody>
    </table>
  </section>"""

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Buy the Dip vs 52-Week High — Indian Equities (2015–2026)</title>
<style>
  * {{ box-sizing: border-box; }}
  html, body {{
    margin: 0;
    padding: 0;
    font-family: var(--font-sans);
    color: var(--foreground);
  }}
  .wrap {{
    display: flex;
    flex-direction: column;
    gap: 14px;
    width: 100%;
  }}
  .kpis {{
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 10px;
  }}
  @media (max-width: 560px) {{
    .kpis {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
  }}
  .kpi {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 12px 14px;
  }}
  .kpi-lbl {{
    font-size: 11px;
    color: var(--muted-foreground);
    text-transform: uppercase;
    letter-spacing: 0.04em;
  }}
  .kpi-val {{
    font-family: var(--font-mono);
    font-size: 20px;
    font-weight: 700;
    margin-top: 4px;
  }}
  .kpi-sub {{
    font-size: 11px;
    color: var(--muted-foreground);
    margin-top: 3px;
    font-family: var(--font-mono);
  }}
  .panel {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 16px;
  }}
  .panel-hd {{
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: baseline;
    gap: 6px;
    margin-bottom: 10px;
  }}
  .panel-hd h3 {{
    margin: 0;
    font-size: 13.5px;
    font-weight: 600;
  }}
  .meta {{
    font-size: 11px;
    color: var(--muted-foreground);
    font-family: var(--font-mono);
  }}
  .legend {{
    display: flex;
    flex-wrap: wrap;
    gap: 14px;
    font-size: 11px;
    color: var(--muted-foreground);
    margin-bottom: 6px;
  }}
  .leg-item {{
    display: inline-flex;
    align-items: center;
    gap: 5px;
  }}
  .dot {{
    width: 9px;
    height: 9px;
    border-radius: 2px;
    display: inline-block;
  }}
  .pos-txt {{ color: var(--success); font-weight: 600; }}
  .neg-txt {{ color: var(--destructive); font-weight: 600; }}
  .warn-txt {{ color: var(--warning); font-weight: 600; }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-family: var(--font-mono);
    font-size: 11px;
  }}
  th, td {{
    padding: 5px 6px;
    border-bottom: 1px solid var(--border);
    text-align: right;
  }}
  th {{
    color: var(--muted-foreground);
    font-weight: 600;
  }}
  .row-lbl {{
    text-align: left;
    font-weight: 600;
    color: var(--foreground);
    white-space: nowrap;
  }}
  .cal-tbl td, .cal-tbl th {{
    padding: 5px 4px;
    font-size: 10px;
  }}
  .cal-tbl td.pos-hi {{ color: var(--success); font-weight: 700; }}
  .cal-tbl td.pos {{ color: var(--foreground); }}
  .cal-tbl td.neg {{ color: var(--warning); }}
  .cal-tbl td.neg-hi {{ color: var(--destructive); font-weight: 700; }}
  .pill {{
    display: inline-block;
    padding: 1px 6px;
    border-radius: 999px;
    font-size: 10px;
    font-weight: 600;
  }}
  .pill-ok {{ background: var(--secondary); color: var(--foreground); }}
  .pill-warn {{ background: var(--warning-surface, var(--secondary)); color: var(--warning); }}
  code {{ font-family: var(--font-mono); font-size: 11.5px; }}
</style>
</head>
<body>
<div class="wrap">
  <div class="kpis">
    <div class="kpi">
      <div class="kpi-lbl">D1 Deepest Dip (PIT)</div>
      <div class="kpi-val neg-txt">{d1["net_cagr_pct"]:+.2f}%/yr</div>
      <div class="kpi-sub">₹1L → {_fmt_inr_lakh(d1["wealth_1l_net_inr"])} · t={d1["t_vs_fair_iid"]:+.2f}</div>
    </div>
    <div class="kpi">
      <div class="kpi-lbl">D1 Survivor Mirage</div>
      <div class="kpi-val warn-txt">{d1_s["net_cagr_pct"]:+.2f}%/yr</div>
      <div class="kpi-sub">+{d1_s["net_cagr_pct"] - d1["net_cagr_pct"]:.2f}pp bias · {d1["delisted_share_pct"]:.1f}% delisted</div>
    </div>
    <div class="kpi">
      <div class="kpi-lbl">D10 Nearest 52W High</div>
      <div class="kpi-val pos-txt">{d10["net_cagr_pct"]:+.2f}%/yr</div>
      <div class="kpi-sub">₹1L → {_fmt_inr_lakh(d10["wealth_1l_net_inr"])} · t={d10["t_vs_fair_iid"]:+.2f}</div>
    </div>
    <div class="kpi">
      <div class="kpi-lbl">D9 Sweet Spot (80–90%)</div>
      <div class="kpi-val pos-txt">{d9["net_cagr_pct"]:+.2f}%/yr</div>
      <div class="kpi-sub">₹1L → {_fmt_inr_lakh(d9["wealth_1l_net_inr"])} · t={d9["t_vs_fair_iid"]:+.2f}</div>
    </div>
  </div>

  <section class="panel">
    <div class="panel-hd">
      <h3>Net CAGR Across All 10 Deciles (Feb 2015 – Sep 2026, Top-960 NSE)</h3>
      <span class="meta">Rank IC = {pit["ic"]["mean_ic"]:+.4f} (HAC t = {pit["ic"]["t_stat_hac"]:+.2f}) · NIFTY 50 PR = {n50["cagr_pct"]:.1f}%</span>
    </div>
    <div class="legend">
      <span class="leg-item"><span class="dot" style="background:var(--destructive)"></span>D1 Dip (PIT)</span>
      <span class="leg-item"><span class="dot" style="background:var(--chart-1)"></span>D2–D8 (PIT)</span>
      <span class="leg-item"><span class="dot" style="background:var(--success)"></span>D9–D10 Near 52W High (PIT)</span>
      <span class="leg-item"><span class="dot" style="background:var(--warning)"></span>Survivor-Only (thin bar)</span>
    </div>
    {decile_svg}
  </section>

  <section class="panel">
    <div class="panel-hd">
      <h3>What ₹1 Lakh Became (Log Scale, Net of NSE Delivery Costs + 10 bps Slippage)</h3>
      <span class="meta">Ex-dividend price returns · D1 survivor bias turns −50% loss into +13% gain</span>
    </div>
    {wealth_svg}
  </section>

  <section class="panel">
    <div class="panel-hd">
      <h3>Drawdown From Peak (Underwater Plot)</h3>
      <span class="meta">Max DD: D10 {d10["max_dd_pct"]:.1f}% · NIFTY 50 {n50["max_dd_pct"]:.1f}% · D1 {d1["max_dd_pct"]:.1f}%</span>
    </div>
    <div class="legend">
      <span class="leg-item"><span class="dot" style="background:var(--success)"></span>D10 Nearest 52W High</span>
      <span class="leg-item"><span class="dot" style="background:var(--muted-foreground)"></span>NIFTY 50 PR</span>
      <span class="leg-item"><span class="dot" style="background:var(--destructive)"></span>D1 Deepest Dip (PIT)</span>
    </div>
    {dd_svg}
  </section>

  <section class="panel">
    <div class="panel-hd">
      <h3>Calendar-Year Net Returns (%)</h3>
      <span class="meta">D1 bounces in bull years (2017, 2021, 2023) but collapses in drawdowns (2018–19, 2025)</span>
    </div>
    {cal_html}
  </section>
  {rolling_rows}
</div>
</body>
</html>
"""


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    data = json.loads(args.results.read_text())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(build_html(data))
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
