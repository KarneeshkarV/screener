#!/usr/bin/env python
"""Replicate and test "Buy the Dip" (52-week-high deciles) on Indian stocks.

Inspired by Cofacto's study ("We tested 'buy the dip' on Indian stocks since
2015", Feb 2015 - Sep 2026): rank Indian equities monthly by closeness to their
52-week high, split into 10 equal-weight deciles (D1 furthest below high, D10
nearest to high), apply NSE delivery statutory costs + slippage, compare against
NIFTY 50, equal-weight universe, and liquidity-tier-matched fair benchmarks,
audit survivorship bias, and validate through ``screener``'s rolling portfolio
backtest engine.

Usage::

    uv run python -m scripts.run_india_buy_the_dip_study \\
        --out-dir reports/india_buy_the_dip_52wh
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
from collections.abc import Iterable
from datetime import date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from screener.backtester.costs import IndiaDeliveryCosts
from screener.backtester.factor_tearsheet import newey_west_mean_t_stat

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PANEL_PATH = Path(
    os.environ.get(
        "SCREENER_INDIA_PANEL_PATH",
        str(Path.home() / "obt-data" / "ssrn-india" / "panel.parquet"),
    )
)
DEFAULT_INDEX_PATH = Path(
    os.environ.get(
        "SCREENER_INDIA_INDEX_PATH",
        str(Path.home() / "obt-data" / "ssrn-india" / "index_daily.parquet"),
    )
)
DEFAULT_OUT_DIR = ROOT / "reports" / "india_buy_the_dip_52wh"
TURNOVER_750_PATH = ROOT / "data" / "universes" / "india_turnover_top750.csv.gz"

START_MONTH = pd.Period("2015-01", "M")  # first holding month: Feb 2015
END_MONTH = pd.Period("2026-09", "M")  # last holding month: Sep 2026
START_DATE = date(2015, 2, 1)
END_DATE = date(2026, 9, 30)
ACTIVE_CUTOFF = pd.Timestamp("2026-10-01")
RISK_FREE_ANNUAL = 0.06
SLIPPAGE_BPS_PER_SIDE = 10.0

TIER_NAMES = ("large_1_100", "mid_101_250", "small_251_500", "micro_501_plus")


def assign_liquidity_tier(rank: pd.Series) -> pd.Series:
    """Bucket cross-sectional liquidity ranks into AMFI-style size tiers."""
    return pd.Series(
        np.select(
            [rank <= 100, rank <= 250, rank <= 500],
            ["large_1_100", "mid_101_250", "small_251_500"],
            default="micro_501_plus",
        ),
        index=rank.index,
    )


def summarize_monthly_series(
    returns: pd.Series,
    *,
    benchmark: pd.Series | None = None,
    rf_annual: float = RISK_FREE_ANNUAL,
) -> dict[str, float]:
    """Compute CAGR, terminal Rs 1 lakh, Sharpe, max drawdown, and active t-stats."""
    r = returns.dropna().astype(float)
    n_months = len(r)
    if n_months == 0:
        return {}
    n_years = n_months / 12.0
    equity = (1.0 + r).cumprod()
    final_mult = float(equity.iloc[-1])
    cagr = final_mult ** (1.0 / n_years) - 1.0 if final_mult > 0 else -1.0
    ann_vol = float(r.std(ddof=1) * math.sqrt(12.0)) if n_months > 1 else float("nan")
    rf_m = (1.0 + rf_annual) ** (1.0 / 12.0) - 1.0
    sharpe_0 = (
        float(r.mean() / r.std(ddof=1) * math.sqrt(12.0))
        if n_months > 1 and r.std(ddof=1) > 0
        else float("nan")
    )
    ex_rf = r - rf_m
    sharpe_rf = (
        float(ex_rf.mean() / ex_rf.std(ddof=1) * math.sqrt(12.0))
        if n_months > 1 and ex_rf.std(ddof=1) > 0
        else float("nan")
    )
    peak = equity.cummax()
    dd = equity / peak - 1.0
    max_dd = float(dd.min())

    out: dict[str, float] = {
        "n_months": float(n_months),
        "cagr_pct": cagr * 100.0,
        "wealth_1l_inr": final_mult * 100_000.0,
        "ann_vol_pct": ann_vol * 100.0,
        "sharpe_0": sharpe_0,
        "sharpe_6pct": sharpe_rf,
        "max_dd_pct": max_dd * 100.0,
    }
    if benchmark is not None:
        aligned = pd.concat([r, benchmark.astype(float)], axis=1, join="inner").dropna()
        if len(aligned) > 1:
            p_s = aligned.iloc[:, 0]
            b_s = aligned.iloc[:, 1]
            diff = p_s - b_s
            b_mult = float((1.0 + b_s).prod())
            b_cagr = b_mult ** (1.0 / (len(aligned) / 12.0)) - 1.0
            t_iid = (
                float(diff.mean() / (diff.std(ddof=1) / math.sqrt(len(diff))))
                if diff.std(ddof=1) > 0
                else float("nan")
            )
            t_hac = float(newey_west_mean_t_stat(diff, lag=3))
            ir = (
                float(diff.mean() / diff.std(ddof=1) * math.sqrt(12.0))
                if diff.std(ddof=1) > 0
                else float("nan")
            )
            out["active_cagr_pp"] = (cagr - b_cagr) * 100.0
            out["active_mean_ann_pp"] = float(diff.mean() * 12.0 * 100.0)
            out["active_t_iid"] = t_iid
            out["active_t_hac"] = t_hac
            out["info_ratio"] = ir
    return out


def calendar_year_returns(returns: pd.Series) -> dict[str, float]:
    """Compound monthly returns into calendar-year returns (%)."""
    if returns.empty:
        return {}
    s = returns.dropna().astype(float)
    years = (
        s.index.year
        if isinstance(s.index, pd.PeriodIndex)
        else pd.to_datetime(s.index).year
    )
    grouped = (1.0 + s).groupby(years).prod() - 1.0
    return {str(int(yr)): round(float(val) * 100.0, 2) for yr, val in grouped.items()}


def load_nse_panel(panel_path: Path, *, min_date: str = "2013-06-01") -> pd.DataFrame:
    """Load split/bonus/rights-adjusted NSE daily cash panel."""
    cols = [
        "date",
        "symbol",
        "series",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "turnover",
        "cum",
        "adv63",
        "n_hist",
    ]
    df = pq.read_table(panel_path, columns=cols).to_pandas()
    df["date"] = pd.to_datetime(df["date"])
    df = df[df["date"] >= pd.Timestamp(min_date)].copy()
    df = df.sort_values(["symbol", "date"]).reset_index(drop=True)
    # Anchor ``cum`` to each symbol's last valid raw INR close so prices are in
    # true back-adjusted INR and ``adj_close * adj_volume`` equals actual NSE
    # daily INR turnover (critical for venue price/ADV floors and share sizing).
    last_raw = df.groupby("symbol", sort=False).last()[["close", "cum"]]
    anchor = np.where(
        (last_raw["close"] > 0) & (last_raw["cum"] > 0),
        last_raw["close"] / last_raw["cum"],
        1.0,
    )
    anchor_map = pd.Series(anchor, index=last_raw.index)
    sym_anchor = df["symbol"].map(anchor_map).to_numpy(dtype=float)
    df["adj_close"] = df["cum"].astype(float) * sym_anchor
    scale = np.where(df["close"] > 0, df["adj_close"] / df["close"], np.nan)
    df["adj_open"] = np.where(df["open"] > 0, df["open"] * scale, df["adj_close"])
    df["adj_high"] = np.where(df["high"] > 0, df["high"] * scale, df["adj_close"])
    df["adj_low"] = np.where(df["low"] > 0, df["low"] * scale, df["adj_close"])
    df["adj_volume"] = np.where(
        (df["adj_close"] > 0) & (df["turnover"] > 0),
        df["turnover"] / df["adj_close"],
        df["volume"],
    )
    df["high_52w"] = df.groupby("symbol", sort=False)["adj_high"].transform(
        lambda s: s.rolling(252, min_periods=200).max()
    )
    df["near_hi"] = df["adj_close"] / df["high_52w"].where(df["high_52w"] > 0)
    df["ym"] = df["date"].dt.to_period("M")
    return df


def load_index_monthly_returns(index_path: Path) -> dict[str, pd.Series]:
    """Load monthly close-to-close returns for NSE benchmark indices."""
    idx = pd.read_parquet(index_path)
    idx["date"] = pd.to_datetime(idx["date"])
    idx["ym"] = idx["date"].dt.to_period("M")
    out: dict[str, pd.Series] = {}
    for name, grp in idx.groupby("index"):
        m_close = grp.sort_values("date").groupby("ym")["close"].last()
        out[str(name)] = m_close.pct_change().dropna()
    return out


def run_decile_study(
    df: pd.DataFrame,
    *,
    universe_mode: str,
    survivor_only: bool = False,
    execution: str = "close_to_close",
    terminal_delist_return: float | None = None,
    slippage_bps: float = SLIPPAGE_BPS_PER_SIDE,
    pit_membership: pd.DataFrame | None = None,
    top_n: int = 960,
    index_monthly: dict[str, pd.Series] | None = None,
) -> dict[str, Any]:
    """Run the 10-decile monthly 52W-high cross-sectional study."""
    cost_model = IndiaDeliveryCosts()
    buy_cost = cost_model.side_cost_fraction("buy", 1.0) + slippage_bps / 10_000.0
    sell_cost = cost_model.side_cost_fraction("sell", 1.0) + slippage_bps / 10_000.0
    rt_cost = buy_cost + sell_cost

    last_info = df.groupby("symbol", sort=False).last()[["date", "adj_close"]]
    active_syms = set(last_info[last_info["date"] >= ACTIVE_CUTOFF].index)

    # All-series monthly last close and first open for forward return lookup
    m_first_open = (
        df.groupby(["ym", "symbol"], sort=False)["adj_open"].first().to_dict()
    )
    m_last_close = (
        df.groupby(["ym", "symbol"], sort=False)["adj_close"].last().to_dict()
    )
    cal_end = df.groupby("ym")["date"].max()

    # Eligibility pool: EQ/BE only (matching NSE standard equity & india_pit_bhavcopy)
    eq_df = df[df["series"].isin(("EQ", "BE"))]
    m_last = eq_df.groupby(["ym", "symbol"], as_index=False).last()
    m_last["cal_end"] = m_last["ym"].map(cal_end)
    m_last["days_stale"] = (m_last["cal_end"] - m_last["date"]).dt.days
    m_last = m_last[
        (m_last["days_stale"] <= 5)
        & (m_last["n_hist"] >= 200)
        & m_last["near_hi"].notna()
        & (m_last["near_hi"] > 0.0)
        & (m_last["near_hi"] <= 1.005)
        & (m_last["adv63"] > 0.0)
    ].copy()

    pit_by_ym: dict[pd.Period, set[str]] = {}
    if universe_mode == "india_turnover750_pit":
        assert pit_membership is not None
        pm = pit_membership.copy()
        pm["ym"] = pd.to_datetime(pm["effective_date"]).dt.to_period("M")
        pm["bare"] = pm["symbol"].str.removesuffix(".NS")
        for ym, grp in pm.groupby("ym"):
            pit_by_ym[ym] = set(grp["bare"])

    months = [m for m in sorted(m_last["ym"].unique()) if START_MONTH <= m <= END_MONTH]

    dec_gross: dict[int, list[float]] = {d: [] for d in range(1, 11)}
    dec_net: dict[int, list[float]] = {d: [] for d in range(1, 11)}
    dec_fair_bm: dict[int, list[float]] = {d: [] for d in range(1, 11)}
    dec_turn: dict[int, list[float]] = {d: [] for d in range(1, 11)}
    dec_delist_share: dict[int, list[float]] = {d: [] for d in range(1, 11)}
    dec_tier_shares: dict[int, dict[str, list[float]]] = {
        d: {t: [] for t in TIER_NAMES} for d in range(1, 11)
    }
    dec_median_near: dict[int, list[float]] = {d: [] for d in range(1, 11)}
    prev_sets: dict[int, set[str]] = {d: set() for d in range(1, 11)}
    ew_rets: list[float] = []
    holding_months: list[pd.Period] = []
    monthly_ic: list[float] = []
    monthly_counts: list[int] = []
    delisted_appearances_d1: dict[str, int] = {}
    vanished_events_d1 = 0
    vanished_events_d10 = 0

    for i in range(len(months) - 1):
        m0, m1 = months[i], months[i + 1]
        m2 = months[i + 2] if i + 2 < len(months) else None
        sub = m_last[m_last["ym"] == m0].copy()

        if universe_mode == "india_turnover750_pit":
            # Snapshot at start of holding month m1 uses prior-126d turnover
            allowed = pit_by_ym.get(m1) or pit_by_ym.get(m0) or set()
            sub = sub[sub["symbol"].isin(allowed)].copy()
            sub["liq_m_rank"] = sub["adv63"].rank(ascending=False, method="first")
        else:
            sub["liq_m_rank"] = sub["adv63"].rank(ascending=False, method="first")
            sub = sub[sub["liq_m_rank"] <= top_n].copy()

        if survivor_only:
            sub = sub[sub["symbol"].isin(active_syms)].copy()

        if len(sub) < 50:
            continue

        # Assign AMFI-style liquidity tiers on the cross-section
        sub["tier"] = assign_liquidity_tier(sub["liq_m_rank"])
        sub["dec"] = pd.qcut(
            sub["near_hi"].rank(method="first"), 10, labels=range(1, 11)
        ).astype(int)

        fwd_rets: list[float] = []
        valid_mask: list[bool] = []
        vanished_flags: list[bool] = []

        for sym, c0 in zip(sub["symbol"], sub["adj_close"]):
            if execution == "next_open":
                p0 = m_first_open.get((m1, sym))
                if p0 is None or not np.isfinite(p0) or p0 <= 0:
                    fwd_rets.append(np.nan)
                    valid_mask.append(False)
                    vanished_flags.append(False)
                    continue
                p1 = (
                    m_first_open.get((m2, sym))
                    if m2 is not None
                    else m_last_close.get((m1, sym))
                )
                if p1 is None:
                    p1 = m_last_close.get((m1, sym))
                vanished = False
                if p1 is None or (m2 is not None and (m2, sym) not in m_first_open):
                    lp = last_info.loc[sym]
                    if lp["date"] < ACTIVE_CUTOFF:
                        vanished = True
                        if terminal_delist_return is not None:
                            fwd_rets.append(float(terminal_delist_return))
                            valid_mask.append(True)
                            vanished_flags.append(True)
                            continue
                    if p1 is None:
                        p1 = float(lp["adj_close"]) if lp["date"] > cal_end[m0] else p0
                fwd_rets.append(float(p1 / p0 - 1.0))
                valid_mask.append(True)
                vanished_flags.append(vanished)
            else:
                p0 = float(c0)
                p1 = m_last_close.get((m1, sym))
                vanished = False
                if p1 is None:
                    lp = last_info.loc[sym]
                    if lp["date"] < ACTIVE_CUTOFF:
                        vanished = True
                        if terminal_delist_return is not None:
                            fwd_rets.append(float(terminal_delist_return))
                            valid_mask.append(True)
                            vanished_flags.append(True)
                            continue
                    p1 = float(lp["adj_close"]) if lp["date"] > cal_end[m0] else p0
                fwd_rets.append(float(p1 / p0 - 1.0))
                valid_mask.append(True)
                vanished_flags.append(vanished)

        sub["fwd_ret"] = fwd_rets
        sub["vanished"] = vanished_flags
        sub = sub[valid_mask].copy()
        if len(sub) < 50:
            continue

        # Re-decile after filtering unfillable next-open rows (if any)
        sub["dec"] = pd.qcut(
            sub["near_hi"].rank(method="first"), 10, labels=range(1, 11)
        ).astype(int)

        holding_months.append(m1)
        monthly_counts.append(len(sub))
        ew_rets.append(float(sub["fwd_ret"].mean()))
        ic_val = sub["near_hi"].corr(sub["fwd_ret"], method="spearman")
        monthly_ic.append(float(ic_val) if np.isfinite(ic_val) else np.nan)

        tier_means = sub.groupby("tier")["fwd_ret"].mean().to_dict()
        ew_m = float(sub["fwd_ret"].mean())

        for d in range(1, 11):
            g = sub[sub["dec"] == d]
            cur_set = set(g["symbol"])
            r_g = float(g["fwd_ret"].mean())
            if prev_sets[d]:
                kept = len(cur_set & prev_sets[d])
                to = 1.0 - kept / max(len(cur_set), 1)
            else:
                to = 1.0
            prev_sets[d] = cur_set
            cost = to * rt_cost
            dec_gross[d].append(r_g)
            dec_net[d].append(r_g - cost)
            dec_turn[d].append(to)
            dec_delist_share[d].append(float((~g["symbol"].isin(active_syms)).mean()))
            dec_median_near[d].append(float(g["near_hi"].median()))

            # Tier-weighted fair benchmark return for decile d
            tier_w = g["tier"].value_counts(normalize=True).to_dict()
            fair_r = 0.0
            for t in TIER_NAMES:
                w_t = float(tier_w.get(t, 0.0))
                dec_tier_shares[d][t].append(w_t)
                fair_r += w_t * float(tier_means.get(t, ew_m))
            dec_fair_bm[d].append(fair_r)

            if d == 1:
                vanished_events_d1 += int(g["vanished"].sum())
                for sym in g.loc[~g["symbol"].isin(active_syms), "symbol"]:
                    delisted_appearances_d1[sym] = (
                        delisted_appearances_d1.get(sym, 0) + 1
                    )
            elif d == 10:
                vanished_events_d10 += int(g["vanished"].sum())

    idx = pd.PeriodIndex(holding_months, freq="M")
    ew_series = pd.Series(ew_rets, index=idx, name="ew_universe")
    nifty50_s = (
        index_monthly["NIFTY 50"].reindex(idx).dropna()
        if index_monthly and "NIFTY 50" in index_monthly
        else None
    )
    nifty500_s = (
        index_monthly["NIFTY 500"].reindex(idx).dropna()
        if index_monthly and "NIFTY 500" in index_monthly
        else None
    )

    ic_s = pd.Series(monthly_ic, index=idx).dropna()
    ic_summary = {
        "mean_ic": float(ic_s.mean()),
        "std_ic": float(ic_s.std(ddof=1)),
        "ic_ir": float(ic_s.mean() / ic_s.std(ddof=1))
        if ic_s.std(ddof=1) > 0
        else float("nan"),
        "t_stat_iid": float(ic_s.mean() / (ic_s.std(ddof=1) / math.sqrt(len(ic_s)))),
        "t_stat_hac": float(newey_west_mean_t_stat(ic_s, lag=3)),
        "pct_positive": float((ic_s > 0).mean() * 100.0),
        "n_months": int(len(ic_s)),
    }

    deciles_out: dict[str, Any] = {}
    equity_curves: dict[str, dict[str, float]] = {}
    drawdown_curves: dict[str, dict[str, float]] = {}

    for d in range(1, 11):
        rg = pd.Series(dec_gross[d], index=idx)
        rn = pd.Series(dec_net[d], index=idx)
        rfair = pd.Series(dec_fair_bm[d], index=idx)
        gross_stats = summarize_monthly_series(rg)
        net_vs_fair = summarize_monthly_series(rn, benchmark=rfair)
        net_vs_ew = summarize_monthly_series(rn, benchmark=ew_series)
        net_vs_n50 = (
            summarize_monthly_series(rn, benchmark=nifty50_s)
            if nifty50_s is not None
            else {}
        )

        eq = (1.0 + rn).cumprod() * 100_000.0
        dd = (eq / eq.cummax() - 1.0) * 100.0
        equity_curves[f"D{d}"] = {str(p): round(float(v), 2) for p, v in eq.items()}
        drawdown_curves[f"D{d}"] = {str(p): round(float(v), 2) for p, v in dd.items()}

        deciles_out[f"D{d}"] = {
            "decile": d,
            "gross_cagr_pct": round(gross_stats["cagr_pct"], 2),
            "net_cagr_pct": round(net_vs_fair["cagr_pct"], 2),
            "cost_drag_pp": round(gross_stats["cagr_pct"] - net_vs_fair["cagr_pct"], 2),
            "wealth_1l_net_inr": round(net_vs_fair["wealth_1l_inr"], 0),
            "wealth_1l_gross_inr": round(gross_stats["wealth_1l_inr"], 0),
            "ann_vol_pct": round(net_vs_fair["ann_vol_pct"], 2),
            "sharpe_0": round(net_vs_fair["sharpe_0"], 2),
            "sharpe_6pct": round(net_vs_fair["sharpe_6pct"], 2),
            "max_dd_pct": round(net_vs_fair["max_dd_pct"], 2),
            "monthly_turnover_pct": round(float(np.mean(dec_turn[d])) * 100.0, 1),
            "delisted_share_pct": round(float(np.mean(dec_delist_share[d])) * 100.0, 1),
            "median_near_52wh": round(float(np.mean(dec_median_near[d])), 3),
            "tier_weights_pct": {
                t: round(float(np.mean(dec_tier_shares[d][t])) * 100.0, 1)
                for t in TIER_NAMES
            },
            "fair_bm_cagr_pct": round(
                net_vs_fair["cagr_pct"] - net_vs_fair["active_cagr_pp"], 2
            ),
            "active_vs_fair_pp": round(net_vs_fair["active_cagr_pp"], 2),
            "t_vs_fair_iid": round(net_vs_fair["active_t_iid"], 2),
            "t_vs_fair_hac": round(net_vs_fair["active_t_hac"], 2),
            "active_vs_ew_pp": round(net_vs_ew["active_cagr_pp"], 2),
            "t_vs_ew_iid": round(net_vs_ew["active_t_iid"], 2),
            "active_vs_nifty50_pp": round(
                net_vs_n50.get("active_cagr_pp", float("nan")), 2
            ),
            "calendar_years": calendar_year_returns(rn),
        }

    # Add benchmark curves
    for bm_name, bm_s in [
        ("EW_Universe", ew_series),
        ("NIFTY_50_PR", nifty50_s),
        ("NIFTY_500_PR", nifty500_s),
    ]:
        if bm_s is not None and not bm_s.empty:
            eq = (1.0 + bm_s).cumprod() * 100_000.0
            dd = (eq / eq.cummax() - 1.0) * 100.0
            equity_curves[bm_name] = {str(p): round(float(v), 2) for p, v in eq.items()}
            drawdown_curves[bm_name] = {
                str(p): round(float(v), 2) for p, v in dd.items()
            }

    # Long-short spread (D10 - D1 gross and net)
    ls_gross = pd.Series(dec_gross[10], index=idx) - pd.Series(dec_gross[1], index=idx)
    ls_net = pd.Series(dec_net[10], index=idx) - pd.Series(dec_net[1], index=idx)
    ls_t_iid = float(ls_net.mean() / (ls_net.std(ddof=1) / math.sqrt(len(ls_net))))
    ls_t_hac = float(newey_west_mean_t_stat(ls_net, lag=3))

    top_delisted_d1 = sorted(
        delisted_appearances_d1.items(), key=lambda kv: (-kv[1], kv[0])
    )[:20]

    benchmarks_out: dict[str, Any] = {
        "EW_Universe": {
            **{k: round(v, 2) for k, v in summarize_monthly_series(ew_series).items()},
            "calendar_years": calendar_year_returns(ew_series),
        }
    }
    if nifty50_s is not None and not nifty50_s.empty:
        benchmarks_out["NIFTY_50_PR"] = {
            **{k: round(v, 2) for k, v in summarize_monthly_series(nifty50_s).items()},
            "calendar_years": calendar_year_returns(nifty50_s),
        }
    if nifty500_s is not None and not nifty500_s.empty:
        benchmarks_out["NIFTY_500_PR"] = {
            **{k: round(v, 2) for k, v in summarize_monthly_series(nifty500_s).items()},
            "calendar_years": calendar_year_returns(nifty500_s),
        }

    return {
        "config": {
            "universe_mode": universe_mode,
            "top_n": top_n if universe_mode != "india_turnover750_pit" else 750,
            "survivor_only": survivor_only,
            "execution": execution,
            "terminal_delist_return": terminal_delist_return,
            "start_holding_month": str(idx[0]),
            "end_holding_month": str(idx[-1]),
            "n_months": len(idx),
            "avg_stocks_per_month": round(float(np.mean(monthly_counts)), 1),
            "buy_cost_bps": round(buy_cost * 1e4, 2),
            "sell_cost_bps": round(sell_cost * 1e4, 2),
            "round_trip_cost_bps": round(rt_cost * 1e4, 2),
            "vanished_mid_month_d1": vanished_events_d1,
            "vanished_mid_month_d10": vanished_events_d10,
        },
        "ic": {
            k: round(v, 4) if isinstance(v, float) else v for k, v in ic_summary.items()
        },
        "long_short_d10_minus_d1": {
            "gross_mean_ann_pp": round(float(ls_gross.mean() * 12.0 * 100.0), 2),
            "net_mean_ann_pp": round(float(ls_net.mean() * 12.0 * 100.0), 2),
            "net_t_iid": round(ls_t_iid, 2),
            "net_t_hac": round(ls_t_hac, 2),
        },
        "benchmarks": benchmarks_out,
        "deciles": deciles_out,
        "top_delisted_in_d1": [
            {"symbol": sym, "months_in_d1": cnt} for sym, cnt in top_delisted_d1
        ],
        "equity_curves": equity_curves,
        "drawdown_curves": drawdown_curves,
    }


class PanelPriceFetcher:
    """``PriceFetcher`` adapter over the survivorship-free NSE cash panel."""

    def __init__(
        self,
        panel_df: pd.DataFrame,
        fallback: Any,
        *,
        allowed_symbols: set[str] | None = None,
    ) -> None:
        self.fallback = fallback
        self.allowed_symbols = allowed_symbols
        cols = ["date", "adj_open", "adj_high", "adj_low", "adj_close", "adj_volume"]
        # Pre-index per symbol once for fast slice lookups
        self._frames: dict[str, pd.DataFrame] = {}
        for sym, grp in panel_df.groupby("symbol", sort=False):
            if allowed_symbols is not None and sym not in allowed_symbols:
                continue
            f = (
                grp[cols]
                .set_index("date")
                .rename(
                    columns={
                        "adj_open": "open",
                        "adj_high": "high",
                        "adj_low": "low",
                        "adj_close": "close",
                        "adj_volume": "volume",
                    }
                )
            )
            f["adj_close"] = f["close"]
            f.index = pd.to_datetime(f.index).normalize()
            self._frames[f"{sym}.NS"] = f

    def fetch(
        self, tickers: Iterable[str], start: date, end: date
    ) -> dict[str, pd.DataFrame]:
        out: dict[str, pd.DataFrame] = {}
        rest: list[str] = []
        s_ts = pd.Timestamp(start)
        e_ts = pd.Timestamp(end)
        for ticker in tickers:
            if not ticker.endswith(".NS"):
                rest.append(ticker)
                continue
            frame = self._frames.get(ticker)
            if frame is None:
                out[ticker] = pd.DataFrame()
                continue
            out[ticker] = frame.loc[s_ts:e_ts]
        if rest:
            out.update(self.fallback.fetch(rest, start, end))
        return out


def run_rolling_engine_suite(
    panel_df: pd.DataFrame,
    *,
    start: date = START_DATE,
    end: date = END_DATE,
) -> list[dict[str, Any]]:
    """Run executable rolling portfolios through ``screener``'s engine."""
    from screener.backtester.rolling_simulation import (
        prepare_rolling_backtest,
        run_prepared_rolling_backtest,
    )
    from screener.backtester.workflow import resolve_backtest_run
    from screener.strategies.spec import discover_plugins

    discover_plugins()
    last_dates = panel_df.groupby("symbol", sort=False)["date"].max()
    active_syms = set(last_dates[last_dates >= ACTIVE_CUTOFF].index)

    specs = [
        ("near_52wh_top75_pit", "near_52wh", 75, 75, False),
        ("buy_the_dip_52wh_top75_pit", "buy_the_dip_52wh", 75, 75, False),
        ("near_52wh_top20_pit", "near_52wh", 20, 20, False),
        ("buy_the_dip_52wh_top20_pit", "buy_the_dip_52wh", 20, 20, False),
        ("near_52wh_top20_buf50_pit", "near_52wh", 20, 50, False),
        ("near_52wh_top75_survivors", "near_52wh", 75, 75, True),
        ("buy_the_dip_52wh_top75_survivors", "buy_the_dip_52wh", 75, 75, True),
    ]

    # Build one full fetcher and one survivor-only fetcher
    base_req = _make_rolling_request(
        "near_52wh", top=75, hold_buffer=75, start=start, end=end
    )
    base_run = resolve_backtest_run(base_req)
    full_fetcher = PanelPriceFetcher(panel_df, base_run.price_fetcher)
    surv_fetcher = PanelPriceFetcher(
        panel_df, base_run.price_fetcher, allowed_symbols=active_syms
    )

    rows: list[dict[str, Any]] = []
    prepared_cache: dict[tuple[str, bool], Any] = {}
    for label, strat, top, buf, surv in specs:
        req = _make_rolling_request(
            strat, top=top, hold_buffer=buf, start=start, end=end
        )
        run = resolve_backtest_run(req)
        fetcher = surv_fetcher if surv else full_fetcher
        run = dataclasses.replace(run, price_fetcher=fetcher)
        cache_key = (strat, surv)
        prepared = prepared_cache.get(cache_key)
        if prepared is None:
            prepared = prepare_rolling_backtest(
                run.config,
                run.price_fetcher,
                start_date=run.start_date,
                end_date=run.end_date,
                fundamental_fetcher=run.fundamental_fetcher,
            )
            prepared_cache[cache_key] = prepared
        result = run_prepared_rolling_backtest(prepared, run.config)
        m = dict(result.metrics)
        final_eq = (
            float(result.equity_curve.iloc[-1])
            if not result.equity_curve.empty
            else 0.0
        )
        init_cap = float(run.config.initial_capital)
        n_trades = len(result.trades)
        win_rate = (
            (sum(1 for t in result.trades if t.pnl > 0.0) / n_trades) * 100.0
            if n_trades
            else 0.0
        )
        rows.append(
            {
                "label": label,
                "strategy": strat,
                "top": top,
                "rank_universe_size": buf,
                "survivor_only": surv,
                "cagr_pct": round(
                    float(m.get("calendar_cagr", m.get("cagr", 0.0))) * 100.0, 2
                ),
                "total_return_pct": round(float(m.get("total_return", 0.0)) * 100.0, 2),
                "wealth_1l_inr": round((final_eq / init_cap) * 100_000.0, 0),
                "sharpe": round(float(m.get("sharpe", float("nan"))), 2),
                "max_dd_pct": round(float(m.get("max_drawdown", 0.0)) * 100.0, 2),
                "trades": int(n_trades),
                "win_rate_pct": round(win_rate, 1),
                "avg_exposure_pct": round(
                    float(m.get("avg_capital_exposure", 0.0)) * 100.0, 1
                ),
            }
        )
        print(
            f"  [rolling] {label:34s}  CAGR={rows[-1]['cagr_pct']:6.2f}%  "
            f"1L->Rs{rows[-1]['wealth_1l_inr']:8,.0f}  Sharpe={rows[-1]['sharpe']:5.2f}  "
            f"MaxDD={rows[-1]['max_dd_pct']:6.2f}%  trades={rows[-1]['trades']}"
        )
    return rows


def _make_rolling_request(
    strategy_name: str,
    *,
    top: int,
    hold_buffer: int,
    start: date,
    end: date,
) -> Any:
    from screener.backtester.workflow import BacktestRequest

    return BacktestRequest(
        mode="rolling",
        context_obj=None,
        market="india",
        hold=5000,
        top=top,
        entry_expr=None,
        exit_expr=None,
        strategy_name=strategy_name,
        stop_loss=None,
        take_profit=None,
        trailing_stop=None,
        slippage_bps=SLIPPAGE_BPS_PER_SIDE,
        commission_bps=0.0,
        cost_model="india",
        initial_capital=1_000_000.0,
        benchmark="^NSEI",
        tickers=None,
        universe_file=None,
        max_universe=0,
        min_price=0.0,
        min_avg_dollar_volume=0.0,
        adv_window=20,
        slippage_model="fixed",
        half_spread_bps=0.0,
        vol_impact_k=0.1,
        no_gap_fills=False,
        entry_order="moo",
        entry_limit_bps=None,
        partial_exit_args=(),
        price_adjustment="full",
        interval="1d",
        output_csv=False,
        report_path=None,
        open_report=False,
        sizing_rule="reinvested_equal_slot",
        compounding=True,
        sizing_risk_pct=0.01,
        sizing_position_pct=0.10,
        sizing_atr_window=14,
        sizing_atr_multiple=2.0,
        sizing_vol_window=20,
        intraday_only=False,
        start_arg=datetime.combine(start, datetime.min.time()),
        end_arg=datetime.combine(end, datetime.min.time()),
        universe="india_turnover750_pit",
        universe_config=str(ROOT / "universes.yaml"),
        point_in_time=True,
        point_in_time_was_explicit=True,
        rank_exit="monthly",
        rank_universe_size=hold_buffer,
    )


def print_decile_table(title: str, res: dict[str, Any]) -> None:
    print(f"\n=== {title} ===")
    cfg = res["config"]
    print(
        f"Window: {cfg['start_holding_month']}..{cfg['end_holding_month']} "
        f"({cfg['n_months']} mos), avg {cfg['avg_stocks_per_month']} stocks/mo, "
        f"RT cost={cfg['round_trip_cost_bps']} bps, IC={res['ic']['mean_ic']:.4f} "
        f"(t={res['ic']['t_stat_iid']:.2f}, HAC t={res['ic']['t_stat_hac']:.2f})"
    )
    print(
        f"{'Dec':>3} {'Gross%':>7} {'Net%':>7} {'1L->Net':>9} {'MaxDD%':>7} "
        f"{'Sh0':>5} {'Turn%':>6} {'Delist%':>7} {'Micro%':>6} {'FairBM%':>8} "
        f"{'vsFair':>7} {'t(Fair)':>7}"
    )
    for d in range(1, 11):
        row = res["deciles"][f"D{d}"]
        print(
            f"D{d:2d} {row['gross_cagr_pct']:7.2f} {row['net_cagr_pct']:7.2f} "
            f"{row['wealth_1l_net_inr']:9,.0f} {row['max_dd_pct']:7.1f} "
            f"{row['sharpe_0']:5.2f} {row['monthly_turnover_pct']:6.1f} "
            f"{row['delisted_share_pct']:7.1f} {row['tier_weights_pct']['micro_501_plus']:6.1f} "
            f"{row['fair_bm_cagr_pct']:8.2f} {row['active_vs_fair_pp']:+7.2f} "
            f"{row['t_vs_fair_iid']:+7.2f}"
        )


def ema200_below_signal(series: pd.Series, *, min_periods: int = 200) -> pd.Series:
    """Return strictly causal ``t-1`` flag: True when close is below its 200-day EMA."""
    ema = series.ewm(span=200, adjust=False, min_periods=min_periods).mean()
    return (series < ema).shift(1).fillna(False)


def apply_ema200_bond_overlay(
    equity: pd.Series,
    below_flag: pd.Series,
    *,
    bond_yield: float = RISK_FREE_ANNUAL,
    cadence: str = "daily",
    half_weight: float = 0.5,
    slippage_bps: float = SLIPPAGE_BPS_PER_SIDE,
) -> tuple[pd.Series, dict[str, float]]:
    """Deploy ``half_weight`` equity + ``1 - half_weight`` bonds when ``below_flag`` is True."""
    cost_model = IndiaDeliveryCosts()
    one_way_cost = (
        0.5
        * (
            cost_model.side_cost_fraction("buy", 1.0)
            + cost_model.side_cost_fraction("sell", 1.0)
        )
        + slippage_bps / 10_000.0
    )
    rets = equity.pct_change().fillna(0.0)
    flag = below_flag.reindex(equity.index).fillna(False).astype(bool)
    if cadence == "monthly":
        periods = pd.Series(equity.index.to_period("M"), index=equity.index)
        month_changed = periods != periods.shift(1)
        flag = flag.where(month_changed).ffill().fillna(False).astype(bool)

    w_eq = pd.Series(np.where(flag, half_weight, 1.0), index=equity.index, dtype=float)
    w_bond = 1.0 - w_eq
    bond_daily = (1.0 + bond_yield) ** (1.0 / 252.0) - 1.0
    switches = w_eq.diff().abs().fillna(0.0)
    n_switches = int((switches > 0).sum())
    port_ret = w_eq * rets + w_bond * bond_daily - switches * one_way_cost
    port_eq = (1.0 + port_ret).cumprod() * 100_000.0

    r = port_eq.pct_change().dropna()
    yrs = (port_eq.index[-1] - port_eq.index[0]).days / 365.25
    cagr = (port_eq.iloc[-1] / port_eq.iloc[0]) ** (1.0 / yrs) - 1.0
    vol = float(r.std(ddof=1) * math.sqrt(252.0)) if len(r) > 1 else float("nan")
    sh0 = (
        float(r.mean() / r.std(ddof=1) * math.sqrt(252.0))
        if len(r) > 1 and r.std(ddof=1) > 0
        else float("nan")
    )
    rf_d = (1.0 + RISK_FREE_ANNUAL) ** (1.0 / 252.0) - 1.0
    ex = r - rf_d
    sh6 = (
        float(ex.mean() / ex.std(ddof=1) * math.sqrt(252.0))
        if len(ex) > 1 and ex.std(ddof=1) > 0
        else float("nan")
    )
    max_dd = float((port_eq / port_eq.cummax() - 1.0).min())
    calmar = cagr / abs(max_dd) if max_dd < 0 else float("nan")
    return port_eq, {
        "cagr_pct": round(cagr * 100.0, 2),
        "wealth_1l_inr": round(float(port_eq.iloc[-1]), 0),
        "vol_pct": round(vol * 100.0, 2),
        "sharpe_0": round(sh0, 2),
        "sharpe_6": round(sh6, 2),
        "max_dd_pct": round(max_dd * 100.0, 2),
        "calmar": round(calmar, 2),
        "pct_time_in_bonds": round(float(flag.mean() * 100.0), 1),
        "switches": float(n_switches),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--panel-path", type=Path, default=DEFAULT_PANEL_PATH)
    parser.add_argument("--index-path", type=Path, default=DEFAULT_INDEX_PATH)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--skip-rolling", action="store_true")
    args = parser.parse_args(argv)

    print("Loading NSE survivorship-free panel...")
    panel_df = load_nse_panel(args.panel_path)
    index_monthly = load_index_monthly_returns(args.index_path)
    pit_750 = pd.read_csv(TURNOVER_750_PATH)

    results: dict[str, Any] = {}

    # 1. Primary Cofacto-matched study: Top 960 EQ/BE, close-to-close & next-open
    results["top960_pit_cc"] = run_decile_study(
        panel_df,
        universe_mode="nse_top960_pit",
        survivor_only=False,
        execution="close_to_close",
        top_n=960,
        index_monthly=index_monthly,
    )
    print_decile_table(
        "Top-960 PIT (Close-to-Close, Survivorship-Free)", results["top960_pit_cc"]
    )

    results["top960_pit_moo"] = run_decile_study(
        panel_df,
        universe_mode="nse_top960_pit",
        survivor_only=False,
        execution="next_open",
        top_n=960,
        index_monthly=index_monthly,
    )
    print_decile_table(
        "Top-960 PIT (Next-Open Execution, Survivorship-Free)",
        results["top960_pit_moo"],
    )

    # Delisting terminal-zero sensitivity
    results["top960_pit_cc_delist_zero"] = run_decile_study(
        panel_df,
        universe_mode="nse_top960_pit",
        survivor_only=False,
        execution="close_to_close",
        terminal_delist_return=-1.0,
        top_n=960,
        index_monthly=index_monthly,
    )

    # 2. Survivor-only distortion test (Top-960 restricted to Oct-2026 survivors)
    results["top960_survivor_only_cc"] = run_decile_study(
        panel_df,
        universe_mode="nse_top960_pit",
        survivor_only=True,
        execution="close_to_close",
        top_n=960,
        index_monthly=index_monthly,
    )
    print_decile_table(
        "Top-960 SURVIVOR-ONLY (Distortion Check)", results["top960_survivor_only_cc"]
    )

    # 3. Repo's exact india_turnover750_pit universe
    results["turnover750_pit_moo"] = run_decile_study(
        panel_df,
        universe_mode="india_turnover750_pit",
        survivor_only=False,
        execution="next_open",
        pit_membership=pit_750,
        index_monthly=index_monthly,
    )
    print_decile_table(
        "Repo india_turnover750_pit (Next-Open, Survivorship-Free)",
        results["turnover750_pit_moo"],
    )

    # 4. Executable rolling backtests via screener's engine
    if not args.skip_rolling:
        print("\n=== Running screener rolling engine on india_turnover750_pit ===")
        results["rolling_engine"] = run_rolling_engine_suite(panel_df)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_json = args.out_dir / "results.json"
    out_json.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nSaved full results to {out_json}")


if __name__ == "__main__":
    main()
