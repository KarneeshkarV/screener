#!/usr/bin/env python
"""India Sharpe-momentum, 52WH/40W-EMA, momentum_12_1, and 200-DMA curve backtests."""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from screener.backtester.costs import FlatCommission, IndiaDeliveryCosts
from screener.backtester.price_frames import apply_full_price_adjustment
from screener.strategies.plugins.momentum_12_1 import (
    momentum_12_1_score,
    risk_adjusted_momentum,
)

ROOT = Path(__file__).resolve().parent.parent
SCREENER_HOME = Path.home() / ".screener"
PIT_DIR = SCREENER_HOME / "india_pit"
PRICES_DIR = PIT_DIR / "prices"
YF_PRICES_DIR = SCREENER_HOME / "prices"
UNIVERSE_DIR = ROOT / "data" / "universes"
OUT_DIR = ROOT / "reports" / "kushagra_momentum"

INITIAL_CAPITAL = 10_000_000.0
TRADING_DAYS_PER_YEAR = 252
DEBT_ANNUAL = 0.06
DEBT_DAILY = (1.0 + DEBT_ANNUAL) ** (1.0 / TRADING_DAYS_PER_YEAR) - 1.0
ETF_SWITCH_COST = 0.0012
DELIST_MISSING_SESSIONS = 20

RebalFreq = Literal[
    "weekly", "biweekly", "monthly", "quarterly", "semiannual", "annual"
]
GateFreq = Literal["none", "monthly", "weekly", "daily"]
DefensiveMode = Literal["cash", "debt6", "gold"]
ExitMode = Literal["buffer", "grace_1m"]


@dataclass(frozen=True)
class PricePanel:
    calendar: pd.DatetimeIndex
    entities: list[str]
    entity_to_idx: dict[str, int]
    open_: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    raw_close: np.ndarray
    volume: np.ndarray
    dollar_volume: np.ndarray


@dataclass(frozen=True)
class GoldSeries:
    open_: np.ndarray
    close: np.ndarray


def load_universe_snapshots(path: Path) -> list[tuple[pd.Timestamp, set[str]]]:
    df = pd.read_csv(path)
    df["effective_date"] = pd.to_datetime(df["effective_date"]).dt.normalize()
    df["entity"] = (
        df["symbol"]
        .astype(str)
        .str.removesuffix(".NS")
        .str.replace("/", "_", regex=False)
    )
    return [
        (pd.Timestamp(str(dt)), set(grp["entity"]))
        for dt, grp in df.groupby("effective_date", sort=True)
    ]


def load_static_nifty500(
    *,
    pit_dir: Path = PIT_DIR,
    prices_dir: Path = PRICES_DIR,
    universe_file: Path | None = None,
) -> set[str]:
    emap = pd.read_csv(pit_dir / "entity_map.csv")
    sym_to_ent = dict(zip(emap["symbol"], emap["entity"], strict=False))
    available = {p.stem for p in prices_dir.glob("*.parquet")}
    path = universe_file or (SCREENER_HOME / "universes" / "nifty500_2026-12-01.v2.txt")
    entities: set[str] = set()
    for line in path.read_text().splitlines():
        symbol = line.strip()
        if not symbol or symbol.startswith("#"):
            continue
        bare = symbol.removeprefix("NSE:").removesuffix(".NS")
        entity = (
            sym_to_ent.get(bare)
            or sym_to_ent.get(bare.replace("_", "&"))
            or sym_to_ent.get(bare.replace("_", "-"))
            or bare
        )
        key = entity.replace("/", "_")
        if key in available:
            entities.add(key)
    return entities


def build_membership_mask(
    calendar: pd.DatetimeIndex,
    entity_to_idx: dict[str, int],
    snapshots: list[tuple[pd.Timestamp, set[str]]],
) -> np.ndarray:
    ordered = sorted(snapshots, key=lambda item: item[0])
    mask = np.zeros((len(calendar), len(entity_to_idx)), dtype=bool)
    snap_dates = [dt for dt, _ in ordered]
    snap_indices = [
        np.array([entity_to_idx[e] for e in syms if e in entity_to_idx], dtype=np.int32)
        for _, syms in ordered
    ]
    cur = -1
    for t, day in enumerate(calendar):
        while cur + 1 < len(snap_dates) and snap_dates[cur + 1] <= day:
            cur += 1
        if cur >= 0 and len(snap_indices[cur]):
            mask[t, snap_indices[cur]] = True
    return mask


def load_price_panel(
    entities: Iterable[str],
    *,
    prices_dir: Path = PRICES_DIR,
) -> PricePanel:
    frames: dict[str, pd.DataFrame] = {}
    all_dates: set[pd.Timestamp] = set()
    for entity in sorted(set(entities)):
        path = prices_dir / f"{entity}.parquet"
        if not path.exists():
            continue
        raw = pd.read_parquet(path)
        if raw.empty:
            continue
        raw.index = pd.to_datetime(raw.index).normalize()
        raw = raw[~raw.index.duplicated(keep="last")].sort_index()
        adj = apply_full_price_adjustment(raw)
        if adj.empty:
            continue
        frames[entity] = adj
        all_dates.update(adj.index)

    calendar = pd.DatetimeIndex(sorted(all_dates))
    ent_list = sorted(frames.keys())
    entity_to_idx = {e: i for i, e in enumerate(ent_list)}
    shape = (len(calendar), len(ent_list))

    open_ = np.full(shape, np.nan, dtype=np.float64)
    high = np.full(shape, np.nan, dtype=np.float64)
    low = np.full(shape, np.nan, dtype=np.float64)
    close = np.full(shape, np.nan, dtype=np.float64)
    raw_close = np.full(shape, np.nan, dtype=np.float64)
    volume = np.full(shape, np.nan, dtype=np.float64)
    dollar_volume = np.full(shape, np.nan, dtype=np.float64)

    for j, entity in enumerate(ent_list):
        df = frames[entity]
        pos = calendar.get_indexer(df.index)
        valid = pos >= 0
        pos = pos[valid]
        open_[pos, j] = df["open"].to_numpy(dtype=np.float64)[valid]
        high[pos, j] = df["high"].to_numpy(dtype=np.float64)[valid]
        low[pos, j] = df["low"].to_numpy(dtype=np.float64)[valid]
        close[pos, j] = df["close"].to_numpy(dtype=np.float64)[valid]
        raw_close[pos, j] = df["raw_close"].to_numpy(dtype=np.float64)[valid]
        volume[pos, j] = df["volume"].to_numpy(dtype=np.float64)[valid]
        if "dollar_volume" in df.columns:
            dollar_volume[pos, j] = df["dollar_volume"].to_numpy(dtype=np.float64)[
                valid
            ]
        else:
            dollar_volume[pos, j] = raw_close[pos, j] * volume[pos, j]

    return PricePanel(
        calendar=calendar,
        entities=ent_list,
        entity_to_idx=entity_to_idx,
        open_=open_,
        high=high,
        low=low,
        close=close,
        raw_close=raw_close,
        volume=volume,
        dollar_volume=dollar_volume,
    )


def load_benchmarks(
    calendar: pd.DatetimeIndex,
    *,
    yf_dir: Path = YF_PRICES_DIR,
) -> dict[str, pd.Series]:
    nsei = pd.read_parquet(yf_dir / "^NSEI__full_turnover_v3.parquet")["close"]
    nsei.index = pd.to_datetime(nsei.index).normalize()
    nsei = nsei[~nsei.index.duplicated(keep="last")].sort_index()

    c2 = pd.read_parquet(yf_dir / "^CRSLDX__full_turnover_v2.parquet")["close"]
    c3 = pd.read_parquet(yf_dir / "^CRSLDX__full_turnover_v3.parquet")["close"]
    c2.index = pd.to_datetime(c2.index).normalize()
    c3.index = pd.to_datetime(c3.index).normalize()
    crs = c3.combine_first(c2)
    crs = crs[~crs.index.duplicated(keep="last")].sort_index()
    return {
        "NIFTY50": nsei.reindex(calendar).ffill(),
        "NIFTY500": crs.reindex(calendar).ffill(),
    }


def load_gold_series(
    calendar: pd.DatetimeIndex,
    *,
    yf_dir: Path = YF_PRICES_DIR,
) -> GoldSeries:
    df = pd.read_parquet(yf_dir / "GOLDBEES.NS__full_turnover_v3.parquet")
    df.index = pd.to_datetime(df.index).normalize()
    df = df[~df.index.duplicated(keep="last")].sort_index()
    adj = apply_full_price_adjustment(df)
    # yfinance GOLDBEES.NS has a 100x decimal glitch on 2019-12-19..2019-12-20 around its 100:1 split.
    adj.loc["2019-12-19":"2019-12-20", ["open", "close"]] = np.nan
    open_s = adj["open"].astype(float).ffill().reindex(calendar).ffill().bfill()
    close_s = adj["close"].astype(float).ffill().reindex(calendar).ffill().bfill()
    return GoldSeries(
        open_=open_s.to_numpy(dtype=np.float64),
        close=close_s.to_numpy(dtype=np.float64),
    )


def _own_bar_returns(close: np.ndarray) -> np.ndarray:
    ret_own = np.full_like(close, np.nan, dtype=np.float64)
    for j in range(close.shape[1]):
        col = close[:, j]
        valid = np.flatnonzero(np.isfinite(col) & (col > 0))
        if len(valid) >= 2:
            ret_own[valid[1:], j] = col[valid[1:]] / col[valid[:-1]] - 1.0
    return ret_own


def compute_circuit_hits(panel: PricePanel, window: int = 126) -> np.ndarray:
    ret_own = _own_bar_returns(panel.close)
    tol = 0.001 * panel.close
    upper = (ret_own >= 0.049) & (np.abs(panel.high - panel.close) <= tol)
    lower = (ret_own <= -0.049) & (np.abs(panel.close - panel.low) <= tol)
    locks = (upper | lower).astype(np.float64)
    return (
        pd.DataFrame(locks, index=panel.calendar)
        .rolling(window, min_periods=1)
        .sum()
        .to_numpy()
    )


def compute_sharpe_factors(panel: PricePanel) -> dict[str, np.ndarray]:
    ret_own = _own_bar_returns(panel.close)
    ret_df = pd.DataFrame(ret_own, index=panel.calendar)
    close_df = pd.DataFrame(panel.close, index=panel.calendar)
    traded = (
        np.isfinite(panel.close)
        & (panel.close > 0)
        & (np.nan_to_num(panel.volume, nan=0.0) > 0)
    )

    sharpe_mean: dict[int, np.ndarray] = {}
    retvol_ann: dict[int, np.ndarray] = {}
    retvol_raw: dict[int, np.ndarray] = {}
    sqrt_year = math.sqrt(TRADING_DAYS_PER_YEAR)

    for length in (252, 189, 126, 63):
        min_obs = int(math.ceil(0.85 * length))
        roll_mean = ret_df.rolling(length, min_periods=min_obs).mean().to_numpy()
        roll_std = ret_df.rolling(length, min_periods=min_obs).std(ddof=1).to_numpy()
        ann_vol = roll_std * sqrt_year
        valid_vol = np.isfinite(ann_vol) & (ann_vol > 1e-8)

        base_close = close_df.ffill(limit=5).shift(length).to_numpy()
        cum_ret = np.where(
            traded & np.isfinite(base_close) & (base_close > 0),
            panel.close / np.where(base_close > 0, base_close, np.nan) - 1.0,
            np.nan,
        )
        ok = np.isfinite(roll_mean) & valid_vol & traded & np.isfinite(cum_ret)
        safe_std = np.where(ok, roll_std, np.nan)
        safe_ann = np.where(ok, ann_vol, np.nan)
        sharpe_mean[length] = np.where(ok, (roll_mean / safe_std) * sqrt_year, np.nan)
        retvol_raw[length] = np.where(ok, cum_ret / safe_ann, np.nan)
        retvol_ann[length] = np.where(
            ok, (cum_ret * (TRADING_DAYS_PER_YEAR / length)) / safe_ann, np.nan
        )

    skip_window = 231
    min_skip = int(math.ceil(0.85 * skip_window))
    m11 = ret_df.rolling(skip_window, min_periods=min_skip).mean().shift(21).to_numpy()
    s11 = (
        ret_df.rolling(skip_window, min_periods=min_skip)
        .std(ddof=1)
        .shift(21)
        .to_numpy()
    )
    ok11 = traded & np.isfinite(m11) & np.isfinite(s11) & (s11 > 1e-8)
    sharpe_12_1 = np.where(
        ok11, (m11 / np.where(ok11, s11, np.nan)) * sqrt_year, np.nan
    )

    base252 = close_df.ffill(limit=5).shift(252).to_numpy()
    roc_12m = np.where(
        traded & np.isfinite(base252) & (base252 > 0) & np.isfinite(sharpe_mean[252]),
        panel.close / np.where(base252 > 0, base252, np.nan) - 1.0,
        np.nan,
    )

    return {
        "sharpe_1y": sharpe_mean[252],
        "sharpe_avg_12_9_6_3": (
            sharpe_mean[252] + sharpe_mean[189] + sharpe_mean[126] + sharpe_mean[63]
        )
        / 4.0,
        "retvol_1y": retvol_raw[252],
        "retvol_avg_ann": (
            retvol_ann[252] + retvol_ann[189] + retvol_ann[126] + retvol_ann[63]
        )
        / 4.0,
        "retvol_avg_raw": (
            retvol_raw[252] + retvol_raw[189] + retvol_raw[126] + retvol_raw[63]
        )
        / 4.0,
        "sharpe_12_1": sharpe_12_1,
        "roc_12m": roc_12m,
    }


def compute_m12_1_factors(panel: PricePanel) -> dict[str, np.ndarray]:
    shape = panel.close.shape
    mom_12_1 = np.full(shape, np.nan, dtype=np.float64)
    mom_12_1_riskadj = np.full(shape, np.nan, dtype=np.float64)
    mom_12_1_trend = np.full(shape, np.nan, dtype=np.float64)

    for j in range(shape[1]):
        valid = np.isfinite(panel.close[:, j]) & (panel.close[:, j] > 0)
        if not valid.any():
            continue
        idx = panel.calendar[valid]
        c_ser = pd.Series(panel.close[valid, j], index=idx, dtype=float)
        v_ser = pd.Series(panel.volume[valid, j], index=idx, dtype=float)
        mom = momentum_12_1_score(c_ser, v_ser)
        _, _, riskadj = risk_adjusted_momentum(c_ser, v_ser)
        sma200 = c_ser.rolling(200, min_periods=200).mean()
        trend = mom.where(c_ser > sma200)

        mom_12_1[valid, j] = mom.to_numpy(dtype=np.float64)
        mom_12_1_riskadj[valid, j] = riskadj.to_numpy(dtype=np.float64)
        mom_12_1_trend[valid, j] = trend.to_numpy(dtype=np.float64)

    return {
        "momentum_12_1": mom_12_1,
        "momentum_12_1_riskadj": mom_12_1_riskadj,
        "momentum_12_1_trend": mom_12_1_trend,
    }


def compute_ew_universe_index(panel: PricePanel, membership: np.ndarray) -> pd.Series:
    ret_own = np.clip(_own_bar_returns(panel.close), -0.4, 0.4)
    idx_ret = np.zeros(len(panel.calendar), dtype=np.float64)
    for t in range(1, len(panel.calendar)):
        active = membership[t - 1] & np.isfinite(ret_own[t])
        if active.any():
            idx_ret[t] = float(np.nanmean(ret_own[t, active]))
    return pd.Series(100.0 * np.cumprod(1.0 + idx_ret), index=panel.calendar)


def rebalance_signal_indices(
    calendar: pd.DatetimeIndex,
    start_ts: pd.Timestamp,
    end_ts: pd.Timestamp,
    freq: RebalFreq,
    *,
    seed_before_start: bool = True,
) -> list[int]:
    total = len(calendar)
    first_exec_idx = int(calendar.searchsorted(start_ts, side="left"))
    last_exec_idx = int(calendar.searchsorted(end_ts, side="right")) - 1
    if first_exec_idx < 1 or last_exec_idx <= first_exec_idx:
        return []

    if freq == "weekly":
        iso = calendar.isocalendar()
        keys = iso["year"].to_numpy() * 100 + iso["week"].to_numpy()
    elif freq == "biweekly":
        iso = calendar.isocalendar()
        keys = iso["year"].to_numpy() * 100 + (iso["week"].to_numpy() // 2)
    elif freq == "monthly":
        keys = calendar.year.to_numpy() * 100 + calendar.month.to_numpy()
    elif freq == "quarterly":
        keys = calendar.year.to_numpy() * 10 + ((calendar.month.to_numpy() - 1) // 3)
    elif freq == "semiannual":
        keys = calendar.year.to_numpy() * 10 + ((calendar.month.to_numpy() - 1) // 6)
    elif freq == "annual":
        keys = calendar.year.to_numpy()
    else:
        raise ValueError(f"Unknown rebalance frequency: {freq}")

    sig_indices: list[int] = [first_exec_idx - 1] if seed_before_start else []
    last_fillable_signal_idx = min(last_exec_idx, total - 1)
    for i in range(first_exec_idx, last_fillable_signal_idx):
        if keys[i] != keys[i + 1] and (not sig_indices or sig_indices[-1] != i):
            sig_indices.append(i)
    return sig_indices


def build_curve_gate(
    curve: pd.Series,
    calendar: pd.DatetimeIndex,
    *,
    window: int = 200,
    ma_kind: Literal["sma", "ema"] = "sma",
    band: float = 0.0,
) -> np.ndarray:
    aligned = curve.reindex(calendar).ffill()
    if ma_kind == "sma":
        ma = aligned.rolling(window, min_periods=window).mean()
    else:
        ma = aligned.ewm(span=window, adjust=False, min_periods=window).mean()

    vals = aligned.to_numpy(dtype=np.float64)
    mvals = ma.to_numpy(dtype=np.float64)
    gate = np.ones(len(calendar), dtype=bool)
    state = True
    for t in range(len(calendar)):
        if not (np.isfinite(vals[t]) and np.isfinite(mvals[t]) and mvals[t] > 0):
            gate[t] = True
            continue
        if band <= 0.0:
            state = bool(vals[t] >= mvals[t])
        elif state and vals[t] < mvals[t] * (1.0 - band):
            state = False
        elif (not state) and vals[t] > mvals[t] * (1.0 + band):
            state = True
        gate[t] = state
    return gate


def _weekly_frozen_gate(
    gate_signal: np.ndarray, calendar: pd.DatetimeIndex
) -> np.ndarray:
    iso = calendar.isocalendar()
    wk = iso["year"].to_numpy() * 100 + iso["week"].to_numpy()
    wk_ends = np.r_[wk[:-1] != wk[1:], True]
    frozen = np.ones_like(gate_signal, dtype=bool)
    state = True
    for t in range(len(calendar)):
        if wk_ends[t]:
            state = bool(gate_signal[t])
        frozen[t] = state
    return frozen


def compute_curve_metrics(
    equity: pd.Series,
    benchmark: pd.Series | None,
    trades: list[dict[str, Any]],
    total_buy_notional: float,
    total_sell_notional: float,
    total_costs: float,
    *,
    initial_capital: float = INITIAL_CAPITAL,
) -> dict[str, Any]:
    eq = equity.dropna()
    if len(eq) < 2 or initial_capital <= 0:
        return {}
    years = max((eq.index[-1] - eq.index[0]).days / 365.25, 1e-9)
    total_ret = float(eq.iloc[-1] / initial_capital - 1.0)
    cagr = float((eq.iloc[-1] / initial_capital) ** (1.0 / years) - 1.0)
    first_ret = float(eq.iloc[0] / initial_capital - 1.0)
    rets = pd.concat(
        [pd.Series([first_ret], index=[eq.index[0]]), eq.pct_change().iloc[1:]]
    ).dropna()
    std = float(rets.std(ddof=1)) if len(rets) > 1 else 0.0
    vol = std * math.sqrt(TRADING_DAYS_PER_YEAR)
    sharpe = (
        float(rets.mean() / std * math.sqrt(TRADING_DAYS_PER_YEAR)) if std > 0 else 0.0
    )
    down = rets[rets < 0]
    down_std = (
        float(np.sqrt((down**2).mean()) * math.sqrt(TRADING_DAYS_PER_YEAR))
        if len(down)
        else 0.0
    )
    sortino = (
        float(rets.mean() * TRADING_DAYS_PER_YEAR / down_std) if down_std > 0 else 0.0
    )

    peak = eq.cummax().clip(lower=initial_capital)
    dd = eq / peak - 1.0
    max_dd = float(dd.min())
    dd_end_dt = dd.idxmin()
    prior_slice = eq.loc[:dd_end_dt]
    dd_start_dt = (
        eq.index[0]
        if float(prior_slice.max()) < initial_capital
        else prior_slice.idxmax()
    )
    calmar = float(cagr / abs(max_dd)) if max_dd < 0 else 0.0
    dd_to_cagr = float(abs(max_dd) / cagr) if cagr > 0 else None

    longest_dd_days = 0
    cur_start: pd.Timestamp | None = None
    eq_dates = pd.DatetimeIndex(eq.index)
    for dt_ts, underwater in zip(eq_dates, (dd < 0).to_numpy(dtype=bool), strict=True):
        if underwater and cur_start is None:
            cur_start = dt_ts
        elif not underwater and cur_start is not None:
            longest_dd_days = max(longest_dd_days, (dt_ts - cur_start).days)
            cur_start = None
    if cur_start is not None:
        longest_dd_days = max(longest_dd_days, (eq_dates[-1] - cur_start).days)

    yearly: dict[str, float] = {}
    prev = float(initial_capital)
    eq_yr = eq.resample("YE").last()
    for yr_ts, val in zip(
        pd.DatetimeIndex(eq_yr.index), eq_yr.to_numpy(dtype=float), strict=True
    ):
        yearly[str(yr_ts.year)] = float(val / prev - 1.0)
        prev = float(val)

    closed = [t for t in trades if t.get("closed")]
    rets_t = np.array([t["return_pct"] for t in closed], dtype=float)
    gains = float(rets_t[rets_t > 0].sum()) if len(rets_t) else 0.0
    losses = float(-rets_t[rets_t < 0].sum()) if len(rets_t) else 0.0
    profit_factor = float(gains / losses) if losses > 0 else None

    avg_eq = float(eq.mean())
    annual_turnover = float(
        0.5 * (total_buy_notional + total_sell_notional) / (avg_eq * years)
    )
    cost_drag = float(total_costs / (avg_eq * years))

    bench_cagr: float | None = None
    bench_dd: float | None = None
    if benchmark is not None:
        b = benchmark.reindex(eq.index).dropna()
        if len(b) >= 2:
            byears = max((b.index[-1] - b.index[0]).days / 365.25, 1e-9)
            bench_cagr = float((b.iloc[-1] / b.iloc[0]) ** (1.0 / byears) - 1.0)
            bench_dd = float((b / b.cummax() - 1.0).min())

    return {
        "start": str(eq.index[0].date()),
        "end": str(eq.index[-1].date()),
        "years": round(years, 2),
        "cagr": cagr,
        "total_return": total_ret,
        "vol_annual": vol,
        "sharpe": sharpe,
        "sortino": sortino,
        "calmar": calmar,
        "max_drawdown": max_dd,
        "dd_to_cagr": dd_to_cagr,
        "dd_peak_date": str(pd.Timestamp(dd_start_dt).date()),
        "dd_trough_date": str(pd.Timestamp(dd_end_dt).date()),
        "longest_dd_days": longest_dd_days,
        "final_equity": float(eq.iloc[-1]),
        "trades": len(closed),
        "win_rate": float((rets_t > 0).mean()) if len(rets_t) else 0.0,
        "avg_trade_return": float(rets_t.mean()) if len(rets_t) else 0.0,
        "median_trade_return": float(np.median(rets_t)) if len(rets_t) else 0.0,
        "profit_factor": profit_factor,
        "avg_hold_days": float(np.mean([t["hold_days"] for t in closed]))
        if closed
        else 0.0,
        "delisted_exits": sum(1 for t in closed if t.get("exit_reason") == "delisted"),
        "annual_turnover_oneway": annual_turnover,
        "cost_drag_ann": cost_drag,
        "total_costs": total_costs,
        "benchmark_cagr": bench_cagr,
        "benchmark_max_dd": bench_dd,
        "excess_cagr": (cagr - bench_cagr) if bench_cagr is not None else None,
        "yearly_returns": yearly,
    }


def rolling_3y_win_rate(eq_a: pd.Series, eq_b: pd.Series) -> dict[str, Any]:
    df = pd.concat([eq_a.rename("a"), eq_b.rename("b")], axis=1).dropna()
    monthly = df.resample("ME").last().dropna()
    if len(monthly) < 37:
        return {"n_windows": 0, "a_wins": 0, "win_rate": None, "median_spread": None}
    cagr_a = (monthly["a"] / monthly["a"].shift(36)) ** (1.0 / 3.0) - 1.0
    cagr_b = (monthly["b"] / monthly["b"].shift(36)) ** (1.0 / 3.0) - 1.0
    spread = (cagr_a - cagr_b).dropna()
    return {
        "n_windows": int(len(spread)),
        "a_wins": int((spread > 0).sum()),
        "win_rate": float((spread > 0).mean()),
        "median_spread": float(spread.median()),
        "min_spread": float(spread.min()),
        "max_spread": float(spread.max()),
    }


def split_half_stats(eq: pd.Series, mid: str = "2020-12-01") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for label, sub in (("h1", eq.loc[:mid].dropna()), ("h2", eq.loc[mid:].dropna())):
        if len(sub) < 20:
            continue
        yrs = max((sub.index[-1] - sub.index[0]).days / 365.25, 1e-6)
        rets = sub.pct_change().dropna()
        std = float(rets.std(ddof=1)) if len(rets) > 1 else 0.0
        out[f"{label}_cagr"] = float((sub.iloc[-1] / sub.iloc[0]) ** (1.0 / yrs) - 1.0)
        out[f"{label}_dd"] = float((sub / sub.cummax() - 1.0).min())
        out[f"{label}_sharpe"] = (
            float(rets.mean() / std * math.sqrt(TRADING_DAYS_PER_YEAR))
            if std > 0
            else 0.0
        )
    return out


def run_rank_buffer_backtest(
    *,
    panel: PricePanel,
    membership: np.ndarray,
    scores: np.ndarray,
    start_date: str,
    end_date: str,
    top_n: int,
    worst_rank_m: int,
    exit_mode: ExitMode = "buffer",
    freq: RebalFreq = "monthly",
    rebalance_kept: bool = True,
    slippage_bps: float = 10.0,
    cost_model_name: Literal["india", "gross"] = "india",
    exec_price: Literal["next_open", "same_close"] = "next_open",
    min_raw_price: float = 10.0,
    circuit_hits: np.ndarray | None = None,
    max_circuit_hits: int | None = None,
    require_positive_score: bool = False,
    gate_signal: np.ndarray | None = None,
    gate_freq: GateFreq = "none",
    risk_off_equity_frac: float = 0.0,
    defensive_mode: DefensiveMode = "cash",
    gold_series: GoldSeries | None = None,
    missing_delist_sessions: int = DELIST_MISSING_SESSIONS,
    benchmark: pd.Series | None = None,
) -> tuple[dict[str, Any], pd.Series, list[dict[str, Any]]]:
    if defensive_mode == "gold" and gold_series is None:
        raise ValueError("gold_series is required when defensive_mode='gold'")
    start_ts = pd.Timestamp(start_date)
    end_ts = pd.Timestamp(end_date)
    cal = panel.calendar
    s_idx = int(cal.searchsorted(start_ts, side="left"))
    e_idx = int(cal.searchsorted(end_ts, side="right")) - 1

    cost_model = (
        IndiaDeliveryCosts() if cost_model_name == "india" else FlatCommission(bps=0.0)
    )
    slip = slippage_bps / 10_000.0
    effective_gate = (
        _weekly_frozen_gate(gate_signal, cal)
        if gate_signal is not None and gate_freq == "weekly"
        else gate_signal
    )

    sig_indices = rebalance_signal_indices(cal, start_ts, end_ts, freq)
    exec_to_sig: dict[int, int] = {}
    for sig_i in sig_indices:
        ex_i = sig_i if exec_price == "same_close" else sig_i + 1
        if s_idx <= ex_i <= e_idx:
            exec_to_sig[ex_i] = sig_i

    cash = INITIAL_CAPITAL
    gold_shares = 0.0
    holdings: dict[int, dict[str, Any]] = {}
    pending_sells: dict[int, str] = {}
    trades: list[dict[str, Any]] = []
    total_buy_notional = 0.0
    total_sell_notional = 0.0
    total_costs = 0.0
    equity_vals = np.full(e_idx - s_idx + 1, np.nan, dtype=np.float64)

    current_risk_on = True
    switches = 0
    days_risk_off = 0

    def px_at(t: int, j: int) -> float:
        return float(
            panel.open_[t, j] if exec_price == "next_open" else panel.close[t, j]
        )

    def gold_px_at(t: int) -> float:
        assert gold_series is not None
        return float(
            gold_series.open_[t] if exec_price == "next_open" else gold_series.close[t]
        )

    def liquidate_gold(t: int) -> None:
        nonlocal cash, gold_shares, total_costs
        if gold_shares <= 0.0:
            return
        gross = gold_shares * gold_px_at(t)
        fee = gross * ETF_SWITCH_COST
        cash += gross - fee
        total_costs += fee
        gold_shares = 0.0

    def deploy_gold(t: int) -> None:
        nonlocal cash, gold_shares, total_costs
        if defensive_mode != "gold" or cash <= 1.0:
            return
        px = gold_px_at(t)
        if not (np.isfinite(px) and px > 0):
            return
        fee = cash * ETF_SWITCH_COST
        gold_shares += (cash - fee) / px
        total_costs += fee
        cash = 0.0

    def sell_position(j: int, t: int, price: float, reason: str) -> None:
        nonlocal cash, total_sell_notional, total_costs
        pos = holdings.pop(j)
        shares = pos["shares"]
        fill = price * (1.0 - slip)
        gross = shares * fill
        fee = gross * cost_model.side_cost_fraction("sell", gross)
        proceeds = gross - fee
        cash += proceeds
        total_sell_notional += gross
        total_costs += fee
        total_proceeds = pos["trim_proceeds"] + proceeds
        invested = pos["total_invested"]
        ret_pct = (total_proceeds / invested - 1.0) if invested > 0 else 0.0
        trades.append(
            {
                "entity": panel.entities[j],
                "entry_date": str(pos["entry_date"].date()),
                "exit_date": str(cal[t].date()),
                "entry_price": pos["entry_price"],
                "exit_price": fill,
                "shares": shares,
                "pnl": total_proceeds - invested,
                "return_pct": ret_pct,
                "hold_days": int((cal[t] - pos["entry_date"]).days),
                "exit_reason": reason,
                "closed": True,
            }
        )

    def rank_universe(sig_t: int) -> tuple[np.ndarray, dict[int, int]]:
        elig = (
            membership[sig_t]
            & np.isfinite(scores[sig_t])
            & np.isfinite(panel.raw_close[sig_t])
            & (panel.raw_close[sig_t] >= min_raw_price)
            & np.isfinite(panel.volume[sig_t])
            & (panel.volume[sig_t] > 0)
        )
        if require_positive_score:
            elig = elig & (scores[sig_t] > 0)
        if circuit_hits is not None and max_circuit_hits is not None:
            elig = elig & (circuit_hits[sig_t] <= max_circuit_hits)
        elig_idx = np.flatnonzero(elig)
        order = elig_idx[np.argsort(-scores[sig_t, elig_idx], kind="mergesort")]
        return order, {int(j): r + 1 for r, j in enumerate(order)}

    def rebalance_book(t: int, sig_t: int, target_frac: float) -> None:
        nonlocal cash, total_buy_notional, total_sell_notional, total_costs
        if target_frac <= 0.0:
            for j in list(holdings.keys()):
                px = px_at(t, j)
                if np.isfinite(px) and px > 0:
                    sell_position(j, t, px, "regime")
                else:
                    pending_sells[j] = "regime"
            return

        order, rank_of = rank_universe(sig_t)
        to_sell: list[tuple[int, str]] = []
        kept: list[int] = []
        for j, pos in holdings.items():
            rk = rank_of.get(j)
            if rk is None:
                to_sell.append((j, "dropped_universe"))
            elif rk > worst_rank_m:
                to_sell.append((j, "rank_exit"))
            elif exit_mode == "grace_1m":
                if rk <= top_n:
                    pos["grace_used"] = False
                    kept.append(j)
                elif pos["grace_used"]:
                    to_sell.append((j, "grace_exit"))
                else:
                    pos["grace_used"] = True
                    kept.append(j)
            else:
                kept.append(j)

        for j, reason in to_sell:
            px = px_at(t, j)
            if np.isfinite(px) and px > 0:
                sell_position(j, t, px, reason)
            else:
                pending_sells[j] = reason

        held_set = set(holdings.keys())
        active_kept = [j for j in kept if j in holdings]
        openings = max(0, top_n - len(active_kept) - len(pending_sells))
        chosen = (
            [int(j) for j in order if int(j) not in held_set][:openings]
            if openings > 0
            else []
        )
        new_buys = [j for j in chosen if np.isfinite(px_at(t, j)) and px_at(t, j) > 0]

        if not (active_kept or new_buys):
            return

        if not rebalance_kept and target_frac >= 1.0:
            if new_buys and cash > 1.0:
                slot_cash = cash / max(openings, len(chosen))
                for j in new_buys:
                    px = px_at(t, j)
                    fill = px * (1.0 + slip)
                    fee_rate = cost_model.side_cost_fraction("buy", slot_cash)
                    gross = slot_cash / (1.0 + fee_rate)
                    fee = slot_cash - gross
                    cash -= slot_cash
                    total_buy_notional += gross
                    total_costs += fee
                    holdings[j] = {
                        "shares": gross / fill,
                        "entry_date": cal[t],
                        "entry_price": fill,
                        "total_invested": slot_cash,
                        "trim_proceeds": 0.0,
                        "grace_used": False,
                        "last_price": px,
                        "missing_streak": 0,
                    }
            return

        held_val = 0.0
        for j, pos in holdings.items():
            if j in pending_sells:
                continue
            px = px_at(t, j)
            if not (np.isfinite(px) and px > 0):
                px = pos["last_price"]
            held_val += pos["shares"] * px
        deployable_eq = cash + held_val
        active_slots = max(1, top_n - len(pending_sells))
        target_slot = (deployable_eq * target_frac) / active_slots

        for j in active_kept:
            px = px_at(t, j)
            if not (np.isfinite(px) and px > 0):
                continue
            diff = holdings[j]["shares"] * px - target_slot
            if diff > 1e-6 * deployable_eq:
                trim_sh = diff / px
                fill = px * (1.0 - slip)
                gross = trim_sh * fill
                fee = gross * cost_model.side_cost_fraction("sell", gross)
                net_proceeds = gross - fee
                cash += net_proceeds
                total_sell_notional += gross
                total_costs += fee
                holdings[j]["shares"] -= trim_sh
                holdings[j]["trim_proceeds"] += net_proceeds

        buy_reqs: list[tuple[int, float, float]] = []
        for j in active_kept:
            px = px_at(t, j)
            if not (np.isfinite(px) and px > 0):
                continue
            need = target_slot - holdings[j]["shares"] * px
            if need > 1e-6 * deployable_eq:
                buy_reqs.append((j, px, need))
        for j in new_buys:
            buy_reqs.append((j, px_at(t, j), target_slot))

        total_need = sum(
            need * (1.0 + cost_model.side_cost_fraction("buy", need))
            for _, _, need in buy_reqs
        )
        scale = min(1.0, cash / total_need) if total_need > 0 else 0.0
        for j, px, need in buy_reqs:
            alloc = need * scale
            if alloc <= 0:
                continue
            fill = px * (1.0 + slip)
            fee_rate = cost_model.side_cost_fraction("buy", alloc)
            gross = alloc
            fee = gross * fee_rate
            total_out = gross + fee
            if total_out > cash:
                gross = cash / (1.0 + fee_rate)
                fee = cash - gross
                total_out = cash
            shares = gross / fill
            cash -= total_out
            total_buy_notional += gross
            total_costs += fee
            if j in holdings:
                holdings[j]["shares"] += shares
                holdings[j]["total_invested"] += total_out
            else:
                holdings[j] = {
                    "shares": shares,
                    "entry_date": cal[t],
                    "entry_price": fill,
                    "total_invested": total_out,
                    "trim_proceeds": 0.0,
                    "grace_used": False,
                    "last_price": px,
                    "missing_streak": 0,
                }

    for t in range(s_idx, e_idx + 1):
        if t > s_idx and cash > 0 and defensive_mode == "debt6" and not current_risk_on:
            cash *= 1.0 + DEBT_DAILY

        for j in list(pending_sells.keys()):
            if j not in holdings:
                pending_sells.pop(j, None)
                continue
            px = px_at(t, j)
            if np.isfinite(px) and px > 0:
                sell_position(j, t, px, pending_sells.pop(j))

        prev_t = t - 1
        gate_changed = False
        if (
            gate_freq in ("daily", "weekly")
            and effective_gate is not None
            and prev_t >= 0
        ):
            desired = bool(effective_gate[prev_t])
            if desired != current_risk_on:
                current_risk_on = desired
                switches += 1
                gate_changed = True
                liquidate_gold(t)
                rebalance_book(t, prev_t, 1.0 if desired else risk_off_equity_frac)
                if not desired:
                    deploy_gold(t)

        if t in exec_to_sig:
            sig_t = exec_to_sig[t]
            if gate_freq == "monthly" and effective_gate is not None:
                desired = bool(effective_gate[sig_t])
                if desired != current_risk_on:
                    current_risk_on = desired
                    switches += 1
                    liquidate_gold(t)
                    rebalance_book(
                        t, sig_t, 1.0 if current_risk_on else risk_off_equity_frac
                    )
                    if not current_risk_on:
                        deploy_gold(t)
                elif current_risk_on or risk_off_equity_frac > 0.0:
                    if not current_risk_on:
                        liquidate_gold(t)
                    rebalance_book(
                        t, sig_t, 1.0 if current_risk_on else risk_off_equity_frac
                    )
                    if not current_risk_on:
                        deploy_gold(t)
                elif cash > 1.0:
                    deploy_gold(t)
            elif not gate_changed:
                if current_risk_on or risk_off_equity_frac > 0.0:
                    if not current_risk_on:
                        liquidate_gold(t)
                    rebalance_book(
                        t, sig_t, 1.0 if current_risk_on else risk_off_equity_frac
                    )
                    if not current_risk_on:
                        deploy_gold(t)
                elif cash > 1.0:
                    deploy_gold(t)

        if not current_risk_on:
            days_risk_off += 1

        mkt_val = 0.0
        for j in list(holdings.keys()):
            pos = holdings[j]
            c = panel.close[t, j]
            if np.isfinite(c) and c > 0:
                pos["last_price"] = float(c)
                pos["missing_streak"] = 0
                mkt_val += pos["shares"] * pos["last_price"]
            else:
                pos["missing_streak"] += 1
                if pos["missing_streak"] >= missing_delist_sessions:
                    pending_sells.pop(j, None)
                    sell_position(j, t, pos["last_price"], "delisted")
                else:
                    mkt_val += pos["shares"] * pos["last_price"]
        gold_val = (
            gold_shares * float(gold_series.close[t])
            if gold_shares > 0.0 and gold_series is not None
            else 0.0
        )
        equity_vals[t - s_idx] = cash + mkt_val + gold_val

    for j, pos in holdings.items():
        val = pos["shares"] * pos["last_price"]
        total_proceeds = pos["trim_proceeds"] + val
        invested = pos["total_invested"]
        ret_pct = (total_proceeds / invested - 1.0) if invested > 0 else 0.0
        trades.append(
            {
                "entity": panel.entities[j],
                "entry_date": str(pos["entry_date"].date()),
                "exit_date": str(cal[e_idx].date()),
                "entry_price": pos["entry_price"],
                "exit_price": pos["last_price"],
                "shares": pos["shares"],
                "pnl": total_proceeds - invested,
                "return_pct": ret_pct,
                "hold_days": int((cal[e_idx] - pos["entry_date"]).days),
                "exit_reason": "eod_mark",
                "closed": False,
            }
        )

    eq_series = pd.Series(equity_vals, index=cal[s_idx : e_idx + 1])
    metrics = compute_curve_metrics(
        eq_series,
        benchmark,
        trades,
        total_buy_notional,
        total_sell_notional,
        total_costs,
    )
    metrics["switches"] = switches
    metrics["pct_time_risk_off"] = round(days_risk_off / max(len(eq_series), 1), 4)
    return metrics, eq_series, trades


def run_gurjot_backtest(
    *,
    panel: PricePanel,
    membership: np.ndarray,
    tiebreak_score: np.ndarray,
    start_date: str,
    end_date: str,
    max_slots: int,
    annual_rebalance: bool = True,
    slippage_bps: float = 10.0,
    cost_model_name: Literal["india", "gross"] = "india",
    min_raw_price: float = 10.0,
    missing_delist_sessions: int = DELIST_MISSING_SESSIONS,
    benchmark: pd.Series | None = None,
) -> tuple[dict[str, Any], pd.Series, list[dict[str, Any]]]:
    cal = panel.calendar
    total = len(cal)
    s_idx = int(cal.searchsorted(pd.Timestamp(start_date), side="left"))
    e_idx = int(cal.searchsorted(pd.Timestamp(end_date), side="right")) - 1

    cost_model = (
        IndiaDeliveryCosts() if cost_model_name == "india" else FlatCommission(bps=0.0)
    )
    slip = slippage_bps / 10_000.0

    close_df = pd.DataFrame(panel.close, index=cal)
    roll_max_252 = close_df.rolling(252, min_periods=220).max().to_numpy()
    traded = (
        np.isfinite(panel.close)
        & (panel.close > 0)
        & (np.nan_to_num(panel.volume, nan=0.0) > 0)
    )
    entry_52wh = (
        traded
        & np.isfinite(roll_max_252)
        & (panel.close >= roll_max_252 * (1.0 - 1e-12))
        & np.isfinite(panel.raw_close)
        & (panel.raw_close >= min_raw_price)
    )

    iso = cal.isocalendar()
    week_keys = iso["year"].to_numpy() * 100 + iso["week"].to_numpy()
    week_end_indices = [
        i for i in range(total - 1) if week_keys[i] != week_keys[i + 1]
    ] + [total - 1]
    weekly_close = close_df.ffill(limit=5).iloc[week_end_indices]
    weekly_ema40 = weekly_close.ewm(span=40, adjust=False, min_periods=40).mean()
    weekly_exit_bool = (weekly_close < weekly_ema40).to_numpy()
    week_end_to_row = {idx: r for r, idx in enumerate(week_end_indices)}

    years_arr = cal.year.to_numpy()
    annual_rebal_days = {
        i for i in range(s_idx + 1, e_idx + 1) if years_arr[i] != years_arr[i - 1]
    }

    cash = INITIAL_CAPITAL
    holdings: dict[int, dict[str, Any]] = {}
    pending_sells: dict[int, str] = {}
    trades: list[dict[str, Any]] = []
    total_buy_notional = 0.0
    total_sell_notional = 0.0
    total_costs = 0.0
    equity_vals = np.full(e_idx - s_idx + 1, np.nan, dtype=np.float64)

    def sell_pos(j: int, t: int, price: float, reason: str) -> None:
        nonlocal cash, total_sell_notional, total_costs
        pos = holdings.pop(j)
        shares = pos["shares"]
        fill = price * (1.0 - slip)
        gross = shares * fill
        fee = gross * cost_model.side_cost_fraction("sell", gross)
        proceeds = gross - fee
        cash += proceeds
        total_sell_notional += gross
        total_costs += fee
        total_proceeds = pos["trim_proceeds"] + proceeds
        invested = pos["total_invested"]
        ret_pct = (total_proceeds / invested - 1.0) if invested > 0 else 0.0
        trades.append(
            {
                "entity": panel.entities[j],
                "entry_date": str(pos["entry_date"].date()),
                "exit_date": str(cal[t].date()),
                "entry_price": pos["entry_price"],
                "exit_price": fill,
                "shares": shares,
                "pnl": total_proceeds - invested,
                "return_pct": ret_pct,
                "hold_days": int((cal[t] - pos["entry_date"]).days),
                "exit_reason": reason,
                "closed": True,
            }
        )

    for t in range(s_idx, e_idx + 1):
        prev_t = t - 1

        if prev_t in week_end_to_row:
            wrow = week_end_to_row[prev_t]
            for j in list(holdings.keys()):
                if weekly_exit_bool[wrow, j]:
                    pending_sells.setdefault(j, "below_40w_ema")

        for j in list(pending_sells.keys()):
            if j not in holdings:
                pending_sells.pop(j, None)
                continue
            px = float(panel.open_[t, j])
            if np.isfinite(px) and px > 0:
                sell_pos(j, t, px, pending_sells.pop(j))

        if annual_rebalance and t in annual_rebal_days and len(holdings) >= 2:
            held_val = 0.0
            px_map: dict[int, float] = {}
            for j, pos in holdings.items():
                px = float(panel.open_[t, j])
                if not (np.isfinite(px) and px > 0):
                    px = pos["last_price"]
                px_map[j] = px
                held_val += pos["shares"] * px
            total_eq = cash + held_val
            target_each = total_eq / max(len(holdings), max_slots)
            for j in list(holdings.keys()):
                if not (np.isfinite(panel.open_[t, j]) and panel.open_[t, j] > 0):
                    continue
                px = px_map[j]
                diff = holdings[j]["shares"] * px - target_each
                if diff > 1e-6 * total_eq:
                    trim_sh = diff / px
                    fill = px * (1.0 - slip)
                    gross = trim_sh * fill
                    fee = gross * cost_model.side_cost_fraction("sell", gross)
                    net_proceeds = gross - fee
                    cash += net_proceeds
                    total_sell_notional += gross
                    total_costs += fee
                    holdings[j]["shares"] -= trim_sh
                    holdings[j]["trim_proceeds"] += net_proceeds
            reqs: list[tuple[int, float, float]] = []
            for j in list(holdings.keys()):
                if not (np.isfinite(panel.open_[t, j]) and panel.open_[t, j] > 0):
                    continue
                px = px_map[j]
                need = target_each - holdings[j]["shares"] * px
                if need > 1e-6 * total_eq:
                    reqs.append((j, px, need))
            total_need = sum(
                n * (1.0 + cost_model.side_cost_fraction("buy", n)) for _, _, n in reqs
            )
            scale = min(1.0, cash / total_need) if total_need > 0 else 0.0
            for j, px, need in reqs:
                alloc = need * scale
                if alloc <= 0:
                    continue
                fill = px * (1.0 + slip)
                fee_rate = cost_model.side_cost_fraction("buy", alloc)
                gross = alloc
                fee = gross * fee_rate
                tot = gross + fee
                if tot > cash:
                    gross = cash / (1.0 + fee_rate)
                    fee = cash - gross
                    tot = cash
                holdings[j]["shares"] += gross / fill
                holdings[j]["total_invested"] += tot
                cash -= tot
                total_buy_notional += gross
                total_costs += fee

        openings = max_slots - len(holdings)
        if openings > 0 and prev_t >= 0:
            cands = np.flatnonzero(membership[prev_t] & entry_52wh[prev_t])
            if len(cands):
                held_set = set(holdings.keys())
                ranked = [int(j) for j in cands if int(j) not in held_set]
                ranked.sort(
                    key=lambda j: (
                        -(
                            float(tiebreak_score[prev_t, j])
                            if np.isfinite(tiebreak_score[prev_t, j])
                            else -1e9
                        ),
                        j,
                    )
                )
                chosen = ranked[:openings]
                fillable = [
                    j
                    for j in chosen
                    if np.isfinite(panel.open_[t, j]) and panel.open_[t, j] > 0
                ]
                if fillable:
                    held_val = sum(
                        pos["shares"] * pos["last_price"] for pos in holdings.values()
                    )
                    eq_now = cash + held_val
                    slot_budget = min(eq_now / max_slots, cash / len(chosen))
                    if slot_budget > 1.0:
                        for j in fillable:
                            px = float(panel.open_[t, j])
                            fill = px * (1.0 + slip)
                            fee_rate = cost_model.side_cost_fraction("buy", slot_budget)
                            gross = slot_budget / (1.0 + fee_rate)
                            fee = slot_budget - gross
                            cash -= slot_budget
                            total_buy_notional += gross
                            total_costs += fee
                            holdings[j] = {
                                "shares": gross / fill,
                                "entry_date": cal[t],
                                "entry_price": fill,
                                "total_invested": slot_budget,
                                "trim_proceeds": 0.0,
                                "last_price": px,
                                "missing_streak": 0,
                            }

        mkt_val = 0.0
        for j in list(holdings.keys()):
            pos = holdings[j]
            c = panel.close[t, j]
            if np.isfinite(c) and c > 0:
                pos["last_price"] = float(c)
                pos["missing_streak"] = 0
                mkt_val += pos["shares"] * pos["last_price"]
            else:
                pos["missing_streak"] += 1
                if pos["missing_streak"] >= missing_delist_sessions:
                    pending_sells.pop(j, None)
                    sell_pos(j, t, pos["last_price"], "delisted")
                else:
                    mkt_val += pos["shares"] * pos["last_price"]
        equity_vals[t - s_idx] = cash + mkt_val

    for j, pos in holdings.items():
        val = pos["shares"] * pos["last_price"]
        total_proceeds = pos["trim_proceeds"] + val
        invested = pos["total_invested"]
        ret_pct = (total_proceeds / invested - 1.0) if invested > 0 else 0.0
        trades.append(
            {
                "entity": panel.entities[j],
                "entry_date": str(pos["entry_date"].date()),
                "exit_date": str(cal[e_idx].date()),
                "entry_price": pos["entry_price"],
                "exit_price": pos["last_price"],
                "shares": pos["shares"],
                "pnl": total_proceeds - invested,
                "return_pct": ret_pct,
                "hold_days": int((cal[e_idx] - pos["entry_date"]).days),
                "exit_reason": "eod_mark",
                "closed": False,
            }
        )

    eq_series = pd.Series(equity_vals, index=cal[s_idx : e_idx + 1])
    metrics = compute_curve_metrics(
        eq_series,
        benchmark,
        trades,
        total_buy_notional,
        total_sell_notional,
        total_costs,
    )
    return metrics, eq_series, trades


def run_study(
    command: Literal["kushagra", "vs-m121", "curve200", "all"], out_dir: Path
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    u500 = load_universe_snapshots(UNIVERSE_DIR / "india_turnover_top500.csv.gz")
    u750 = load_universe_snapshots(UNIVERSE_DIR / "india_turnover_top750.csv.gz")
    n500 = load_universe_snapshots(UNIVERSE_DIR / "nifty500_pit_entity.csv.gz")
    static_n500 = load_static_nifty500()

    all_entities = set(static_n500)
    for snaps in (u500, u750, n500):
        for _, syms in snaps:
            all_entities |= syms

    panel = load_price_panel(all_entities)
    benchmarks = load_benchmarks(panel.calendar)
    gold = load_gold_series(panel.calendar)
    factors = {**compute_sharpe_factors(panel), **compute_m12_1_factors(panel)}
    chits = compute_circuit_hits(panel)
    adv20 = (
        pd.DataFrame(panel.dollar_volume, index=panel.calendar)
        .rolling(20, min_periods=5)
        .mean()
        .to_numpy()
    )

    masks = {
        "turnover500_pit": build_membership_mask(
            panel.calendar, panel.entity_to_idx, u500
        ),
        "turnover750_pit": build_membership_mask(
            panel.calendar, panel.entity_to_idx, u750
        ),
        "nifty500_pit": build_membership_mask(
            panel.calendar, panel.entity_to_idx, n500
        ),
        "nifty500_static": build_membership_mask(
            panel.calendar,
            panel.entity_to_idx,
            [(pd.Timestamp("2013-01-01"), static_n500)],
        ),
    }

    if command in ("kushagra", "all"):
        rows: list[dict[str, Any]] = []
        for ukey, st, en, ch_cap in (
            ("nifty500_pit", "2018-10-05", "2026-09-30", None),
            ("turnover500_pit", "2014-02-01", "2026-11-06", None),
            ("turnover500_pit", "2014-02-01", "2026-11-06", 3),
            ("turnover750_pit", "2014-02-01", "2026-11-06", None),
            ("turnover750_pit", "2014-02-01", "2026-11-06", 3),
            ("nifty500_static", "2018-10-05", "2026-09-30", None),
        ):
            for fkey in ("sharpe_1y", "sharpe_avg_12_9_6_3"):
                for n, m in (
                    (5, 50),
                    (10, 10),
                    (10, 50),
                    (15, 50),
                    (20, 20),
                    (20, 50),
                    (30, 50),
                ):
                    met, _, _ = run_rank_buffer_backtest(
                        panel=panel,
                        membership=masks[ukey],
                        scores=factors[fkey],
                        start_date=st,
                        end_date=en,
                        top_n=n,
                        worst_rank_m=m,
                        circuit_hits=chits if ch_cap is not None else None,
                        max_circuit_hits=ch_cap,
                        benchmark=benchmarks["NIFTY500"],
                    )
                    rows.append(
                        {
                            "universe": ukey,
                            "circuit_cap": ch_cap,
                            "factor": fkey,
                            "N": n,
                            "M": m,
                            **met,
                        }
                    )
        for slots in (10, 20, 50, 100):
            met, _, _ = run_gurjot_backtest(
                panel=panel,
                membership=masks["turnover750_pit"],
                tiebreak_score=adv20,
                start_date="2014-02-01",
                end_date="2026-11-06",
                max_slots=slots,
                benchmark=benchmarks["NIFTY500"],
            )
            rows.append(
                {
                    "universe": "turnover750_pit",
                    "factor": "gurjot_52wh_40wema",
                    "N": slots,
                    "M": 0,
                    **met,
                }
            )
        pd.DataFrame(
            [{k: v for k, v in r.items() if k != "yearly_returns"} for r in rows]
        ).to_csv(out_dir / "kushagra_summary.csv", index=False)

    if command in ("vs-m121", "all"):
        rows_vs: list[dict[str, Any]] = []
        eq_map: dict[str, pd.Series] = {}
        roll: dict[str, Any] = {}
        for scen, ukey, st, en, ch_cap in (
            ("nifty500_pit_8y", "nifty500_pit", "2018-10-05", "2026-09-30", None),
            ("turnover500_12.8y_cf3", "turnover500_pit", "2014-02-01", "2026-11-06", 3),
            ("turnover750_12.8y_cf3", "turnover750_pit", "2014-02-01", "2026-11-06", 3),
            ("turnover750_12.8y", "turnover750_pit", "2014-02-01", "2026-11-06", None),
        ):
            for n in (5, 10, 15, 20, 30):
                for sname, fkey, req_pos in (
                    ("momentum_12_1", "momentum_12_1", True),
                    ("momentum_12_1_riskadj", "momentum_12_1_riskadj", True),
                    ("momentum_12_1_trend", "momentum_12_1_trend", True),
                    ("kushagra_1y_sharpe", "sharpe_1y", False),
                    ("kushagra_avg_12_9_6_3", "sharpe_avg_12_9_6_3", False),
                ):
                    met, eq, _ = run_rank_buffer_backtest(
                        panel=panel,
                        membership=masks[ukey],
                        scores=factors[fkey],
                        start_date=st,
                        end_date=en,
                        top_n=n,
                        worst_rank_m=50,
                        require_positive_score=req_pos,
                        circuit_hits=chits if ch_cap is not None else None,
                        max_circuit_hits=ch_cap,
                        benchmark=benchmarks["NIFTY500"],
                    )
                    eq_map[f"{scen}__{sname}__n{n}"] = eq
                    rows_vs.append(
                        {"scenario": scen, "strategy": sname, "N": n, "M": 50, **met}
                    )
                base = eq_map[f"{scen}__momentum_12_1__n{n}"]
                for comp in (
                    "momentum_12_1_riskadj",
                    "kushagra_1y_sharpe",
                    "kushagra_avg_12_9_6_3",
                ):
                    roll[f"{scen}__n{n}__{comp}"] = rolling_3y_win_rate(
                        eq_map[f"{scen}__{comp}__n{n}"], base
                    )
        (out_dir / "vs_momentum_12_1.json").write_text(
            json.dumps({"rows": rows_vs, "rolling_3y": roll}, indent=2)
        )
        pd.DataFrame(
            [{k: v for k, v in r.items() if k != "yearly_returns"} for r in rows_vs]
        ).to_csv(out_dir / "vs_momentum_12_1.csv", index=False)

    if command in ("curve200", "all"):
        rows_c: list[dict[str, Any]] = []
        ew750 = compute_ew_universe_index(panel, masks["turnover750_pit"])
        n500_gate = build_curve_gate(benchmarks["NIFTY500"], panel.calendar, window=200)
        ew750_gate = build_curve_gate(ew750, panel.calendar, window=200)
        for block, ukey, sh_start, live_start, end_dt, ch_cap in (
            (
                "pit750_cf3_11.8y",
                "turnover750_pit",
                "2014-02-01",
                "2015-01-01",
                "2026-11-06",
                3,
            ),
            (
                "pit750_raw_11.8y",
                "turnover750_pit",
                "2014-02-01",
                "2015-01-01",
                "2026-11-06",
                None,
            ),
            (
                "nifty500_pit_7.2y",
                "nifty500_pit",
                "2018-10-05",
                "2019-08-01",
                "2026-09-30",
                None,
            ),
        ):
            for n in (5, 10, 15, 20, 30):
                for sname, fkey, req_pos in (
                    ("momentum_12_1", "momentum_12_1", True),
                    ("momentum_12_1_riskadj", "momentum_12_1_riskadj", True),
                    ("kushagra_1y_sharpe", "sharpe_1y", False),
                    ("kushagra_avg_12_9_6_3", "sharpe_avg_12_9_6_3", False),
                ):
                    _, shadow_eq, _ = run_rank_buffer_backtest(
                        panel=panel,
                        membership=masks[ukey],
                        scores=factors[fkey],
                        start_date=sh_start,
                        end_date=end_dt,
                        top_n=n,
                        worst_rank_m=50,
                        require_positive_score=req_pos,
                        circuit_hits=chits if ch_cap is not None else None,
                        max_circuit_hits=ch_cap,
                        benchmark=benchmarks["NIFTY500"],
                    )
                    c_gate = build_curve_gate(shadow_eq, panel.calendar, window=200)
                    overlays: list[
                        tuple[str, np.ndarray | None, GateFreq, DefensiveMode]
                    ] = [
                        ("no_overlay", None, "none", "cash"),
                        ("curve200_monthly_debt6", c_gate, "monthly", "debt6"),
                        ("curve200_weekly_debt6", c_gate, "weekly", "debt6"),
                        ("curve200_weekly_gold", c_gate, "weekly", "gold"),
                        ("curve200_daily_debt6", c_gate, "daily", "debt6"),
                        ("curve200_daily_gold", c_gate, "daily", "gold"),
                        (
                            "bench_n500_sma200_monthly_debt6",
                            n500_gate,
                            "monthly",
                            "debt6",
                        ),
                        (
                            "bench_ew750_sma200_monthly_debt6",
                            ew750_gate,
                            "monthly",
                            "debt6",
                        ),
                    ]
                    for ov_name, gsig, gfreq, dmode in overlays:
                        met, eq, _ = run_rank_buffer_backtest(
                            panel=panel,
                            membership=masks[ukey],
                            scores=factors[fkey],
                            start_date=live_start,
                            end_date=end_dt,
                            top_n=n,
                            worst_rank_m=50,
                            require_positive_score=req_pos,
                            circuit_hits=chits if ch_cap is not None else None,
                            max_circuit_hits=ch_cap,
                            gate_signal=gsig,
                            gate_freq=gfreq,
                            defensive_mode=dmode,
                            gold_series=gold if dmode == "gold" else None,
                            benchmark=benchmarks["NIFTY500"],
                        )
                        sh = split_half_stats(eq) if live_start == "2015-01-01" else {}
                        rows_c.append(
                            {
                                "block": block,
                                "strategy": sname,
                                "N": n,
                                "overlay": ov_name,
                                **met,
                                **sh,
                            }
                        )
        pd.DataFrame(
            [{k: v for k, v in r.items() if k != "yearly_returns"} for r in rows_c]
        ).to_csv(out_dir / "curve200_summary.csv", index=False)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        nargs="?",
        default="all",
        choices=("kushagra", "vs-m121", "curve200", "all"),
        help="Study section to run (default: all).",
    )
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args(argv)
    run_study(args.command, args.out_dir)


if __name__ == "__main__":
    main()
