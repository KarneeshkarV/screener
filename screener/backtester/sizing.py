from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from screener.indicators.frames import wilder_atr

if TYPE_CHECKING:
    from screener.backtester.models import BacktestConfig
    from screener.backtester.portfolio import Portfolio


@dataclass(frozen=True)
class SizingContext:
    equity: float
    base_budget: float
    stop_loss: float | None
    policy: BacktestConfig
    bars: pd.DataFrame
    signal_idx: int
    series_cache: dict[tuple[str, int], np.ndarray] | None = None


SizerFunc = Callable[[SizingContext], float]


def _cached_series(
    ctx: SizingContext, kind: str, window: int, build: Callable[[], pd.Series]
) -> np.ndarray:
    if ctx.series_cache is None:
        return build().to_numpy(dtype=float)
    key = (kind, window)
    cached = ctx.series_cache.get(key)
    if cached is None:
        cached = build().to_numpy(dtype=float)
        ctx.series_cache[key] = cached
    return cached


_SIZERS: dict[str, SizerFunc] = {}


def sizer(name: str) -> Callable[[SizerFunc], SizerFunc]:

    def decorate(func: SizerFunc) -> SizerFunc:
        if name in _SIZERS:
            raise ValueError(f"sizing rule already registered: {name}")
        _SIZERS[name] = func
        return func

    return decorate


def available_sizing_rules() -> tuple[str, ...]:
    rest = sorted(n for n in _SIZERS if n != "equal_slot")
    return ("equal_slot", *rest)


@sizer("equal_slot")
def _equal_slot(ctx: SizingContext) -> float:
    return ctx.base_budget


@sizer("reinvested_equal_slot")
def _reinvested_equal_slot(ctx: SizingContext) -> float:
    return ctx.equity / max(ctx.policy.top, 1)


@sizer("fixed_fraction")
def _fixed_fraction(ctx: SizingContext) -> float:
    return ctx.equity * ctx.policy.sizing_position_pct


@sizer("fixed_risk")
def _fixed_risk(ctx: SizingContext) -> float:
    if not ctx.stop_loss or ctx.stop_loss <= 0:
        raise ValueError("sizing rule 'fixed_risk' requires a positive stop_loss")
    return ctx.equity * ctx.policy.sizing_risk_pct / ctx.stop_loss


@sizer("atr_risk")
def _atr_risk(ctx: SizingContext) -> float:
    policy = ctx.policy
    bars = ctx.bars
    window = policy.sizing_atr_window
    atr = _cached_series(
        ctx,
        "atr",
        window,
        lambda: wilder_atr(
            bars["high"],
            bars["low"],
            bars["close"],
            window,
            min_periods=window,
        ),
    )
    atr_value = float(atr[ctx.signal_idx])
    close = float(bars["close"].iloc[ctx.signal_idx])
    if not math.isfinite(atr_value) or atr_value <= 0 or close <= 0:
        return math.nan
    stop_fraction = policy.sizing_atr_multiple * atr_value / close
    return ctx.equity * policy.sizing_risk_pct / stop_fraction


@sizer("inverse_vol")
def _inverse_vol(ctx: SizingContext) -> float:
    policy = ctx.policy
    window = policy.sizing_vol_window
    vol = _cached_series(
        ctx,
        "inverse_vol",
        window,
        lambda: (
            ctx.bars["close"].pct_change().rolling(window, min_periods=window).std()
        ),
    )
    vol_value = float(vol[ctx.signal_idx])
    if not math.isfinite(vol_value) or vol_value <= 0:
        return math.nan
    return ctx.equity * policy.sizing_risk_pct / vol_value


def entry_budget_for(
    cfg: BacktestConfig,
    portfolio: Portfolio,
    bars: pd.DataFrame,
    signal_idx: int,
    *,
    current_equity: float | None = None,
    free_slots: int = 1,
    series_cache: dict[tuple[str, int], np.ndarray] | None = None,
    warnings: list[str] | None = None,
    ticker: str | None = None,
) -> float:
    base = portfolio.entry_budget()
    rule = cfg.sizing_rule
    if rule == "equal_slot":
        return base
    func = _SIZERS.get(rule)
    if func is None:
        raise ValueError(
            f"unknown sizing rule {rule!r}; expected one of "
            f"{', '.join(available_sizing_rules())}"
        )
    compounds_slots = rule == "reinvested_equal_slot"
    if compounds_slots and current_equity is not None:
        sizing_equity = float(current_equity)
    elif portfolio.compounding:
        realized = portfolio.realized_equity()
        if current_equity is not None and math.isfinite(float(current_equity)):
            sizing_equity = max(min(realized, float(current_equity)), 0.0)
        else:
            sizing_equity = max(realized, 0.0)
    else:
        sizing_equity = portfolio.initial_capital
    ctx = SizingContext(
        equity=sizing_equity,
        base_budget=base,
        stop_loss=cfg.stop_loss,
        policy=cfg,
        bars=bars,
        signal_idx=signal_idx,
        series_cache=series_cache,
    )
    raw = func(ctx)
    if not math.isfinite(raw):
        if warnings is not None:
            prefix = f"{ticker}: " if ticker else ""
            msg = (
                f"{prefix}entry skipped: sizing rule {rule!r} has missing or "
                "non-positive risk input"
            )
            if msg not in warnings:
                warnings.append(msg)
        return 0.0
    if compounds_slots:
        ceiling = max(portfolio.cash(), 0.0) / max(int(free_slots), 1)
    else:
        position_cap = (
            sizing_equity * cfg.max_position_pct
            if cfg.max_position_pct is not None
            else sizing_equity
        )
        ceiling = min(max(position_cap, 0.0), max(portfolio.cash(), 0.0))
    return min(max(raw, 0.0), ceiling)


def marked_portfolio_equity(
    portfolio: Portfolio,
    bars_by_ticker: dict[str, pd.DataFrame],
    as_of: pd.Timestamp,
    *,
    inclusive: bool = True,
) -> float:
    marks: dict[str, float] = {}
    for ticker in portfolio.open_tickers():
        bars = bars_by_ticker.get(ticker)
        if bars is None or bars.empty or "close" not in bars.columns:
            continue
        pos = int(bars.index.searchsorted(as_of, side="right" if inclusive else "left"))
        if pos > 0:
            marks[ticker] = float(bars["close"].iloc[pos - 1])
    return portfolio.marked_equity(marks, as_of=as_of)


def entry_opens_no_shares(entry_budget: float, entry_shares: float | None) -> bool:
    if entry_shares is not None:
        return float(entry_shares) <= 0.0
    return float(entry_budget) <= 0.0


def sizing_allows_slot_growth(sizing_rule: str) -> bool:
    return sizing_rule == "reinvested_equal_slot"


def sizing_needs_marked_equity(sizing_rule: str, compounding: bool = True) -> bool:
    return sizing_rule == "reinvested_equal_slot" or (
        sizing_rule != "equal_slot" and compounding
    )


__all__ = [
    "SizingContext",
    "entry_opens_no_shares",
    "available_sizing_rules",
    "entry_budget_for",
    "marked_portfolio_equity",
    "sizer",
    "sizing_allows_slot_growth",
    "sizing_needs_marked_equity",
]
