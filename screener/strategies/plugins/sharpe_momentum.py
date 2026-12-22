"""Sharpe-ranked momentum and the 52-week-high / 40-week-EMA breakout for India."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

from screener.strategies.plugins import momentum_12_1  # noqa: F401
from screener.strategies.plugins.india_momentum import CIRCUIT_MAX_DAYS, circuit_hits
from screener.strategies.spec import (
    DEFAULT_STRATEGY_PROFILE,
    ExpressionStrategySpec,
    PrepareCtx,
    register_expression_strategy,
    registry,
)
from screener.tradeable import tradeable_span

YEAR = 252
SHARPE_WINDOWS: dict[str, tuple[int, ...]] = {
    "sharpe_1y": (252,),
    "sharpe_avg_12_9_6_3": (252, 189, 126, 63),
}
CIRCUIT_SUFFIX = "_cf3"
CIRCUIT_BASES = (*SHARPE_WINDOWS, "momentum_12_1", "momentum_12_1_riskadj")
BREAKOUT = "high_52w_ema_40w"
EMA_WEEKS = 40
MIN_DAILY_VOL = 1e-8

PrepareFn = Callable[[PrepareCtx], dict[str, pd.DataFrame]]


def mean_sharpe(
    close: pd.Series, volume: pd.Series | None, windows: tuple[int, ...]
) -> pd.Series:
    """Average the annualized Sharpe ratios of daily returns over `windows`."""
    close = close.astype(float)
    returns = close.pct_change(fill_method=None)
    ratios = []
    for window in windows:
        rolling = returns.rolling(window, min_periods=window)
        vol = rolling.std()
        ratios.append(rolling.mean() / vol.where(vol > MIN_DAILY_VOL))
    score: pd.Series = sum(ratios[1:], ratios[0]) / len(ratios) * np.sqrt(YEAR)
    return score.where(tradeable_span(close, volume, window=max(windows)))


def below_weekly_ema(close: pd.Series, weeks: int = EMA_WEEKS) -> pd.Series:
    """1 while the last completed week closed below its EMA, else 0.

    A week counts as completed only when a later week has a bar, so no bar uses
    a close that was unknown on that day.
    """
    week = pd.DatetimeIndex(close.index).to_period("W-FRI")
    weekly = close.astype(float).groupby(week).last()
    ema = weekly.ewm(span=weeks, adjust=False, min_periods=weeks).mean()
    below = (weekly < ema).astype(float).shift(1, fill_value=0.0)
    return pd.Series(below.reindex(week).to_numpy(), index=close.index)


def _per_ticker(add: Callable[[pd.DataFrame], None]) -> PrepareFn:
    def prepare(ctx: PrepareCtx) -> dict[str, pd.DataFrame]:
        out: dict[str, pd.DataFrame] = {}
        for ticker, bars in ctx.bars_by_tv.items():
            if bars is not None and not bars.empty:
                bars = bars.copy()
                add(bars)
            out[ticker] = bars
        return out

    return prepare


def _sharpe_columns(windows: tuple[int, ...]) -> Callable[[pd.DataFrame], None]:
    def add(bars: pd.DataFrame) -> None:
        bars["rank_score"] = mean_sharpe(bars["close"], bars.get("volume"), windows)
        bars["sharpe_momentum"] = bars["rank_score"]

    return add


def _breakout_columns(bars: pd.DataFrame) -> None:
    close = bars["close"].astype(float)
    bars["high_close_52w"] = close.rolling(YEAR, min_periods=YEAR).max()
    bars["below_ema_40w"] = below_weekly_ema(close)
    bars["rank_score"] = (close * bars["volume"]).rolling(20, min_periods=20).mean()


def _with_circuit_hits(prepare: PrepareFn) -> PrepareFn:
    def wrapped(ctx: PrepareCtx) -> dict[str, pd.DataFrame]:
        out = prepare(ctx)
        for bars in out.values():
            if bars is not None and not bars.empty:
                bars["circuit_hits"] = circuit_hits(bars)
        return out

    return wrapped


for _name, _windows in SHARPE_WINDOWS.items():
    register_expression_strategy(
        _name,
        entry="sharpe_momentum > -1000",
        exit=None,
        prepare_bars=_per_ticker(_sharpe_columns(_windows)),
        required_lookback=lambda: YEAR + 8,
        profile=DEFAULT_STRATEGY_PROFILE,
    )

for _name in CIRCUIT_BASES:
    _base = registry.get(_name)
    assert isinstance(_base, ExpressionStrategySpec) and _base.prepare_bars is not None
    register_expression_strategy(
        f"{_name}{CIRCUIT_SUFFIX}",
        entry=f"{_base.entry} and circuit_hits <= {CIRCUIT_MAX_DAYS}",
        exit=_base.exit,
        prepare_bars=_with_circuit_hits(_base.prepare_bars),
        required_lookback=_base.required_lookback,
        profile=_base.profile,
    )

register_expression_strategy(
    BREAKOUT,
    entry="close >= high_close_52w and below_ema_40w < 1",
    exit="below_ema_40w > 0",
    prepare_bars=_per_ticker(_breakout_columns),
    required_lookback=lambda: YEAR + 8,
    profile=DEFAULT_STRATEGY_PROFILE,
)
