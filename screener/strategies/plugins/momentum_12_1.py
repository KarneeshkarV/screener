from __future__ import annotations

import pandas as pd

from screener.factors import entry_gate_expression, get_price_score
from screener.factors.recipes import MOMENTUM_LOOKBACK, MOMENTUM_SKIP
from screener.factors.recipes import momentum_12_1 as _momentum_12_1
from screener.strategies.factor_adapter import (
    make_rank_score_lookback,
    make_rank_score_prepare,
)
from screener.strategies.plugins.low_volatility import realized_volatility
from screener.strategies.spec import (
    DEFAULT_STRATEGY_PROFILE,
    PrepareCtx,
    register_expression_strategy,
)

_MOMENTUM_SCORE = get_price_score("momentum_12_1")

_LOOKBACK = MOMENTUM_LOOKBACK
_SKIP = MOMENTUM_SKIP
_TREND_SMA = 200
_SHORT_TREND_EMA = 10

ENTRY_PURE = entry_gate_expression(_MOMENTUM_SCORE)
ENTRY_TREND = f"{ENTRY_PURE} and close > sma(close, {_TREND_SMA})"
ENTRY_EMA10 = f"{ENTRY_PURE} and close > ema(close, {_SHORT_TREND_EMA})"
ENTRY_RISKADJ = f"{ENTRY_PURE} and vol_252 > 0"


def momentum_12_1_score(close: pd.Series, volume: pd.Series | None = None) -> pd.Series:
    return _momentum_12_1(close, volume, lookback=_LOOKBACK, skip=_SKIP)


def risk_adjusted_momentum(
    close: pd.Series, volume: pd.Series | None = None
) -> tuple[pd.Series, pd.Series, pd.Series]:
    mom = momentum_12_1_score(close, volume)
    vol = realized_volatility(close, volume=volume)
    score = mom / vol
    score = score.where(vol > 0)
    return mom, vol, score


_prepare_momentum = make_rank_score_prepare(_MOMENTUM_SCORE)


def _prepare_riskadj(ctx: PrepareCtx) -> dict[str, pd.DataFrame]:
    out: dict[str, pd.DataFrame] = {}
    for tv, bars in ctx.bars_by_tv.items():
        if bars is None or bars.empty:
            out[tv] = bars
            continue
        frame = bars.copy()
        mom, vol, score = risk_adjusted_momentum(
            frame["close"], frame["volume"] if "volume" in frame.columns else None
        )
        frame["mom_12_1"] = mom
        frame["vol_252"] = vol
        frame["rank_score"] = score
        out[tv] = frame
    return out


_momentum_lookback = make_rank_score_lookback(_MOMENTUM_SCORE)


def _riskadj_lookback() -> int:
    return _LOOKBACK + 1


register_expression_strategy(
    "momentum_12_1",
    entry=ENTRY_PURE,
    exit=None,
    prepare_bars=_prepare_momentum,
    required_lookback=_momentum_lookback,
    profile=DEFAULT_STRATEGY_PROFILE,
)

register_expression_strategy(
    "momentum_12_1_trend",
    entry=ENTRY_TREND,
    exit=None,
    prepare_bars=_prepare_momentum,
    required_lookback=_momentum_lookback,
    profile=DEFAULT_STRATEGY_PROFILE,
)

register_expression_strategy(
    "momentum_12_1_ema10",
    entry=ENTRY_EMA10,
    exit=None,
    prepare_bars=_prepare_momentum,
    required_lookback=_momentum_lookback,
    profile=DEFAULT_STRATEGY_PROFILE,
)

register_expression_strategy(
    "momentum_12_1_riskadj",
    entry=ENTRY_RISKADJ,
    exit=None,
    prepare_bars=_prepare_riskadj,
    required_lookback=_riskadj_lookback,
    profile=DEFAULT_STRATEGY_PROFILE,
)
