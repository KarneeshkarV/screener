"""Calm-half momentum for India, adapted from van Vliet and Blitz (SSRN 4163613)."""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
import pandas as pd

from screener.factors.recipes import MOMENTUM_LOOKBACK, MOMENTUM_SKIP
from screener.strategies.spec import (
    DEFAULT_STRATEGY_PROFILE,
    PrepareCtx,
    register_expression_strategy,
)
from screener.tradeable import MIN_TRADEABLE_PRICE

VOL_WINDOW = 756
VOL_MIN_BARS = 252
CALM_SHARE = 0.5
SEASONED_SESSIONS = MOMENTUM_LOOKBACK + 1
SEASONED_SHARE = 0.9
SEASONED_START_GAP = 5
SEASONED_MIN_BARS = math.ceil(SEASONED_SHARE * SEASONED_SESSIONS)
YIELD_WINDOW = 252
YIELD_DECIMALS = 9
CALMER_FIRST_TIE_BREAK = 1e-6


def by_session(live: dict[str, pd.DataFrame], column: str) -> pd.DataFrame:
    return pd.DataFrame(
        {
            tv: bars[column]
            if column in bars.columns
            else pd.Series(np.nan, index=bars.index)
            for tv, bars in live.items()
        },
        dtype=float,
    )


def printed_closes(live: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Closes on the shared sessions, NaN where a name did not trade.

    A bar without volume repeats an old close, so it is not a print.
    """
    close = by_session(live, "close")
    return close.where(
        (close >= MIN_TRADEABLE_PRICE) & (by_session(live, "volume") > 0)
    )


def log_volatility(
    close: pd.DataFrame, window: int, *, min_periods: int
) -> pd.DataFrame:
    log_close = pd.DataFrame(np.log(close), index=close.index, columns=close.columns)
    return log_close.diff().rolling(window, min_periods=min_periods).std()


def skip_month_momentum(close: pd.DataFrame, lookback: int) -> pd.DataFrame:
    return close.shift(MOMENTUM_SKIP) / close.shift(lookback) - 1


def seasoned(close: pd.DataFrame) -> pd.DataFrame:
    printed = close.notna()
    share = printed.astype(float).rolling(SEASONED_SESSIONS).mean()
    first = close.ffill(limit=SEASONED_START_GAP).shift(SEASONED_SESSIONS - 1)
    return printed & (share >= SEASONED_SHARE) & first.notna()


def dividend_payments(
    live: dict[str, pd.DataFrame], close: pd.DataFrame
) -> pd.DataFrame:
    dividend = by_session(live, "dividend")
    volume = by_session(live, "volume")
    split_close = by_session(live, "dollar_volume") / volume.where(volume > 0)
    split_close = split_close.where((split_close > 0) & np.isfinite(split_close))
    scale = (close / split_close).ffill().shift(1)
    paid = (dividend * scale).where(dividend != 0, 0.0)
    return paid.where(by_session(live, "close").notna(), 0.0)


def trailing_dividend_yield(paid: pd.DataFrame, close: pd.DataFrame) -> pd.DataFrame:
    total = paid.fillna(0.0).rolling(YIELD_WINDOW, min_periods=1).sum()
    unknown = paid.isna().astype(float).rolling(YIELD_WINDOW, min_periods=1).max()
    return (total / close).round(YIELD_DECIMALS).where(unknown == 0)


def calm_half_volatility_rank(volatility: pd.DataFrame) -> pd.DataFrame:
    rank = volatility.rank(axis=1, method="first", pct=True)
    return rank.where(rank <= CALM_SHARE)


def _warn_unknown_dividends(ctx: PrepareCtx, blocked: pd.DataFrame) -> None:
    names = sorted(blocked.columns[blocked.any()])
    if names:
        ctx.warnings.append(
            f"calm_momentum_dividend: {len(names)} of {blocked.shape[1]} symbols are "
            "left out on some days because a dividend of the year before is unknown: "
            f"{', '.join(names[:5])}"
        )


def _prepare(
    with_dividends: bool,
) -> Callable[[PrepareCtx], dict[str, pd.DataFrame]]:
    def prepare(ctx: PrepareCtx) -> dict[str, pd.DataFrame]:
        out = dict(ctx.bars_by_tv)
        live = {
            tv: bars for tv, bars in out.items() if bars is not None and not bars.empty
        }
        if not live:
            return out
        close = printed_closes(live)
        momentum = skip_month_momentum(close, MOMENTUM_LOOKBACK)
        volatility = log_volatility(close, VOL_WINDOW, min_periods=VOL_MIN_BARS)
        eligible = ctx.mask_reference_universe(
            volatility.where(seasoned(close) & momentum.notna())
        )
        dividend_yield = None
        if with_dividends:
            dividend_yield = trailing_dividend_yield(
                dividend_payments(live, close), close
            )
            unknown = dividend_yield.isna()
            _warn_unknown_dividends(ctx, eligible.notna() & unknown)
            eligible = eligible.mask(unknown)
        calm = calm_half_volatility_rank(eligible)
        score = momentum.where(calm.notna())
        if dividend_yield is not None:
            yield_rank = dividend_yield.where(calm.notna()).rank(axis=1, pct=True)
            blended = (score.rank(axis=1, pct=True) + yield_rank) / 2
            score = blended - CALMER_FIRST_TIE_BREAK * calm
        for tv, bars in live.items():
            frame = bars.copy()
            frame["mom_12_1"] = momentum[tv].reindex(frame.index)
            frame["calm_half"] = calm[tv].notna().astype(float).reindex(frame.index)
            frame["rank_score"] = score[tv].reindex(frame.index)
            out[tv] = frame
        return out

    return prepare


for _name, _with_dividends in (
    ("calm_momentum", False),
    ("calm_momentum_dividend", True),
):
    register_expression_strategy(
        _name,
        entry="calm_half > 0",
        exit=None,
        prepare_bars=_prepare(_with_dividends),
        required_lookback=lambda: MOMENTUM_LOOKBACK,
        history_bars=VOL_WINDOW + 1,
        profile=DEFAULT_STRATEGY_PROFILE,
    )
