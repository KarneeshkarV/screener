from __future__ import annotations

import logging
import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SignalResult:
    ticker: str
    earnings_date: pd.Timestamp
    strategy: str
    score: float
    passed: bool
    details: dict


def price_momentum(
    ticker: str,
    earnings_date: pd.Timestamp,
    bars: pd.DataFrame,
    threshold: float = 0.5,
    as_of_date: pd.Timestamp | None = None,
) -> SignalResult:
    if bars is None or bars.empty or len(bars) < 21:
        return SignalResult(
            ticker,
            earnings_date,
            "price_momentum",
            0.0,
            False,
            {"reason": "insufficient_data"},
        )

    signal_date = pd.Timestamp(as_of_date if as_of_date is not None else earnings_date)
    signal_bars = bars[bars.index <= signal_date]
    if len(signal_bars) < 21:
        return SignalResult(
            ticker,
            earnings_date,
            "price_momentum",
            0.0,
            False,
            {"reason": "insufficient_data"},
        )

    close = signal_bars["close"].astype(float)
    ret_5d = (close.iloc[-1] / close.iloc[-6]) - 1.0 if len(close) >= 6 else 0.0
    ret_20d = (close.iloc[-1] / close.iloc[-21]) - 1.0 if len(close) >= 21 else 0.0

    score_short = 1.0 if ret_5d > 0 else 0.0
    score_long = 1.0 if ret_20d > 0 else 0.0
    score = (score_short + score_long) / 2.0
    passed = bool(score >= threshold)

    return SignalResult(
        ticker=ticker,
        earnings_date=earnings_date,
        strategy="price_momentum",
        score=round(score, 4),
        passed=passed,
        details={
            "signal_date": signal_bars.index[-1].date().isoformat(),
            "ret_5d": round(ret_5d, 6),
            "ret_20d": round(ret_20d, 6),
        },
    )


def volume_surge(
    ticker: str,
    earnings_date: pd.Timestamp,
    bars: pd.DataFrame,
    threshold: float = 0.5,
    surge_factor: float = 1.5,
    as_of_date: pd.Timestamp | None = None,
) -> SignalResult:
    if bars is None or bars.empty or len(bars) < 21:
        return SignalResult(
            ticker,
            earnings_date,
            "volume_surge",
            0.0,
            False,
            {"reason": "insufficient_data"},
        )

    signal_date = pd.Timestamp(as_of_date if as_of_date is not None else earnings_date)
    signal_bars = bars[bars.index <= signal_date]
    if len(signal_bars) < 21:
        return SignalResult(
            ticker,
            earnings_date,
            "volume_surge",
            0.0,
            False,
            {"reason": "insufficient_data"},
        )

    vol = signal_bars["volume"].astype(float)
    avg_20d = float(vol.iloc[-21:-1].mean())
    if avg_20d <= 0:
        return SignalResult(
            ticker,
            earnings_date,
            "volume_surge",
            0.0,
            False,
            {"reason": "zero_avg_volume"},
        )

    recent_vols = vol.iloc[-2:] if len(vol) >= 2 else vol.iloc[-1:]
    max_recent = float(recent_vols.max())
    ratio = max_recent / avg_20d

    if ratio >= surge_factor:
        score = float(min(ratio / surge_factor, 1.0))
    else:
        score = float(max(0.0, ratio / surge_factor) * 0.5)

    passed = bool(score >= threshold)
    return SignalResult(
        ticker=ticker,
        earnings_date=earnings_date,
        strategy="volume_surge",
        score=round(score, 4),
        passed=passed,
        details={
            "signal_date": signal_bars.index[-1].date().isoformat(),
            "volume_ratio": round(ratio, 4),
            "avg_20d_volume": round(avg_20d, 2),
        },
    )


def analyst_sentiment(
    ticker: str,
    earnings_date: pd.Timestamp,
    sentiment_data: dict | None,
    threshold: float = 0.5,
) -> SignalResult:
    if sentiment_data is None:
        return SignalResult(
            ticker,
            earnings_date,
            "analyst_sentiment",
            0.0,
            False,
            {"reason": "no_data"},
        )

    net = sentiment_data["net"]
    score = 1.0 / (1.0 + np.exp(-net * 0.3))
    passed = score >= threshold

    return SignalResult(
        ticker=ticker,
        earnings_date=earnings_date,
        strategy="analyst_sentiment",
        score=round(score, 4),
        passed=passed,
        details={
            "upgrades": sentiment_data["upgrades"],
            "downgrades": sentiment_data["downgrades"],
            "net": net,
        },
    )


def iv_sentiment(
    ticker: str,
    earnings_date: pd.Timestamp,
    iv_data: dict | None,
    threshold: float = 0.5,
) -> SignalResult:
    if iv_data is None:
        return SignalResult(
            ticker,
            earnings_date,
            "iv_sentiment",
            0.5,
            threshold <= 0.5,
            {"reason": "no_options_data"},
        )

    raw_pc = iv_data.get("pc_ratio")
    try:
        pc_ratio = float(raw_pc) if raw_pc is not None else float("nan")
    except (TypeError, ValueError):
        pc_ratio = float("nan")
    if not math.isfinite(pc_ratio):
        pc_ratio = 1.0

    raw_median_iv = iv_data.get("median_iv")
    try:
        median_iv = float(raw_median_iv) if raw_median_iv is not None else float("nan")
    except (TypeError, ValueError):
        median_iv = float("nan")
    if not math.isfinite(median_iv):
        median_iv = float("nan")

    if pc_ratio < 0.7:
        pc_score = 1.0
    elif pc_ratio < 1.0:
        pc_score = 1.0 - (pc_ratio - 0.7) / 0.3 * 0.5
    else:
        pc_score = max(0.0, 0.5 - (pc_ratio - 1.0) * 0.5)

    if not np.isnan(median_iv):
        if median_iv < 20:
            iv_score = 0.3
        elif median_iv < 50:
            iv_score = 0.3 + (median_iv - 20) / 30 * 0.4
        else:
            iv_score = min(0.7 + (median_iv - 50) / 50 * 0.3, 1.0)
    else:
        iv_score = 0.35

    score = pc_score * 0.7 + iv_score * 0.3
    passed = score >= threshold

    return SignalResult(
        ticker=ticker,
        earnings_date=earnings_date,
        strategy="iv_sentiment",
        score=round(score, 4),
        passed=passed,
        details={
            "pc_ratio": round(pc_ratio, 4),
            "median_iv_pct": round(median_iv, 2) if not np.isnan(median_iv) else None,
        },
    )


STRATEGY_WEIGHTS = {
    "price_momentum": 0.30,
    "volume_surge": 0.25,
    "analyst_sentiment": 0.25,
    "iv_sentiment": 0.20,
}


def combined_score(
    scores: dict[str, float],
    weights: dict[str, float] | None = None,
) -> float:
    w = weights or STRATEGY_WEIGHTS
    total_weight = 0.0
    weighted_sum = 0.0
    for strat, score in scores.items():
        if strat not in w:
            continue
        if score == 0.5 and strat == "iv_sentiment":
            continue
        total_weight += w[strat]
        weighted_sum += w[strat] * score
    if total_weight == 0:
        return 0.0
    return round(weighted_sum / total_weight, 4)


STRATEGY_FUNCS = {
    "price_momentum": price_momentum,
    "volume_surge": volume_surge,
    "analyst_sentiment": analyst_sentiment,
    "iv_sentiment": iv_sentiment,
}
