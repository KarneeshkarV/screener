from __future__ import annotations

from typing import Literal

Direction = Literal[
    "BUYING", "SELLING", "CHURN", "REVERSAL", "QUIET_ACCUMULATION", "BUILDUP"
]
Strength = Literal["MODERATE", "HIGH", "EXTREME"]

STRENGTH_RANK: dict[str, int] = {"MODERATE": 1, "HIGH": 2, "EXTREME": 3}


def classify_direction(
    open_px: float,
    high: float,
    low: float,
    close: float,
    prev_close: float,
) -> Direction:
    rng = max(high - low, 1e-9)
    if prev_close > 0:
        gap = (open_px - prev_close) / prev_close
        change = (close - prev_close) / prev_close
        if abs(gap) > 0.02 and (gap * change) < 0:
            return "REVERSAL"
        if abs(change) < 0.01:
            return "CHURN"
    upper_third = low + rng * (2.0 / 3.0)
    lower_third = low + rng * (1.0 / 3.0)
    if close > open_px and close >= upper_third:
        return "BUYING"
    if close < open_px and close <= lower_third:
        return "SELLING"
    return "CHURN"


def classify_strength(rvol: float, z: float) -> Strength:
    if rvol >= 5.0 or z >= 3.5:
        return "EXTREME"
    if rvol >= 3.0 or z >= 2.5:
        return "HIGH"
    return "MODERATE"
