from __future__ import annotations

import math
from typing import Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field

from screener.backtester.costs import bps_fraction

Side = Literal["buy", "sell"]


@runtime_checkable
class SlippageModel(Protocol):
    def adverse_fraction(
        self,
        side: Side,
        shares: float,
        adv: float,
        sigma_daily: float,
        half_spread: float = 0.0,
    ) -> float: ...


def needs_liquidity_inputs(model: SlippageModel) -> bool:
    if isinstance(model, (FixedBpsSlippage, HalfSpreadSlippage)):
        return False
    if isinstance(model, VolumeImpactSlippage):
        return True
    if isinstance(model, CompositeSlippage):
        return any(needs_liquidity_inputs(component) for component in model.models)
    return True


def apply_slippage(
    model: SlippageModel,
    reference_price: float,
    side: Side,
    shares: float = 0.0,
    adv: float = 0.0,
    sigma_daily: float = 0.0,
    half_spread: float = 0.0,
) -> float:
    frac = float(
        model.adverse_fraction(side, shares, adv, sigma_daily, half_spread=half_spread)
    )
    frac = max(frac, 0.0)
    if side == "buy":
        return reference_price * (1.0 + frac)
    return reference_price * (1.0 - min(frac, 1.0))


def fixed_bps_fill(reference_price: float, side: Side, bps: float) -> float:
    return apply_slippage(FixedBpsSlippage(bps=bps), reference_price, side)


def fixed_bps_round_trip(
    entry_reference: float,
    exit_reference: float,
    slippage_bps: float,
) -> tuple[float, float]:
    return (
        fixed_bps_fill(entry_reference, "buy", slippage_bps),
        fixed_bps_fill(exit_reference, "sell", slippage_bps),
    )


class FixedBpsSlippage(BaseModel):
    model_config = ConfigDict(frozen=True)

    bps: float = 0.0

    def adverse_fraction(
        self,
        side: Side,
        shares: float,
        adv: float,
        sigma_daily: float,
        half_spread: float = 0.0,
    ) -> float:
        return bps_fraction(self.bps)


class HalfSpreadSlippage(FixedBpsSlippage):
    model_config = ConfigDict(frozen=True)

    half_spread_bps: float = 0.0

    def adverse_fraction(
        self,
        side: Side,
        shares: float,
        adv: float,
        sigma_daily: float,
        half_spread: float = 0.0,
    ) -> float:
        return bps_fraction(self.half_spread_bps)


class EstimatedHalfSpreadSlippage(BaseModel):
    model_config = ConfigDict(frozen=True)

    def adverse_fraction(
        self,
        side: Side,
        shares: float,
        adv: float,
        sigma_daily: float,
        half_spread: float = 0.0,
    ) -> float:
        if half_spread <= 0.0 or not math.isfinite(half_spread):
            return 0.0
        return float(half_spread)


class VolumeImpactSlippage(BaseModel):
    model_config = ConfigDict(frozen=True)

    k: float = 0.1

    def adverse_fraction(
        self,
        side: Side,
        shares: float,
        adv: float,
        sigma_daily: float,
        half_spread: float = 0.0,
    ) -> float:
        if self.k <= 0.0 or shares <= 0.0 or sigma_daily <= 0.0:
            return 0.0
        if not math.isfinite(shares) or not math.isfinite(sigma_daily):
            return 0.0
        if adv <= 0.0 or not math.isfinite(adv):
            return min(1.0, self.k * sigma_daily * math.sqrt(shares))
        return self.k * sigma_daily * math.sqrt(shares / adv)


class CompositeSlippage(BaseModel):
    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    models: tuple[SlippageModel, ...] = Field(default_factory=tuple)

    def adverse_fraction(
        self,
        side: Side,
        shares: float,
        adv: float,
        sigma_daily: float,
        half_spread: float = 0.0,
    ) -> float:
        total = 0.0
        for m in self.models:
            total += float(
                m.adverse_fraction(
                    side, shares, adv, sigma_daily, half_spread=half_spread
                )
            )
        return total
