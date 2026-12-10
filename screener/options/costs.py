from __future__ import annotations

from typing import Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field

OptionAction = Literal["buy", "sell"]
OptionCostModelName = Literal["flat", "india_options"]


@runtime_checkable
class OptionCostModel(Protocol):
    def leg_cost_breakdown(
        self,
        *,
        action: OptionAction,
        premium_notional: float,
        at_expiry: bool = False,
        is_long_holder: bool = True,
        intrinsic_notional: float | None = None,
    ) -> dict[str, float]: ...

    def leg_cost(
        self,
        *,
        action: OptionAction,
        premium_notional: float,
        at_expiry: bool = False,
        is_long_holder: bool = True,
        intrinsic_notional: float | None = None,
    ) -> float: ...


class FlatOptionCosts(BaseModel):
    model_config = ConfigDict(frozen=True)

    commission_per_order: float = Field(default=0.0, ge=0.0)

    def leg_cost_breakdown(
        self,
        *,
        action: OptionAction,
        premium_notional: float,
        at_expiry: bool = False,
        is_long_holder: bool = True,
        intrinsic_notional: float | None = None,
    ) -> dict[str, float]:
        del action, is_long_holder
        notional = abs(float(premium_notional))
        intrinsic = (
            abs(float(intrinsic_notional))
            if intrinsic_notional is not None
            else notional
        )
        if at_expiry and intrinsic <= 0.0:
            return {"commission": 0.0}
        return {"commission": float(self.commission_per_order)}

    def leg_cost(
        self,
        *,
        action: OptionAction,
        premium_notional: float,
        at_expiry: bool = False,
        is_long_holder: bool = True,
        intrinsic_notional: float | None = None,
    ) -> float:
        return sum(
            self.leg_cost_breakdown(
                action=action,
                premium_notional=premium_notional,
                at_expiry=at_expiry,
                is_long_holder=is_long_holder,
                intrinsic_notional=intrinsic_notional,
            ).values()
        )


class IndiaOptionCosts(BaseModel):
    model_config = ConfigDict(frozen=True)

    brokerage_per_order: float = Field(default=0.0, ge=0.0)
    sell_stt_rate: float = Field(default=0.001, ge=0.0)
    exercise_stt_rate: float = Field(default=0.00125, ge=0.0)
    exchange_txn_rate: float = Field(default=0.0003503, ge=0.0)
    sebi_turnover_rate: float = Field(default=0.000001, ge=0.0)
    stamp_duty_rate: float = Field(default=0.00003, ge=0.0)
    gst_rate: float = Field(default=0.18, ge=0.0)

    def leg_cost_breakdown(
        self,
        *,
        action: OptionAction,
        premium_notional: float,
        at_expiry: bool = False,
        is_long_holder: bool = True,
        intrinsic_notional: float | None = None,
    ) -> dict[str, float]:
        notional = abs(float(premium_notional))
        intrinsic = (
            abs(float(intrinsic_notional))
            if intrinsic_notional is not None
            else notional
        )
        if at_expiry:
            if intrinsic <= 0.0:
                return {
                    "brokerage": 0.0,
                    "stt": 0.0,
                    "exchange_txn": 0.0,
                    "sebi": 0.0,
                    "stamp_duty": 0.0,
                    "gst": 0.0,
                }
            brokerage = float(self.brokerage_per_order)
            stt = intrinsic * self.exercise_stt_rate if is_long_holder else 0.0
            gst = self.gst_rate * brokerage
            return {
                "brokerage": brokerage,
                "stt": stt,
                "exchange_txn": 0.0,
                "sebi": 0.0,
                "stamp_duty": 0.0,
                "gst": gst,
            }

        brokerage = float(self.brokerage_per_order)
        stt = notional * self.sell_stt_rate if action == "sell" else 0.0
        exchange_txn = notional * self.exchange_txn_rate
        sebi = notional * self.sebi_turnover_rate
        stamp_duty = notional * self.stamp_duty_rate if action == "buy" else 0.0
        gst = self.gst_rate * (brokerage + exchange_txn + sebi)
        return {
            "brokerage": brokerage,
            "stt": stt,
            "exchange_txn": exchange_txn,
            "sebi": sebi,
            "stamp_duty": stamp_duty,
            "gst": gst,
        }

    def leg_cost(
        self,
        *,
        action: OptionAction,
        premium_notional: float,
        at_expiry: bool = False,
        is_long_holder: bool = True,
        intrinsic_notional: float | None = None,
    ) -> float:
        return sum(
            self.leg_cost_breakdown(
                action=action,
                premium_notional=premium_notional,
                at_expiry=at_expiry,
                is_long_holder=is_long_holder,
                intrinsic_notional=intrinsic_notional,
            ).values()
        )


def build_option_cost_model(
    name: str = "flat",
    *,
    commission_per_order: float = 0.0,
) -> OptionCostModel:
    key = (name or "flat").strip().lower()
    if key == "flat":
        return FlatOptionCosts(commission_per_order=float(commission_per_order))
    if key == "india_options":
        return IndiaOptionCosts(brokerage_per_order=float(commission_per_order))
    raise ValueError(
        f"unknown option cost_model {name!r}; expected 'flat' or 'india_options'"
    )


__all__ = [
    "FlatOptionCosts",
    "IndiaOptionCosts",
    "OptionAction",
    "OptionCostModel",
    "OptionCostModelName",
    "build_option_cost_model",
]
