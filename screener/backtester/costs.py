from __future__ import annotations

import math
from typing import Literal, Protocol, cast, runtime_checkable

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict

Side = Literal["buy", "sell"]


@runtime_checkable
class CostModel(Protocol):
    def side_cost_fraction(self, side: Side, notional: float) -> float: ...

    def side_cost_breakdown(
        self, side: Side, notional: float, shares: float | None = None
    ) -> dict[str, float]: ...


def bps_fraction(bps: float) -> float:
    return float(bps) / 10_000.0


class FlatCommission(BaseModel):
    model_config = ConfigDict(frozen=True)

    bps: float = 0.0

    def side_cost_fraction(self, side: Side, notional: float) -> float:
        return bps_fraction(self.bps)

    def side_cost_breakdown(
        self, side: Side, notional: float, shares: float | None = None
    ) -> dict[str, float]:
        return {"commission": abs(float(notional)) * bps_fraction(self.bps)}


class IndiaDeliveryCosts(BaseModel):
    model_config = ConfigDict(frozen=True)

    brokerage_bps: float = 0.0
    stt_rate: float = 0.001
    stamp_duty_rate: float = 0.00015
    exchange_txn_rate: float = 0.0000297
    sebi_turnover_rate: float = 0.000001
    gst_rate: float = 0.18
    ipft_rate: float = 0.000001
    dp_charge_per_sell: float = 0.0

    def side_cost_fraction(self, side: Side, notional: float) -> float:
        brokerage = bps_fraction(self.brokerage_bps)
        exchange = self.exchange_txn_rate
        sebi = self.sebi_turnover_rate
        gst = self.gst_rate * (brokerage + exchange + sebi)
        total = brokerage + self.stt_rate + exchange + sebi + gst + self.ipft_rate
        if side == "buy":
            total += self.stamp_duty_rate
        elif self.dp_charge_per_sell > 0.0 and abs(float(notional)) > 0.0:
            dp_frac = float(self.dp_charge_per_sell) / abs(float(notional))
            total += dp_frac * (1.0 + self.gst_rate)
        return total

    def side_cost_breakdown(
        self, side: Side, notional: float, shares: float | None = None
    ) -> dict[str, float]:
        notional = abs(float(notional))
        brokerage_frac = bps_fraction(self.brokerage_bps)
        dp_charge = (
            float(self.dp_charge_per_sell)
            if side == "sell" and notional > 0.0 and self.dp_charge_per_sell > 0.0
            else 0.0
        )
        gst = self.gst_rate * (
            notional
            * (brokerage_frac + self.exchange_txn_rate + self.sebi_turnover_rate)
            + dp_charge
        )
        out = {
            "brokerage": notional * brokerage_frac,
            "stt": notional * self.stt_rate,
            "stamp_duty": notional * self.stamp_duty_rate if side == "buy" else 0.0,
            "exchange_txn": notional * self.exchange_txn_rate,
            "sebi": notional * self.sebi_turnover_rate,
            "gst": gst,
            "ipft": notional * self.ipft_rate,
            "dp_charge": dp_charge,
        }
        return out


class IndiaIntradayCosts(BaseModel):
    model_config = ConfigDict(frozen=True)

    brokerage_bps: float = 0.0
    stt_rate: float = 0.00025
    stamp_duty_rate: float = 0.00003
    exchange_txn_rate: float = 0.0000297
    sebi_turnover_rate: float = 0.000001
    gst_rate: float = 0.18
    ipft_rate: float = 0.000001

    def side_cost_fraction(self, side: Side, notional: float) -> float:
        brokerage = bps_fraction(self.brokerage_bps)
        exchange = self.exchange_txn_rate
        sebi = self.sebi_turnover_rate
        gst = self.gst_rate * (brokerage + exchange + sebi)
        total = brokerage + exchange + sebi + gst + self.ipft_rate
        if side == "buy":
            total += self.stamp_duty_rate
        else:
            total += self.stt_rate
        return total

    def side_cost_breakdown(
        self, side: Side, notional: float, shares: float | None = None
    ) -> dict[str, float]:
        notional = abs(float(notional))
        brokerage_frac = bps_fraction(self.brokerage_bps)
        gst_frac = self.gst_rate * (
            brokerage_frac + self.exchange_txn_rate + self.sebi_turnover_rate
        )
        return {
            "brokerage": notional * brokerage_frac,
            "stt": notional * self.stt_rate if side == "sell" else 0.0,
            "stamp_duty": notional * self.stamp_duty_rate if side == "buy" else 0.0,
            "exchange_txn": notional * self.exchange_txn_rate,
            "sebi": notional * self.sebi_turnover_rate,
            "gst": notional * gst_frac,
            "ipft": notional * self.ipft_rate,
        }


class VestedUSCosts(BaseModel):
    model_config = ConfigDict(frozen=True)

    brokerage_rate: float = 0.0025
    brokerage_cap: float = 35.0
    sec_fee_rate: float = 0.0000206
    taf_per_share: float = 0.000195
    taf_cap: float = 9.79

    def side_cost_breakdown(
        self, side: Side, notional: float, shares: float | None = None
    ) -> dict[str, float]:
        notional = abs(float(notional))
        brokerage = min(notional * self.brokerage_rate, self.brokerage_cap)
        out = {"brokerage": brokerage, "sec_fee": 0.0, "taf": 0.0}
        if side == "sell":
            out["sec_fee"] = notional * self.sec_fee_rate
            if shares is not None:
                out["taf"] = min(abs(float(shares)) * self.taf_per_share, self.taf_cap)
        return out

    def side_cost_fraction(self, side: Side, notional: float) -> float:
        notional = abs(float(notional))
        if notional <= 0.0:
            return 0.0
        return sum(self.side_cost_breakdown(side, notional).values()) / notional


def build_cost_model(
    name: str = "flat",
    *,
    commission_bps: float = 0.0,
) -> CostModel:
    key = (name or "flat").strip().lower()
    if key == "flat":
        return FlatCommission(bps=float(commission_bps))
    if key == "india":
        return IndiaDeliveryCosts(brokerage_bps=float(commission_bps))
    if key == "india_intraday":
        return IndiaIntradayCosts(brokerage_bps=float(commission_bps))
    if key == "us_vested":
        return VestedUSCosts()
    raise ValueError(
        f"unknown cost_model {name!r}; expected 'flat', 'india', 'india_intraday' or 'us_vested'"
    )


def cost_model_from_config(cfg: object) -> CostModel:
    name = str(getattr(cfg, "cost_model", "flat") or "flat").strip().lower()
    commission_bps = float(getattr(cfg, "commission_bps", 0.0) or 0.0)
    if name == "india" and bool(getattr(cfg, "intraday_only", False)):
        name = "india_intraday"
    return build_cost_model(name, commission_bps=commission_bps)


def apply_round_trip_costs(
    entry_price: float,
    exit_price: float,
    cost_model: CostModel,
    *,
    shares: float | None = None,
) -> tuple[float, float, dict[str, float]]:
    raw = (exit_price / entry_price) - 1.0 if entry_price else 0.0
    share_count = 1.0 if shares is None else float(shares)
    buy_notional = abs(float(entry_price) * share_count)
    sell_notional = abs(float(exit_price) * share_count)
    buy_bd = cost_model.side_cost_breakdown("buy", buy_notional, share_count)
    sell_bd = cost_model.side_cost_breakdown("sell", sell_notional, share_count)

    fees: dict[str, float] = {}
    for breakdown in (buy_bd, sell_bd):
        for name, amount in breakdown.items():
            amt = float(amount)
            if amt > 0.0:
                fees[name] = fees.get(name, 0.0) + amt

    buy_fee = max(sum(float(v) for v in buy_bd.values()), 0.0)
    sell_fee = max(sum(float(v) for v in sell_bd.values()), 0.0)
    entry_cost = buy_notional + buy_fee
    net = (sell_notional - sell_fee) / entry_cost - 1.0 if entry_cost else 0.0
    return raw, net, fees


def net_round_trip_return(
    entry_fill: float,
    exit_fill: float,
    commission_bps: float,
) -> tuple[float, float]:
    raw, net, _fees = apply_round_trip_costs(
        entry_fill, exit_fill, FlatCommission(bps=commission_bps)
    )
    return raw, net


def corwin_schultz_half_spread(
    high: pd.Series,
    low: pd.Series,
    window: int = 21,
) -> pd.Series:
    if window <= 0:
        raise ValueError(f"window must be > 0; got {window}")

    high_f = pd.to_numeric(high, errors="coerce").astype(float)
    low_f = pd.to_numeric(low, errors="coerce").astype(float)
    index = high_f.index

    valid = (
        high_f.notna()
        & low_f.notna()
        & (high_f > 0.0)
        & (low_f > 0.0)
        & (high_f >= low_f)
    )
    log_hl = pd.Series(np.nan, index=index, dtype=float)
    log_hl.loc[valid] = np.log(high_f.loc[valid] / low_f.loc[valid])
    sq = log_hl**2
    beta = sq + sq.shift(1)

    high_2 = high_f.where(valid).rolling(window=2, min_periods=2).max()
    low_2 = low_f.where(valid).rolling(window=2, min_periods=2).min()
    gamma = pd.Series(np.nan, index=index, dtype=float)
    pair_ok = high_2.notna() & low_2.notna() & (high_2 > 0.0) & (low_2 > 0.0)
    gamma.loc[pair_ok] = np.log(high_2.loc[pair_ok] / low_2.loc[pair_ok]) ** 2

    denom = 3.0 - 2.0 * math.sqrt(2.0)
    beta_safe = beta.clip(lower=0.0)
    gamma_safe = gamma.clip(lower=0.0)
    sqrt_beta = np.sqrt(beta_safe)
    alpha = (math.sqrt(2.0) * sqrt_beta - sqrt_beta) / denom - np.sqrt(
        gamma_safe / denom
    )

    # np.exp on a Series returns a Series at runtime, but numpy stubs widen it
    # to an ndarray; cast keeps `spread` typed as a pandas Series so `.clip` and
    # `.where` resolve to the pandas overloads below.
    exp_a = cast("pd.Series[float]", np.exp(alpha))
    spread = 2.0 * (exp_a - 1.0) / (1.0 + exp_a)
    spread = spread.clip(lower=0.0)
    spread = spread.where(beta.notna() & gamma.notna(), 0.0).fillna(0.0)

    averaged = spread.rolling(window=window, min_periods=1).mean()
    half = pd.Series((averaged / 2.0).fillna(0.0), index=index, dtype=float)
    half.name = "half_spread"
    return half
