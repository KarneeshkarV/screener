from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from screener.options.costs import OptionCostModelName

from screener.ledger import ExitReason, Trade
from screener.options.models import OptionRight

StrikeRule = str
ExpiryRule = str


@dataclass(frozen=True)
class LegSpec:
    right: OptionRight
    side: int
    lots: int = 1
    strike_rule: StrikeRule = "atm"
    expiry_rule: ExpiryRule = "front"
    anchor_leg: int | None = None


@dataclass(frozen=True)
class StructureSpec:
    name: str
    legs: tuple[LegSpec, ...]


@dataclass(frozen=True)
class LegFill:
    right: OptionRight
    strike: float
    expiry: date
    side: int
    lots: int
    lot_size: float
    entry_price: float
    exit_price: float | None = None
    entry_iv: float | None = None


class OptionPositionTrade(Trade):
    symbol: str
    structure: str
    entry_date: date
    exit_date: date
    legs: tuple[LegFill, ...]
    entry_premium: float
    exit_premium: float
    pnl: float
    return_pct: float
    exit_reason: ExitReason
    passed_filter: bool = True
    details: dict[str, Any] = Field(default_factory=dict)


class OptionsBacktestConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    market: Literal["india"] = "india"
    tickers: tuple[str, ...]
    start: date
    end: date
    structure: str = "long_call"
    strike_rule: str = "atm"
    expiry_rule: str = "front"
    width_pct: float = 0.05
    lots: int = 1
    entry_expr: str = "true"
    exit_expr: str | None = None
    screen_criterion: str | None = None
    target_pct: float | None = None
    stop_pct: float | None = None
    exit_dte: int = 1
    max_hold: int | None = None
    slippage_pct: float = 0.0
    commission_per_order: float = 0.0
    cost_model: OptionCostModelName = "flat"
    short_margin_pct: float = Field(default=0.15, ge=0.0)
    min_oi: float = 0.0
    min_volume: float = 0.0
    refresh: bool = False
    initial_capital: float = Field(default=100_000.0, gt=0)


__all__ = [
    "ExitReason",
    "ExpiryRule",
    "LegFill",
    "LegSpec",
    "OptionPositionTrade",
    "OptionsBacktestConfig",
    "StrikeRule",
    "StructureSpec",
]
