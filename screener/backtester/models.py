from __future__ import annotations

import math
from collections.abc import Mapping
from datetime import date, datetime
from typing import Any, Literal, TypeAlias, cast

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from screener.backtester.execution_evidence import ExecutionEvidence
from screener.backtester.slippage import (
    CompositeSlippage,
    EstimatedHalfSpreadSlippage,
    FixedBpsSlippage,
    SlippageModel,
)
from screener.ledger import ExitReason
from screener.ledger import Trade as LifecycleTrade

SUPPORTED_INTERVALS = ("1d", "1h", "30m", "15m", "5m", "1m")


class BacktestConfig(BaseModel):
    """Backtest request as a single flat set of fields.

    Every knob lives directly on the config; construction and attribute access
    are flat throughout (``cfg.hold``, ``cfg.top``, ``cfg.interval``). The
    optimization grid and ``validated_update`` address these same field names.
    Use ``validated_update`` for config changes; ``model_copy`` does not validate.
    """

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True, extra="forbid")

    market: str
    as_of: date | datetime
    benchmark: str
    evaluation_end: date | datetime | None = None

    tickers: tuple[str, ...] | None = None
    universe_file: str | None = None
    membership_added: tuple[tuple[str, date], ...] = ()
    membership_windows: tuple[tuple[str, date, date | None], ...] = ()
    membership_issue: str | None = None
    dynamic_universe_size: int | None = None
    dynamic_universe_lookback: int = Field(default=60, ge=2)
    dynamic_universe_rebalance: Literal["daily", "weekly", "monthly", "quarterly"] = (
        "monthly"
    )
    max_universe: int = 200

    entry_expr: str
    exit_expr: str | None
    strategy_name: str | None = None
    regime_filter: tuple[str, ...] = ()
    earnings_blackout_days: int | None = None
    fundamentals_provider: str | None = None
    fundamental_fields: tuple[str, ...] = ()
    fundamental_lag_days: int = 1
    sector_neutral: bool = False

    interval: str = "1d"
    price_adjustment: Literal["full", "splits_only", "none"] = "full"
    intraday_only: bool = False

    hold: int = Field(ge=1)
    stop_loss: float | None = Field(ge=0.0, lt=1.0)
    # How the initial stop distance is set (see ``screener.backtester.stops``).
    # ``pct`` puts it a flat ``stop_loss`` below the entry fill, identical for
    # every ticker. ``atr`` puts it ``stop_atr_multiple * ATR(stop_atr_window)``
    # below, measured at the signal bar, so a volatile name gets a wider stop
    # than a quiet one and both risk the same share of the position. A frame
    # with no defined ATR at the signal bar falls back to ``stop_loss``.
    stop_mode: Literal["pct", "atr"] = "pct"
    stop_atr_multiple: float | None = Field(default=None, gt=0.0)
    stop_atr_window: int = Field(default=14, gt=0)
    take_profit: float | None = Field(ge=0.0)
    trailing_stop: float | None = Field(ge=0.0, lt=1.0)
    slippage_bps: float = Field(ge=0.0, lt=10_000.0)
    commission_bps: float = Field(ge=0.0)
    slippage_model: SlippageModel | None = None
    cost_model: Literal["flat", "india", "india_intraday", "us_vested"] = "flat"
    spread_proxy: bool = False
    gap_fills: bool = True
    entry_order_type: Literal["moo", "moc", "limit"] = "moo"
    entry_limit_bps: float | None = Field(default=None, lt=10_000.0)
    entry_limit_ttl_bars: int | None = Field(default=1, ge=1)
    limit_fill_mode: Literal["touch", "trade_through"] = "trade_through"
    max_volume_participation: float | None = Field(default=None, gt=0.0, le=1.0)
    block_circuit_lock_buys: bool = False
    block_circuit_lock_sells: bool = False
    max_exit_volume_participation: float | None = Field(default=None, gt=0.0, le=1.0)
    execution_evidence: ExecutionEvidence | None = None
    missing_quote_policy: Literal["assume_delisted", "freeze"] = "assume_delisted"
    delisting_haircut: float = Field(default=0.0, ge=0.0, le=1.0)
    partial_exits: tuple[tuple[float, float], ...] = ()

    rank_exit_every: int | None = Field(default=None, ge=1)
    rank_universe_size: int = Field(default=50, ge=1)

    top: int = Field(ge=1)
    initial_capital: float = Field(gt=0.0)
    min_price: float | None = None
    min_avg_dollar_volume: float | None = None
    avg_dollar_volume_window: int = 20
    min_score: float | None = Field(default=None, ge=0.0, le=100.0)
    reserve_multiple: int = 3
    reinvest: bool = True
    allow_reentry: bool = False
    max_reentries: int = 0
    max_concurrent_per_ticker: int = 1
    sizing_rule: str = "equal_slot"
    compounding: bool = True
    sizing_risk_pct: float = Field(default=0.01, gt=0.0)
    sizing_position_pct: float = Field(default=0.10, gt=0.0)
    max_position_pct: float | None = Field(default=None, gt=0.0, le=1.0)
    sizing_atr_window: int = Field(default=14, gt=0)
    sizing_atr_multiple: float = Field(default=2.0, gt=0.0)
    sizing_vol_window: int = Field(default=20, gt=1)
    risk_free_rate: float = Field(default=0.0, ge=0.0)

    @property
    def freeze_quotes(self) -> bool:
        return self.missing_quote_policy == "freeze" or self.constrained_exits

    @property
    def constrained_exits(self) -> bool:
        return (
            self.execution_evidence is not None
            or self.block_circuit_lock_sells
            or self.max_exit_volume_participation is not None
        )

    def validated_update(self, updates: Mapping[str, Any]) -> BacktestConfig:
        """Validate config updates without serializing protocol collaborators.

        A slippage_bps update replaces exactly one built-in fixed-bps component,
        including in nested composites, and preserves all other components.
        Models without a unique fixed component require an explicit replacement
        slippage_model. An explicit model always takes precedence.
        """
        data = {name: getattr(self, name) for name in type(self).model_fields}
        data.update(updates)
        if "slippage_bps" in updates and "slippage_model" not in updates:
            count = 0

            def replace_fixed(model: SlippageModel) -> SlippageModel:
                nonlocal count
                if type(model) is FixedBpsSlippage:
                    count += 1
                    return FixedBpsSlippage(bps=updates["slippage_bps"])
                if isinstance(model, CompositeSlippage):
                    return CompositeSlippage(
                        models=tuple(replace_fixed(item) for item in model.models)
                    )
                return model

            data["slippage_model"] = replace_fixed(
                cast(SlippageModel, self.slippage_model)
            )
            if count != 1:
                raise ValueError(
                    "slippage_bps update requires exactly one FixedBpsSlippage "
                    "component; supply an explicit slippage_model replacement"
                )
        return type(self).model_validate(data)

    @field_validator(
        "stop_loss",
        "take_profit",
        "trailing_stop",
        "slippage_bps",
        "commission_bps",
        "entry_limit_bps",
        "max_volume_participation",
        "max_position_pct",
        "delisting_haircut",
        "initial_capital",
    )
    @classmethod
    def _validate_finite_execution(cls, value: float | None) -> float | None:
        if value is not None and not math.isfinite(value):
            raise ValueError("execution parameters must be finite")
        return value

    @model_validator(mode="after")
    def _validate_evaluation_end(self) -> BacktestConfig:
        if self.evaluation_end is None:
            return self
        start = pd.Timestamp(self.as_of)
        end = pd.Timestamp(self.evaluation_end)
        if start.tz is not None or end.tz is not None:
            raise ValueError("use naive UTC bar timestamps for historical comparisons")
        if self.interval == "1d" and end != end.normalize():
            raise ValueError("use a date for --evaluation-end with daily bars")
        if not isinstance(self.as_of, datetime):
            start += pd.Timedelta(days=1) - pd.Timedelta(microseconds=1)
        if not isinstance(self.evaluation_end, datetime):
            end += pd.Timedelta(days=1) - pd.Timedelta(microseconds=1)
        if end <= start:
            raise ValueError("--evaluation-end must be after --as-of")
        return self

    @field_validator("interval")
    @classmethod
    def _validate_interval(cls, value: str) -> str:
        if value not in SUPPORTED_INTERVALS:
            raise ValueError(
                f"unsupported interval {value!r}; expected one of "
                f"{', '.join(SUPPORTED_INTERVALS)}"
            )
        return value

    @model_validator(mode="after")
    def _validate_rank_exit(self) -> BacktestConfig:
        if self.rank_exit_every is not None and self.rank_universe_size < self.top:
            raise ValueError(
                "rank_universe_size must be >= top when rank_exit is enabled "
                f"(got {self.rank_universe_size} < {self.top})"
            )
        return self

    @field_validator("sizing_rule")
    @classmethod
    def _validate_sizing_rule(cls, value: str) -> str:
        from screener.backtester.sizing import available_sizing_rules

        if value not in available_sizing_rules():
            raise ValueError(
                f"unknown sizing rule {value!r}; expected one of "
                f"{', '.join(available_sizing_rules())}"
            )
        return value

    @field_validator("risk_free_rate")
    @classmethod
    def _validate_risk_free_rate(cls, value: float) -> float:
        rate = float(value)
        if not math.isfinite(rate):
            raise ValueError("risk_free_rate must be a finite number >= 0")
        return rate

    @model_validator(mode="before")
    @classmethod
    def _default_slippage(cls, data: Any) -> Any:
        if isinstance(data, dict) and data.get("slippage_model") is None:
            data = dict(data)
            data["slippage_model"] = FixedBpsSlippage(bps=data.get("slippage_bps", 0.0))
        return data

    @model_validator(mode="after")
    def _validate_after(self) -> BacktestConfig:
        if self.intraday_only and self.interval == "1d":
            raise ValueError("intraday_only requires an intraday interval (got '1d')")
        if self.max_concurrent_per_ticker != 1:
            raise ValueError(
                "max_concurrent_per_ticker is not implemented; only 1 is supported"
            )

        def consumes_estimated_spread(model: SlippageModel) -> bool:
            if isinstance(model, EstimatedHalfSpreadSlippage):
                return True
            if isinstance(model, CompositeSlippage):
                return any(consumes_estimated_spread(item) for item in model.models)
            return False

        consumes = consumes_estimated_spread(cast(SlippageModel, self.slippage_model))
        if self.spread_proxy != consumes:
            raise ValueError(
                "spread_proxy and EstimatedHalfSpreadSlippage must be enabled together"
            )

        if self.entry_order_type == "limit" and self.entry_limit_bps is None:
            raise ValueError("entry_order_type 'limit' requires entry_limit_bps")

        if self.stop_mode == "atr" and self.stop_atr_multiple is None:
            raise ValueError("stop_mode 'atr' requires a positive stop_atr_multiple")

        if self.sizing_rule == "fixed_risk" and (
            self.stop_loss is None or self.stop_loss <= 0
        ):
            # 'fixed_risk' divides equity risk by one flat fraction, so an ATR
            # stop cannot satisfy it. 'atr_risk' is the rule that pairs with
            # stop_mode='atr' and reads the same per-ticker distance.
            raise ValueError("sizing rule 'fixed_risk' requires a positive stop_loss")
        return self


class Position(BaseModel):
    ticker: str
    entry_date: date | datetime
    entry_fill: float
    shares: float
    slot_capital: float
    peak_price: float
    dividend_income: float = 0.0
    share_scale: float = 1.0


class EquityLedgerTrade(LifecycleTrade):
    ticker: str
    rank: int
    signal_date: date | datetime
    entry_price: float
    exit_price: float
    exit_reason: ExitReason
    shares: float
    entry_cost: float
    exit_value: float
    pnl: float
    return_pct: float
    dividend_income: float = 0.0
    open_seq: int = 0


Trade: TypeAlias = EquityLedgerTrade


class UnresolvedHolding(BaseModel):
    """A remaining lot marked through the cutoff without a sale or cash credit."""

    model_config = ConfigDict(frozen=True)

    ticker: str
    open_seq: int
    entry_date: date | datetime
    entry_price: float
    entry_cost: float
    shares: float
    dividend_income: float
    mark_date: date | datetime
    mark_price: float
    stale_sessions: int
    reason: str

    @property
    def marked_value(self) -> float:
        return self.shares * self.mark_price


class BacktestResult(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    config: BacktestConfig
    trades: list[Trade]
    equity_curve: pd.Series
    benchmark_curve: pd.Series
    metrics: dict
    warnings: list[str] = Field(default_factory=list)
    selection: pd.DataFrame = Field(default_factory=pd.DataFrame)
    comparison_issues: list[str] = Field(default_factory=list)
    unresolved_holdings: tuple[UnresolvedHolding, ...] = ()

    @property
    def comparison_eligible(self) -> bool:
        return not self.comparison_issues and not self.unresolved_holdings
