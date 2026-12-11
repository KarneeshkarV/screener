from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
import pandas as pd

from screener.backtester.costs import CostModel, bps_fraction, cost_model_from_config
from screener.backtester.models import BacktestConfig
from screener.backtester.portfolio import affordable_buy_shares
from screener.backtester.slippage import Side, apply_slippage, needs_liquidity_inputs


class PriceArrays(Protocol):
    open_arr: np.ndarray
    low_arr: np.ndarray
    close_arr: np.ndarray
    raw_close_arr: np.ndarray | None


@dataclass(frozen=True, slots=True)
class EntryQuote:
    entry_idx: int | None
    entry_ref: float | None
    entry_fill: float | None
    shares: float
    warning: str | None
    nominal_ratio: float = 1.0


def _limit_price_from_close(signal_close: float, cfg: BacktestConfig) -> float:
    return signal_close * (1.0 - bps_fraction(cfg.entry_limit_bps or 0.0))


def signal_reference_price(signal_close: float, cfg: BacktestConfig) -> float:
    if cfg.entry_order_type == "limit":
        return _limit_price_from_close(signal_close, cfg)
    return signal_close


def _limit_price(
    bars: pd.DataFrame,
    signal_idx: int,
    cfg: BacktestConfig,
    arrays: PriceArrays | None = None,
) -> float:
    if arrays is not None:
        signal_close = float(arrays.close_arr[signal_idx])
    else:
        signal_close = float(bars.iloc[signal_idx]["close"])
    return _limit_price_from_close(signal_close, cfg)


def _resolve_entry_fill(
    bars: pd.DataFrame,
    signal_idx: int,
    cfg: BacktestConfig,
    arrays: PriceArrays | None = None,
    limit_bar_idx: int | None = None,
) -> tuple[int | None, float | None, str | None]:
    if signal_idx + 1 >= len(bars):
        return None, None, "no post-signal entry bar"
    order = cfg.entry_order_type
    if order == "moo":
        entry_idx = signal_idx + 1 if limit_bar_idx is None else limit_bar_idx
        if entry_idx <= signal_idx or entry_idx >= len(bars):
            return None, None, "market order has no current execution bar"
        if arrays is not None:
            return entry_idx, float(arrays.open_arr[entry_idx]), None
        return entry_idx, float(bars.iloc[entry_idx]["open"]), None
    if order == "moc":
        entry_idx = signal_idx + 1 if limit_bar_idx is None else limit_bar_idx
        if entry_idx <= signal_idx or entry_idx >= len(bars):
            return None, None, "market order has no current execution bar"
        if arrays is not None:
            return entry_idx, float(arrays.close_arr[entry_idx]), None
        return entry_idx, float(bars.iloc[entry_idx]["close"]), None
    if order == "limit":
        if cfg.entry_limit_bps is None:
            return None, None, "limit order requires entry_limit_bps"
        limit_price = _limit_price(bars, signal_idx, cfg, arrays)
        if limit_bar_idx is not None:
            if limit_bar_idx <= signal_idx or limit_bar_idx >= len(bars):
                return None, None, "limit order has no current bar"
            low = (
                float(arrays.low_arr[limit_bar_idx])
                if arrays is not None
                else float(bars.iloc[limit_bar_idx]["low"])
            )
            if not np.isfinite(low) or low > limit_price:
                return None, None, "limit order not touched on current bar"
            bar_open = (
                float(arrays.open_arr[limit_bar_idx])
                if arrays is not None
                else float(bars.iloc[limit_bar_idx]["open"])
            )
            return limit_bar_idx, min(bar_open, limit_price), None
        if arrays is not None:
            for i in range(signal_idx + 1, len(bars)):
                if float(arrays.low_arr[i]) <= limit_price:
                    ref = min(float(arrays.open_arr[i]), limit_price)
                    return i, ref, None
            return None, None, "limit order never filled in available window"
        for i in range(signal_idx + 1, len(bars)):
            bar = bars.iloc[i]
            low = float(bar["low"])
            if low <= limit_price:
                ref = min(float(bar["open"]), limit_price)
                return i, ref, None
        return None, None, "limit order never filled in available window"
    return None, None, f"unknown entry_order_type: {order}"


def _nominal_price_ratio(
    bars: pd.DataFrame,
    bar_idx: int,
    arrays: PriceArrays | None = None,
) -> float:
    if arrays is not None:
        raw_arr = arrays.raw_close_arr
        if raw_arr is None:
            return 1.0
        raw_close = float(raw_arr[bar_idx])
        adj_close = float(arrays.close_arr[bar_idx])
    elif "raw_close" in bars.columns:
        raw_close = float(bars["raw_close"].iloc[bar_idx])
        adj_close = float(bars["close"].iloc[bar_idx])
    else:
        return 1.0
    if (
        not np.isfinite(raw_close)
        or raw_close <= 0.0
        or not np.isfinite(adj_close)
        or adj_close <= 0.0
    ):
        return 1.0
    return raw_close / adj_close


def _volume_price_ratio(
    bars: pd.DataFrame,
    bar_idx: int,
    arrays: PriceArrays | None = None,
) -> float:
    adj_close = (
        float(arrays.close_arr[bar_idx])
        if arrays is not None
        else float(bars["close"].iloc[bar_idx])
    )
    if not np.isfinite(adj_close) or adj_close <= 0.0:
        return 1.0
    if "dollar_volume" in bars.columns and "volume" in bars.columns:
        dv = float(bars["dollar_volume"].iloc[bar_idx])
        vol = float(bars["volume"].iloc[bar_idx])
        if np.isfinite(dv) and dv > 0.0 and np.isfinite(vol) and vol > 0.0:
            return (dv / vol) / adj_close
    if "stock_splits" not in bars.columns:
        return _nominal_price_ratio(bars, bar_idx, arrays)
    return 1.0


def _resolve_stop_fill(bar_open: float, stop_ref: float, gap_fills: bool) -> float:
    if gap_fills and bar_open <= stop_ref:
        return bar_open
    return stop_ref


def _resolve_target_fill(bar_open: float, target_ref: float, gap_fills: bool) -> float:
    if gap_fills and bar_open >= target_ref:
        return bar_open
    return target_ref


class FillModel:
    def __init__(
        self,
        cfg: BacktestConfig,
        *,
        cost_model: CostModel | None = None,
    ) -> None:
        for target, fraction in cfg.partial_exits:
            if not np.isfinite(target) or target <= 0:
                raise ValueError("Partial exit target must be finite and positive")
            if not np.isfinite(fraction) or not 0 < fraction <= 1:
                raise ValueError("Partial exit fraction must be finite and in (0, 1]")
        self.cfg = cfg
        self.cost_model = (
            cost_model if cost_model is not None else cost_model_from_config(cfg)
        )

    @property
    def needs_liquidity_inputs(self) -> bool:
        assert self.cfg.slippage_model is not None
        return needs_liquidity_inputs(self.cfg.slippage_model)

    def _apply_slip(
        self,
        ref_price: float,
        side: Side,
        *,
        shares: float = 0.0,
        adv_shares: float = 0.0,
        sigma_daily: float = 0.0,
        half_spread: float = 0.0,
    ) -> float:
        cfg = self.cfg
        assert cfg.slippage_model is not None
        return apply_slippage(
            cfg.slippage_model,
            ref_price,
            side,
            shares=shares,
            adv=adv_shares,
            sigma_daily=sigma_daily,
            half_spread=half_spread,
        )

    def entry_price(
        self,
        bars: pd.DataFrame,
        signal_idx: int,
        *,
        budget: float | None = None,
        adv_shares: float = 0.0,
        sigma_daily: float = 0.0,
        half_spread: float = 0.0,
        arrays: PriceArrays | None = None,
    ) -> tuple[int | None, float | None, str | None]:
        quote = self.resolve_entry_quote(
            bars,
            signal_idx,
            budget=budget,
            adv_shares=adv_shares,
            sigma_daily=sigma_daily,
            half_spread=half_spread,
            arrays=arrays,
        )
        return quote.entry_idx, quote.entry_fill, quote.warning

    def resolve_entry_quote(
        self,
        bars: pd.DataFrame,
        signal_idx: int,
        *,
        budget: float | None = None,
        adv_shares: float = 0.0,
        sigma_daily: float = 0.0,
        half_spread: float = 0.0,
        arrays: PriceArrays | None = None,
        limit_bar_idx: int | None = None,
    ) -> EntryQuote:
        entry_idx, entry_ref, warn = _resolve_entry_fill(
            bars, signal_idx, self.cfg, arrays, limit_bar_idx
        )
        if entry_idx is None or entry_ref is None:
            return EntryQuote(None, None, None, 0.0, warn)
        if budget is None:
            budget = self.cfg.initial_capital / max(self.cfg.top, 1)
        whole_shares = self.cfg.market.lower() == "india"
        nominal_ratio = _nominal_price_ratio(bars, entry_idx, arrays)
        volume_ratio = (
            _volume_price_ratio(bars, entry_idx, arrays)
            if self.needs_liquidity_inputs
            else 1.0
        )
        if whole_shares and nominal_ratio != 1.0:
            nominal_shares = affordable_buy_shares(
                self.cost_model,
                entry_ref * nominal_ratio,
                budget,
                whole_shares=True,
            )
            slip_shares = (nominal_shares * nominal_ratio) / volume_ratio
            fill = self._apply_slip(
                entry_ref,
                "buy",
                shares=slip_shares,
                adv_shares=adv_shares,
                sigma_daily=sigma_daily,
                half_spread=half_spread,
            )
            if self.cfg.entry_order_type == "limit":
                fill = min(fill, _limit_price(bars, signal_idx, self.cfg, arrays))
            nominal_shares = affordable_buy_shares(
                self.cost_model,
                fill * nominal_ratio,
                budget,
                maximum_shares=nominal_shares,
                whole_shares=True,
            )
            shares = nominal_shares * nominal_ratio
            if shares > 0.0:
                shares = affordable_buy_shares(
                    self.cost_model,
                    fill,
                    budget,
                    maximum_shares=shares,
                    whole_shares=False,
                )
            if nominal_shares < 1.0:
                shares = 0.0
            return EntryQuote(
                entry_idx, entry_ref, fill, shares, None, nominal_ratio=nominal_ratio
            )
        shares = affordable_buy_shares(
            self.cost_model,
            entry_ref,
            budget,
            whole_shares=whole_shares,
        )
        fill = self._apply_slip(
            entry_ref,
            "buy",
            shares=shares / volume_ratio,
            adv_shares=adv_shares,
            sigma_daily=sigma_daily,
            half_spread=half_spread,
        )
        if self.cfg.entry_order_type == "limit":
            fill = min(fill, _limit_price(bars, signal_idx, self.cfg, arrays))
        shares = affordable_buy_shares(
            self.cost_model,
            fill,
            budget,
            maximum_shares=shares,
            whole_shares=whole_shares,
        )
        return EntryQuote(entry_idx, entry_ref, fill, shares, None)

    def entry_quote(
        self,
        bars: pd.DataFrame,
        signal_idx: int,
        *,
        budget: float | None = None,
        adv_shares: float = 0.0,
        sigma_daily: float = 0.0,
        half_spread: float = 0.0,
        arrays: PriceArrays | None = None,
        limit_bar_idx: int | None = None,
    ) -> tuple[int | None, float | None, float, str | None]:
        quote = self.resolve_entry_quote(
            bars,
            signal_idx,
            budget=budget,
            adv_shares=adv_shares,
            sigma_daily=sigma_daily,
            half_spread=half_spread,
            arrays=arrays,
            limit_bar_idx=limit_bar_idx,
        )
        return quote.entry_idx, quote.entry_fill, quote.shares, quote.warning

    def exit_price(
        self,
        *,
        reason: str,
        bar_open: float = 0.0,
        level: float | None = None,
        close: float = 0.0,
        side: Side = "sell",
        shares: float = 0.0,
        adv_shares: float = 0.0,
        sigma_daily: float = 0.0,
        half_spread: float = 0.0,
    ) -> float:
        gap_fills = self.cfg.gap_fills
        if reason in ("stop", "trail"):
            assert level is not None
            ref = _resolve_stop_fill(bar_open, level, gap_fills)
        elif reason == "target":
            assert level is not None
            ref = _resolve_target_fill(bar_open, level, gap_fills)
        else:
            ref = close
        return self._apply_slip(
            ref,
            side,
            shares=shares,
            adv_shares=adv_shares,
            sigma_daily=sigma_daily,
            half_spread=half_spread,
        )
