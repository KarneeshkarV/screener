from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, Protocol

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


def _scaled_price_level(reference: float, delta: float) -> float:
    """Compute ``reference * (1 + delta)`` snapped past binary rounding noise.

    Binary floating point turns exact decimal levels like ``100 * 1.10`` into
    ``110.00000000000001``, ``50.4 * 0.95`` into ``47.879999999999995``, or
    ``50.2 * 0.90`` into ``45.18000000000001``. Snapping to 12 significant
    digits only when the difference is within a few ulp removes representation
    noise across all price scales without moving any real level.
    """
    level = reference * (1.0 + delta)
    if not math.isfinite(level) or level == 0.0:
        return level
    snapped = float(f"{level:.12g}")
    return snapped if abs(snapped - level) <= 4 * math.ulp(level) else level


def _level_tolerance(price: float, level: float) -> float:
    scale = max(abs(price), abs(level))
    if not math.isfinite(scale) or scale == 0.0:
        return 0.0
    return 4.0 * math.ulp(scale)


def _at_or_below_level(price: float, level: float) -> bool:
    return (
        math.isfinite(price)
        and math.isfinite(level)
        and price <= level + _level_tolerance(price, level)
    )


def _strictly_below_level(price: float, level: float) -> bool:
    return (
        math.isfinite(price)
        and math.isfinite(level)
        and price < level - _level_tolerance(price, level)
    )


def _at_or_above_level(price: float, level: float) -> bool:
    return (
        math.isfinite(price)
        and math.isfinite(level)
        and price >= level - _level_tolerance(price, level)
    )


def _limit_price_from_close(signal_close: float, cfg: BacktestConfig) -> float:
    return _scaled_price_level(signal_close, -bps_fraction(cfg.entry_limit_bps or 0.0))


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


def _bar_volume(
    bars: pd.DataFrame,
    idx: int,
    arrays: PriceArrays | None = None,
) -> float | None:
    vol_arr = getattr(arrays, "volume_arr", None) if arrays is not None else None
    if vol_arr is not None:
        vol = float(vol_arr[idx])
    elif "volume" in bars.columns:
        vol = float(bars.iloc[idx]["volume"])
    else:
        return None
    return vol if np.isfinite(vol) else None


def is_zero_volume_bar(
    bars: pd.DataFrame,
    idx: int,
    arrays: PriceArrays | None = None,
) -> bool:
    vol = _bar_volume(bars, idx, arrays)
    return vol is not None and vol <= 0.0


def is_upper_circuit_lock(
    bars: pd.DataFrame,
    idx: int,
    arrays: PriceArrays | None = None,
    *,
    market: str = "india",
    min_gain: float | None = None,
) -> bool:
    return _flat_circuit_bar(
        bars, idx, arrays, market=market, min_gain=min_gain, direction=1
    )


def _flat_circuit_bar(
    bars: pd.DataFrame,
    idx: int,
    arrays: PriceArrays | None = None,
    *,
    market: str = "india",
    min_gain: float | None = None,
    direction: int,
) -> bool:
    if market.lower() != "india":
        return False
    if idx <= 0 or idx >= len(bars):
        return False
    high_arr = getattr(arrays, "high_arr", None) if arrays is not None else None
    if arrays is not None and high_arr is not None:
        bar_open = float(arrays.open_arr[idx])
        high = float(high_arr[idx])
        low = float(arrays.low_arr[idx])
        close = float(arrays.close_arr[idx])
        prev_close = float(arrays.close_arr[idx - 1])
    else:
        bar = bars.iloc[idx]
        bar_open = float(bar["open"])
        high = float(bar["high"])
        low = float(bar["low"])
        close = float(bar["close"])
        prev_close = float(bars.iloc[idx - 1]["close"])
    if not (
        np.isfinite(bar_open)
        and np.isfinite(high)
        and np.isfinite(low)
        and np.isfinite(close)
        and np.isfinite(prev_close)
        and prev_close > 0.0
    ):
        return False
    tol = 1e-9 * max(abs(close), 1.0)
    flat = (
        abs(high - low) <= tol
        and abs(bar_open - close) <= tol
        and abs(high - close) <= tol
    )
    threshold = 0.0195 if min_gain is None else float(min_gain)
    return flat and direction * (close / prev_close - 1.0) >= threshold


def _causal_trailing_adv(
    bars: pd.DataFrame,
    entry_idx: int,
    arrays: PriceArrays | None = None,
    window: int = 20,
) -> float | None:
    if entry_idx <= 0:
        return None
    start = max(0, entry_idx - window)
    vol_arr = getattr(arrays, "volume_arr", None) if arrays is not None else None
    if vol_arr is not None:
        vol = vol_arr[start:entry_idx]
        valid = vol[np.isfinite(vol)]
        if not valid.size:
            return None
        return float(max(valid.mean(), 0.0))
    if "volume" not in bars.columns:
        return None
    vol_s = pd.to_numeric(
        bars["volume"].iloc[start:entry_idx], errors="coerce"
    ).dropna()
    if vol_s.empty:
        return None
    return float(max(vol_s.mean(), 0.0))


def is_limit_opening_fill(
    bars: pd.DataFrame,
    signal_idx: int,
    entry_idx: int,
    cfg: BacktestConfig,
    arrays: PriceArrays | None = None,
) -> bool:
    limit_price = _limit_price(bars, signal_idx, cfg, arrays)
    bar_open = (
        float(arrays.open_arr[entry_idx])
        if arrays is not None
        else float(bars.iloc[entry_idx]["open"])
    )
    if not np.isfinite(bar_open):
        return False
    if cfg.limit_fill_mode == "trade_through":
        return _strictly_below_level(bar_open, limit_price)
    return _at_or_below_level(bar_open, limit_price)


def _limit_bar_triggers(
    bar_open: float,
    low: float,
    limit_price: float,
    mode: Literal["touch", "trade_through"],
) -> bool:
    if not np.isfinite(low):
        return False
    if mode == "trade_through":
        return bool(
            _strictly_below_level(bar_open, limit_price)
            or _strictly_below_level(low, limit_price)
        )
    return bool(
        _at_or_below_level(low, limit_price)
        or _at_or_below_level(bar_open, limit_price)
    )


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
        if is_zero_volume_bar(bars, entry_idx, arrays):
            return None, None, "zero-volume entry bar"
        if cfg.block_circuit_lock_buys and is_upper_circuit_lock(
            bars, entry_idx, arrays, market=cfg.market
        ):
            return None, None, "upper-circuit locked entry bar"
        if arrays is not None:
            return entry_idx, float(arrays.open_arr[entry_idx]), None
        return entry_idx, float(bars.iloc[entry_idx]["open"]), None
    if order == "moc":
        entry_idx = signal_idx + 1 if limit_bar_idx is None else limit_bar_idx
        if entry_idx <= signal_idx or entry_idx >= len(bars):
            return None, None, "market order has no current execution bar"
        if is_zero_volume_bar(bars, entry_idx, arrays):
            return None, None, "zero-volume entry bar"
        if cfg.block_circuit_lock_buys and is_upper_circuit_lock(
            bars, entry_idx, arrays, market=cfg.market
        ):
            return None, None, "upper-circuit locked entry bar"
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
            if is_zero_volume_bar(bars, limit_bar_idx, arrays):
                return None, None, "zero-volume entry bar"
            if cfg.block_circuit_lock_buys and is_upper_circuit_lock(
                bars, limit_bar_idx, arrays, market=cfg.market
            ):
                return None, None, "upper-circuit locked entry bar"
            low = (
                float(arrays.low_arr[limit_bar_idx])
                if arrays is not None
                else float(bars.iloc[limit_bar_idx]["low"])
            )
            bar_open = (
                float(arrays.open_arr[limit_bar_idx])
                if arrays is not None
                else float(bars.iloc[limit_bar_idx]["open"])
            )
            if not _limit_bar_triggers(bar_open, low, limit_price, cfg.limit_fill_mode):
                return None, None, "limit order not touched on current bar"
            return limit_bar_idx, min(bar_open, limit_price), None
        end_idx = (
            len(bars)
            if cfg.entry_limit_ttl_bars is None
            else min(len(bars), signal_idx + 1 + cfg.entry_limit_ttl_bars)
        )
        for i in range(signal_idx + 1, end_idx):
            if is_zero_volume_bar(bars, i, arrays):
                continue
            if cfg.block_circuit_lock_buys and is_upper_circuit_lock(
                bars, i, arrays, market=cfg.market
            ):
                continue
            if arrays is not None:
                bar_open = float(arrays.open_arr[i])
                low = float(arrays.low_arr[i])
            else:
                bar = bars.iloc[i]
                bar_open = float(bar["open"])
                low = float(bar["low"])
            if _limit_bar_triggers(bar_open, low, limit_price, cfg.limit_fill_mode):
                return i, min(bar_open, limit_price), None
        return None, None, "limit order never filled in available window"
    return None, None, f"unknown entry_order_type: {order}"


def _nominal_price_ratio(
    bars: pd.DataFrame,
    bar_idx: int,
    arrays: PriceArrays | None = None,
    *,
    default: float = 1.0,
) -> float:
    if arrays is not None:
        raw_arr = arrays.raw_close_arr
        if raw_arr is None:
            return default
        raw_close = float(raw_arr[bar_idx])
        adj_close = float(arrays.close_arr[bar_idx])
    elif "raw_close" in bars.columns:
        raw_close = float(bars["raw_close"].iloc[bar_idx])
        adj_close = float(bars["close"].iloc[bar_idx])
    else:
        return default
    if (
        not np.isfinite(raw_close)
        or raw_close <= 0.0
        or not np.isfinite(adj_close)
        or adj_close <= 0.0
    ):
        return default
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
        dv_arr = (
            getattr(arrays, "dollar_volume_arr", None) if arrays is not None else None
        )
        vol_arr = getattr(arrays, "volume_arr", None) if arrays is not None else None
        for idx in range(bar_idx, max(-1, bar_idx - 21), -1):
            close_i = (
                float(arrays.close_arr[idx])
                if arrays is not None
                else float(bars["close"].iloc[idx])
            )
            dv = (
                float(dv_arr[idx])
                if dv_arr is not None
                else float(bars["dollar_volume"].iloc[idx])
            )
            vol = (
                float(vol_arr[idx])
                if vol_arr is not None
                else float(bars["volume"].iloc[idx])
            )
            if (
                np.isfinite(close_i)
                and close_i > 0.0
                and np.isfinite(dv)
                and dv > 0.0
                and np.isfinite(vol)
                and vol > 0.0
            ):
                return (dv / vol) / close_i
    if not (
        "stock_splits" in bars.columns
        or "split_factor" in bars.columns
        or "raw_split_factor" in bars.columns
    ):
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
        needs_vol_ratio = (
            self.needs_liquidity_inputs or self.cfg.max_volume_participation is not None
        )
        adv_ratio_idx = entry_idx - 1 if entry_idx > 0 else entry_idx
        adv_volume_ratio = (
            _volume_price_ratio(bars, adv_ratio_idx, arrays) if needs_vol_ratio else 1.0
        )
        bar_volume_ratio = (
            _volume_price_ratio(bars, entry_idx, arrays)
            if (
                self.cfg.max_volume_participation is not None
                and self.cfg.entry_order_type == "moc"
            )
            else adv_volume_ratio
        )

        def _cap_participation(
            qty: float,
            *,
            share_scale: float = 1.0,
            floor_whole: bool,
        ) -> tuple[float, str | None]:
            if self.cfg.max_volume_participation is None:
                return qty, None
            vol_ratio = adv_volume_ratio
            if self.cfg.entry_order_type == "moc":
                bar_vol = _bar_volume(bars, entry_idx, arrays)
                if bar_vol is not None:
                    vol_basis: float | None = bar_vol
                    vol_ratio = bar_volume_ratio
                else:
                    vol_basis = (
                        adv_shares
                        if adv_shares > 0.0
                        else _causal_trailing_adv(bars, entry_idx, arrays)
                    )
            else:
                vol_basis = (
                    adv_shares
                    if adv_shares > 0.0
                    else _causal_trailing_adv(bars, entry_idx, arrays)
                )
            if vol_basis is None:
                return qty, None
            cap = (
                self.cfg.max_volume_participation * vol_basis * vol_ratio
            ) / share_scale
            if floor_whole:
                cap = float(math.floor(cap + 8.0 * math.ulp(cap))) if cap > 0.0 else 0.0
            capped = min(qty, max(cap, 0.0))
            if qty > 0.0 and capped <= 0.0:
                return capped, "volume participation cap allows 0 shares"
            return capped, None

        if whole_shares and nominal_ratio != 1.0:
            nominal_shares = affordable_buy_shares(
                self.cost_model,
                entry_ref * nominal_ratio,
                budget,
                whole_shares=True,
            )
            nominal_shares, participation_warning = _cap_participation(
                nominal_shares, share_scale=nominal_ratio, floor_whole=True
            )
            slip_shares = (nominal_shares * nominal_ratio) / adv_volume_ratio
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
            if shares <= 0.0 and participation_warning is not None:
                return EntryQuote(
                    entry_idx,
                    entry_ref,
                    fill,
                    0.0,
                    participation_warning,
                    nominal_ratio=nominal_ratio,
                )
            return EntryQuote(
                entry_idx, entry_ref, fill, shares, None, nominal_ratio=nominal_ratio
            )
        shares = affordable_buy_shares(
            self.cost_model,
            entry_ref,
            budget,
            whole_shares=whole_shares,
        )
        shares, participation_warning = _cap_participation(
            shares, share_scale=1.0, floor_whole=whole_shares
        )
        fill = self._apply_slip(
            entry_ref,
            "buy",
            shares=shares / adv_volume_ratio,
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
        if shares <= 0.0 and participation_warning is not None:
            return EntryQuote(entry_idx, entry_ref, fill, 0.0, participation_warning)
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


def sale_capacity(
    cfg: BacktestConfig,
    ticker: str,
    bars: pd.DataFrame,
    i: int,
    arrays: PriceArrays | None,
    *,
    share_scale: float = 1.0,
) -> tuple[float, str | None]:
    """One allowance shared by all sales of a holding on this bar, in ledger shares."""
    if not cfg.constrained_exits:
        return math.inf, None
    known = None
    if cfg.execution_evidence is not None:
        known = cfg.execution_evidence.observed_sell_lock(
            ticker, pd.Timestamp(bars.index[i]).date()
        )
    if known is True:
        return 0.0, "exchange sell restriction"
    if (
        known is None
        and cfg.block_circuit_lock_sells
        and _flat_circuit_bar(bars, i, arrays, market=cfg.market, direction=-1)
    ):
        return 0.0, "lower-circuit stress proxy"
    if is_zero_volume_bar(bars, i, arrays):
        return 0.0, "zero volume"
    if cfg.max_exit_volume_participation is None:
        return math.inf, None
    adv = _causal_trailing_adv(bars, i, arrays, cfg.avg_dollar_volume_window)
    if not adv:
        return 0.0, "missing or zero trailing volume"
    volume = _bar_volume(bars, i, arrays)
    if volume is None:
        return 0.0, "missing bar volume"
    # The order uses a prior-volume budget. The tape bounds the realized fill.
    budget = adv * _volume_price_ratio(bars, i - 1, arrays)
    traded = volume * _volume_price_ratio(bars, i, arrays)
    cap = cfg.max_exit_volume_participation * min(budget, traded)
    if cfg.market.lower() == "india":
        scale = _nominal_price_ratio(bars, i, arrays, default=share_scale)
        cap = math.floor(cap / scale + 1e-9) * scale
    return cap, "exit participation limit"
