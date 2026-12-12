from __future__ import annotations

import logging
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import date, timedelta
from typing import cast

import pandas as pd

from screener.backtester.data import PriceFetcher, build_price_fetcher, tv_to_yf
from screener.backtester.pine import PineError, evaluate, parse, required_lookback
from screener.backtester.price_frames import (
    apply_full_price_adjustment,
    restore_cached_split_prices,
)
from screener.backtester.warmup import _warmup_days_for_interval
from screener.ledger import ExitReason
from screener.options.backtest import (
    OPTION_EXPRESSION_FIELDS,
    merge_options_into_bars,
    referenced_options_fields,
)
from screener.options.bt_models import (
    LegFill,
    OptionPositionTrade,
    OptionsBacktestConfig,
    StructureSpec,
)
from screener.options.costs import (
    OptionAction,
    OptionCostModel,
    build_option_cost_model,
)
from screener.options.metrics import _quote_price
from screener.options.models import OptionChain, OptionContract
from screener.options.nse_bhavcopy import load_bhavcopy_chains
from screener.options.structures import build_structure, select_expiry, select_strike
from screener.symbols import tv_to_nse
from screener.unusual_volume.nse_client import is_trading_day

LOG = logging.getLogger(__name__)

ChainLoader = Callable[[date, set[str]], dict[str, OptionChain]]

CRITERION_EXPRS: dict[str, str] = {
    "unusual_options": "unusual_options_ratio >= 2",
    "high_iv_rank": "iv_rank >= 80",
    "low_iv_rank": "iv_rank <= 20",
    "bullish_oi_buildup": (
        "call_oi_change > 0 and put_oi_change > 0 and put_oi_change > call_oi_change"
    ),
}


@dataclass
class _OpenPosition:
    symbol: str
    structure: str
    signal_date: date
    entry_date: date
    legs: list[LegFill]
    entry_premium: float
    gross_premium: float
    capital_at_risk: float
    entry_costs: float
    margin_locked: float = 0.0
    hold_days: int = 0
    last_mark_premium: float = 0.0
    pending_exit_date: date | None = None
    deferred_exit_reason: ExitReason | None = None


@dataclass
class OptionsBacktestResult:
    trades: list[OptionPositionTrade] = field(default_factory=list)
    equity_curve: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))
    warnings: list[str] = field(default_factory=list)


def _mark_price(contract: OptionContract | None) -> float | None:
    if contract is None:
        return None
    px = _quote_price(contract)
    if px is not None and px > 0:
        return float(px)
    if contract.settle is not None and contract.settle > 0:
        return float(contract.settle)
    return None


def _find_contract(
    chain: OptionChain | None,
    *,
    right: str,
    strike: float,
    expiry: date,
) -> OptionContract | None:
    if chain is None:
        return None
    for contract in chain.contracts:
        if (
            contract.right == right
            and contract.expiry == expiry
            and abs(contract.strike - strike) < 1e-9
        ):
            return contract
    return None


def _slip_price(
    price: float, side: int, slippage_pct: float, *, opening: bool
) -> float:
    if opening:
        if side > 0:
            return price * (1.0 + slippage_pct)
        return price * (1.0 - slippage_pct)
    if side > 0:
        return price * (1.0 - slippage_pct)
    return price * (1.0 + slippage_pct)


def _leg_notional(price: float, lots: int, lot_size: float) -> float:
    return float(price) * float(lots) * float(lot_size)


def _signed_premium(legs: list[LegFill], *, use_exit: bool = False) -> float:
    total = 0.0
    for leg in legs:
        px = leg.exit_price if use_exit else leg.entry_price
        if px is None:
            continue
        total += leg.side * _leg_notional(px, leg.lots, leg.lot_size)
    return total


def _mtm_premium(legs: list[LegFill], marks: list[float]) -> float:
    total = 0.0
    for leg, mark in zip(legs, marks, strict=True):
        total += leg.side * _leg_notional(mark, leg.lots, leg.lot_size)
    return total


def _intrinsic(right: str, strike: float, spot: float) -> float:
    if right == "call":
        return max(spot - strike, 0.0)
    return max(strike - spot, 0.0)


def _position_return_pct(
    entry_premium: float, mark_premium: float, capital_at_risk: float
) -> float:
    if capital_at_risk <= 0:
        return 0.0
    pnl = mark_premium - entry_premium
    return (pnl / capital_at_risk) * 100.0


def _is_vertical_spread(fills: list[LegFill]) -> bool:
    if len(fills) != 2:
        return False
    first, second = fills
    return (
        first.right == second.right
        and first.expiry == second.expiry
        and first.side == -second.side
        and abs(first.lots * first.lot_size - second.lots * second.lot_size) < 1e-9
    )


def _position_capital_requirements(
    fills: list[LegFill],
    *,
    entry_premium: float,
    spot: float | None,
    short_margin_pct: float,
) -> tuple[float, float, float]:
    has_short = any(leg.side < 0 for leg in fills)
    if not has_short:
        required = max(entry_premium, 0.0)
        return required, max(required - entry_premium, 0.0), required

    if _is_vertical_spread(fills):
        long_leg = fills[0] if fills[0].side > 0 else fills[1]
        short_leg = fills[1] if fills[0].side > 0 else fills[0]
        is_debit_vertical = (
            long_leg.right == "call" and long_leg.strike <= short_leg.strike
        ) or (long_leg.right == "put" and long_leg.strike >= short_leg.strike)
        if is_debit_vertical and entry_premium > 0:
            return entry_premium, 0.0, entry_premium
        qty = float(short_leg.lots) * float(short_leg.lot_size)
        width = abs(long_leg.strike - short_leg.strike)
        spread_width_notional = width * qty
        net_credit = -entry_premium
        max_loss = max(spread_width_notional - net_credit, 0.0)
        margin_locked = max(max_loss - entry_premium, 0.0)
        denom = max_loss if max_loss > 0 else spread_width_notional
        return max_loss, margin_locked, denom

    short_margin = 0.0
    long_debit = 0.0
    for leg in fills:
        leg_prem = _leg_notional(leg.entry_price, leg.lots, leg.lot_size)
        if leg.side < 0:
            ref_spot = (
                float(spot)
                if spot is not None and math.isfinite(spot) and spot > 0
                else leg.strike
            )
            underlying_notional = ref_spot * float(leg.lots) * float(leg.lot_size)
            short_margin += short_margin_pct * underlying_notional + leg_prem
        else:
            long_debit += leg_prem
    required = short_margin + long_debit
    margin_locked = max(required - entry_premium, 0.0)
    return required, margin_locked, required


def _entry_costs(fills: list[LegFill], cost_model: OptionCostModel) -> float:
    total = 0.0
    for leg in fills:
        action: OptionAction = "buy" if leg.side > 0 else "sell"
        notional = _leg_notional(leg.entry_price, leg.lots, leg.lot_size)
        total += cost_model.leg_cost(
            action=action,
            premium_notional=notional,
            at_expiry=False,
            is_long_holder=leg.side > 0,
        )
    return total


def _reconstruct_raw_close(frame: pd.DataFrame) -> pd.Series:
    close = pd.to_numeric(frame["close"], errors="coerce").astype(float)
    if "stock_splits" not in frame.columns:
        return close
    if "split_factor" in frame.columns:
        sf = pd.to_numeric(frame["split_factor"], errors="coerce").fillna(1.0)
        if not bool((sf == 1.0).all()):
            return close
    splits = (
        pd.to_numeric(frame["stock_splits"], errors="coerce").fillna(0.0).astype(float)
    )
    ratios = splits.where(splits > 0.0, 1.0)
    rev = ratios.iloc[::-1].cumprod().iloc[::-1]
    future_mult = rev.shift(-1, fill_value=1.0)
    return close * future_mult


def _fetcher_is_unadjusted(fetcher: object) -> bool:
    seen: set[int] = set()
    cur: object | None = fetcher
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        auto_adj = getattr(cur, "auto_adjust", None)
        if isinstance(auto_adj, bool):
            return not auto_adj
        cur = (
            getattr(cur, "primary", None)
            or getattr(cur, "inner", None)
            or getattr(cur, "_fetcher", None)
        )
    return False


def _resolve_entry_expression(cfg: OptionsBacktestConfig) -> str:
    if cfg.screen_criterion:
        key = cfg.screen_criterion.strip().lower()
        if key not in CRITERION_EXPRS:
            raise ValueError(
                f"unknown screen criterion {cfg.screen_criterion!r}; expected one of "
                f"{', '.join(sorted(CRITERION_EXPRS))}"
            )
        return CRITERION_EXPRS[key]
    return cfg.entry_expr or "true"


def _trading_days(
    start: date,
    end: date,
    trading_day: Callable[[date], bool] = is_trading_day,
) -> list[date]:
    days: list[date] = []
    cursor = start
    while cursor <= end:
        if trading_day(cursor):
            days.append(cursor)
        cursor += timedelta(days=1)
    return days


def _default_chain_loader(
    day: date, symbols: set[str], *, refresh: bool = False
) -> dict[str, OptionChain]:
    return load_bhavcopy_chains(day, symbols=symbols, refresh=refresh)


def _liquidity_ok(contract: OptionContract, cfg: OptionsBacktestConfig) -> bool:
    if cfg.min_oi > 0 and contract.oi < cfg.min_oi:
        return False
    if cfg.min_volume > 0 and contract.volume < cfg.min_volume:
        return False
    return True


def _open_structure(
    chain: OptionChain,
    structure: StructureSpec,
    *,
    as_of: date,
    cfg: OptionsBacktestConfig,
    warnings: list[str],
) -> list[LegFill] | None:
    fills: list[LegFill] = []
    resolved_strikes: list[float] = []
    for leg in structure.legs:
        expiry = select_expiry(chain, leg.expiry_rule, as_of)
        if expiry is None:
            warnings.append(
                f"{chain.underlying} {as_of}: no expiry for rule {leg.expiry_rule!r}"
            )
            return None
        anchor_strike: float | None = None
        if leg.anchor_leg is not None:
            if not 0 <= leg.anchor_leg < len(resolved_strikes):
                warnings.append(
                    f"{chain.underlying} {as_of}: leg {leg.right} "
                    f"{leg.strike_rule!r} anchors to unresolved leg {leg.anchor_leg}"
                )
                return None
            anchor_strike = resolved_strikes[leg.anchor_leg]
        contract = select_strike(
            chain,
            expiry,
            leg.right,
            leg.strike_rule,
            as_of=as_of,
            anchor_strike=anchor_strike,
        )
        if contract is None:
            warnings.append(
                f"{chain.underlying} {as_of}: no strike for {leg.right} "
                f"{leg.strike_rule!r} exp {expiry}"
            )
            return None
        if not _liquidity_ok(contract, cfg):
            warnings.append(
                f"{chain.underlying} {as_of}: liquidity filter failed for "
                f"{contract.right} {contract.strike:g} {expiry}"
            )
            return None
        raw = _mark_price(contract)
        if raw is None or raw <= 0:
            warnings.append(
                f"{chain.underlying} {as_of}: no price for "
                f"{contract.right} {contract.strike:g} {expiry}"
            )
            return None
        if (
            contract.lot_size is None
            or not math.isfinite(contract.lot_size)
            or contract.lot_size <= 0
        ):
            warnings.append(
                f"{chain.underlying} {as_of}: missing verified lot_size for "
                f"{contract.right} {contract.strike:g} {expiry}; entry skipped"
            )
            return None
        lot_size = float(contract.lot_size)
        slipped = _slip_price(raw, leg.side, cfg.slippage_pct, opening=True)
        fills.append(
            LegFill(
                right=leg.right,
                strike=float(contract.strike),
                expiry=expiry,
                side=leg.side,
                lots=leg.lots,
                lot_size=lot_size,
                entry_price=slipped,
                exit_price=None,
                entry_iv=contract.iv,
            )
        )
        resolved_strikes.append(float(contract.strike))
    return fills


def _mark_legs(
    pos: _OpenPosition,
    chain: OptionChain | None,
    *,
    as_of: date,
    underlying_close: float | None,
    carry: Mapping[tuple[str, float, date], float],
) -> tuple[list[float], dict[tuple[str, float, date], float], bool]:
    marks: list[float] = []
    updated = dict(carry)
    fresh = True
    for leg in pos.legs:
        key = (leg.right, leg.strike, leg.expiry)
        contract = _find_contract(
            chain, right=leg.right, strike=leg.strike, expiry=leg.expiry
        )
        px = _mark_price(contract)
        if px is None and leg.expiry <= as_of:
            spot = chain.spot if chain is not None else None
            if spot is not None and math.isfinite(spot) and spot > 0:
                px = _intrinsic(leg.right, leg.strike, float(spot))
            elif underlying_close is not None and math.isfinite(underlying_close):
                px = _intrinsic(leg.right, leg.strike, underlying_close)
        if px is None:
            fresh = False
            px = updated.get(key)
        if px is None:
            px = leg.entry_price
        else:
            updated[key] = px
        marks.append(float(px))
    return marks, updated, fresh


def _expiry_settlement_marks(
    pos: _OpenPosition,
    chain: OptionChain | None,
    *,
    as_of: date,
    underlying_close: float | None,
    marks: list[float],
) -> tuple[list[float], list[bool], bool]:
    settled = list(marks)
    carried_legs = [False] * len(pos.legs)
    used_underlying_close = False
    spot = chain.spot if chain is not None else None
    spot_ok = spot is not None and math.isfinite(spot) and spot > 0
    close_ok = (
        underlying_close is not None
        and math.isfinite(underlying_close)
        and underlying_close > 0
    )
    for index, leg in enumerate(pos.legs):
        contract = _find_contract(
            chain, right=leg.right, strike=leg.strike, expiry=leg.expiry
        )
        if leg.expiry > as_of:
            if _mark_price(contract) is None:
                carried_legs[index] = True
            continue
        settle = contract.settle if contract is not None else None
        if settle is not None and math.isfinite(settle) and settle >= 0:
            settled[index] = float(settle)
            continue
        if spot_ok and spot is not None:
            settled[index] = _intrinsic(leg.right, leg.strike, float(spot))
            continue
        if close_ok and underlying_close is not None:
            settled[index] = _intrinsic(leg.right, leg.strike, underlying_close)
            used_underlying_close = True
            continue
        if _mark_price(contract) is None:
            carried_legs[index] = True
    return settled, carried_legs, used_underlying_close


def _close_position(
    pos: _OpenPosition,
    marks: list[float],
    *,
    exit_date: date,
    exit_reason: ExitReason,
    cfg: OptionsBacktestConfig,
    cost_model: OptionCostModel,
    at_expiry: bool = False,
    carried_exit: bool = False,
    carried_legs: Sequence[bool] | None = None,
    exit_delayed: bool = False,
) -> OptionPositionTrade:
    closed_legs: list[LegFill] = []
    exit_costs = 0.0
    any_carried = carried_exit or (
        bool(any(carried_legs)) if carried_legs is not None else False
    )
    for idx, (leg, mark) in enumerate(zip(pos.legs, marks, strict=True)):
        leg_at_expiry = at_expiry and leg.expiry <= exit_date
        if leg_at_expiry:
            exit_px = mark
        else:
            exit_px = _slip_price(mark, leg.side, cfg.slippage_pct, opening=False)
        action: OptionAction = "sell" if leg.side > 0 else "buy"
        notional = _leg_notional(exit_px, leg.lots, leg.lot_size)
        leg_carried = (
            bool(carried_legs[idx]) if carried_legs is not None else carried_exit
        )
        intrinsic_notional: float | None = None
        if leg_at_expiry:
            intrinsic_notional = 0.0 if leg_carried else notional
        exit_costs += cost_model.leg_cost(
            action=action,
            premium_notional=notional,
            at_expiry=leg_at_expiry,
            is_long_holder=leg.side > 0,
            intrinsic_notional=intrinsic_notional,
        )
        closed_legs.append(replace(leg, exit_price=exit_px))

    exit_premium = _signed_premium(closed_legs, use_exit=True)
    raw_pnl = exit_premium - pos.entry_premium
    pnl = raw_pnl - pos.entry_costs - exit_costs
    denom = (
        pos.capital_at_risk
        if pos.capital_at_risk > 0
        else (pos.gross_premium if pos.gross_premium > 0 else 1.0)
    )
    return_pct = (pnl / denom) * 100.0
    details: dict[str, object] = {
        "signal_date": pos.signal_date.isoformat(),
        "entry_costs": pos.entry_costs,
        "exit_costs": exit_costs,
        "capital_at_risk": pos.capital_at_risk,
        "margin_reserved": pos.margin_locked,
        "hold_days": pos.hold_days,
    }
    if any_carried:
        details["exit_mark"] = "carried"
    if exit_delayed:
        details["exit_delayed"] = True
    if exit_reason == "exit_expr" and pos.pending_exit_date is not None:
        details["exit_signal_date"] = pos.pending_exit_date.isoformat()
    return OptionPositionTrade(
        symbol=pos.symbol,
        structure=pos.structure,
        entry_date=pos.entry_date,
        exit_date=exit_date,
        legs=tuple(closed_legs),
        entry_premium=pos.entry_premium,
        exit_premium=exit_premium,
        pnl=pnl,
        return_pct=return_pct,
        exit_reason=exit_reason,
        passed_filter=True,
        details=details,
    )


def _check_exit(
    pos: _OpenPosition,
    marks: list[float],
    *,
    day: date,
    exit_signal: bool,
    cfg: OptionsBacktestConfig,
    fresh: bool = True,
) -> tuple[ExitReason, bool] | None:
    nearest_expiry = min(leg.expiry for leg in pos.legs)
    dte = (nearest_expiry - day).days

    if dte <= 0:
        return "expiry", True

    if day <= pos.entry_date:
        return None

    if fresh:
        mark_premium = _mtm_premium(pos.legs, marks)
        ret = _position_return_pct(pos.entry_premium, mark_premium, pos.capital_at_risk)
        if cfg.stop_pct is not None and ret <= -abs(cfg.stop_pct):
            return "stop", False
        if cfg.target_pct is not None and ret >= abs(cfg.target_pct):
            return "target", False

    if pos.deferred_exit_reason is not None:
        return pos.deferred_exit_reason, False
    if dte <= cfg.exit_dte:
        return "dte", False
    if exit_signal:
        return "exit_expr", False
    if cfg.max_hold is not None and pos.hold_days >= cfg.max_hold:
        return "time", False
    return None


def run_options_position_backtest(
    cfg: OptionsBacktestConfig,
    *,
    chain_loader: ChainLoader | None = None,
    price_fetcher: PriceFetcher | None = None,
    panel: pd.DataFrame | None = None,
    trading_day: Callable[[date], bool] = is_trading_day,
) -> OptionsBacktestResult:
    if cfg.end < cfg.start:
        raise ValueError("end must be on or after start")
    if cfg.market != "india":
        raise ValueError(
            "options position backtest currently supports market=india only"
        )

    structure = build_structure(
        cfg.structure,
        strike_rule=cfg.strike_rule,
        expiry_rule=cfg.expiry_rule,
        width_pct=cfg.width_pct,
        lots=cfg.lots,
    )
    cost_model = build_option_cost_model(
        cfg.cost_model, commission_per_order=cfg.commission_per_order
    )
    entry_expr = _resolve_entry_expression(cfg)
    try:
        entry_ast = parse(entry_expr)
    except PineError as exc:
        raise ValueError(f"invalid entry expression: {exc}") from exc
    exit_ast = None
    if cfg.exit_expr:
        try:
            exit_ast = parse(cfg.exit_expr)
        except PineError as exc:
            raise ValueError(f"invalid exit expression: {exc}") from exc

    symbols = tuple(
        tv_to_nse(s, strip_suffix=True) for s in cfg.tickers if s and s.strip()
    )
    if not symbols:
        raise ValueError("at least one ticker is required")
    symbol_set = set(symbols)

    loader: ChainLoader
    if chain_loader is not None:
        loader = chain_loader
    else:

        def loader(day: date, syms: set[str]) -> dict[str, OptionChain]:
            return _default_chain_loader(day, syms, refresh=cfg.refresh)

    fetched_unadjusted = price_fetcher is None
    fetcher = price_fetcher or build_price_fetcher(auto_adjust=False)
    is_unadjusted_source = fetched_unadjusted or _fetcher_is_unadjusted(fetcher)

    lookback = max(
        required_lookback(entry_ast),
        required_lookback(exit_ast) if exit_ast is not None else 0,
    )
    warmup_days = _warmup_days_for_interval(lookback, "1d")
    price_start = cfg.start - timedelta(days=warmup_days)
    yf_by_nse = {sym: tv_to_yf(sym, "india") for sym in symbols}
    fetch_end = max(cfg.end, date.today()) if is_unadjusted_source else cfg.end
    raw_prices = fetcher.fetch(
        list(dict.fromkeys(yf_by_nse.values())), price_start, fetch_end
    )
    end_ts = pd.Timestamp(cfg.end)
    bars_by_tv: dict[str, pd.DataFrame] = {}
    for nse_sym, yf_sym in yf_by_nse.items():
        frame = raw_prices.get(yf_sym, pd.DataFrame())
        if frame is not None and not frame.empty:
            if is_unadjusted_source:
                frame = restore_cached_split_prices(frame).copy()
                if "raw_close" not in frame.columns and "close" in frame.columns:
                    frame["raw_close"] = _reconstruct_raw_close(frame)
                if "adj_close" in frame.columns:
                    frame = apply_full_price_adjustment(frame)
            if fetch_end > cfg.end:
                idx = cast(pd.DatetimeIndex, frame.index)
                cmp_idx = idx.tz_localize(None) if idx.tz is not None else idx
                frame = frame.loc[cmp_idx <= end_ts]
        bars_by_tv[nse_sym] = frame

    opt_fields = referenced_options_fields(entry_ast, exit_ast)
    if opt_fields or cfg.screen_criterion:
        if cfg.screen_criterion:
            opt_fields |= OPTION_EXPRESSION_FIELDS
        join = merge_options_into_bars(
            bars_by_tv, market="india", fields=opt_fields, panel=panel
        )
        bars_by_tv = join.bars_by_tv

    entry_signals: dict[str, pd.Series] = {}
    exit_signals: dict[str, pd.Series] = {}
    warnings: list[str] = []
    for sym, bars in bars_by_tv.items():
        if bars is None or bars.empty:
            warnings.append(f"{sym}: no underlying price history")
            continue
        try:
            entry_signals[sym] = evaluate(entry_ast, bars).fillna(False).astype(bool)
        except PineError as exc:
            warnings.append(f"{sym}: entry eval failed: {exc}")
            entry_signals[sym] = pd.Series(False, index=bars.index)
        if exit_ast is not None:
            try:
                exit_signals[sym] = evaluate(exit_ast, bars).fillna(False).astype(bool)
            except PineError as exc:
                warnings.append(f"{sym}: exit eval failed: {exc}")
                exit_signals[sym] = pd.Series(False, index=bars.index)

    days = _trading_days(cfg.start, cfg.end, trading_day=trading_day)
    open_positions: dict[str, _OpenPosition] = {}
    pending_entries: dict[str, date] = {}
    carry_marks: dict[str, dict[tuple[str, float, date], float]] = {}
    trades: list[OptionPositionTrade] = []
    equity_points: list[tuple[date, float]] = []
    cash = float(cfg.initial_capital)
    last_day_chains: dict[str, OptionChain] = {}

    def _underlying_close(sym: str, day: date) -> float | None:
        bars = bars_by_tv.get(sym)
        if bars is None or bars.empty:
            return None
        col = (
            "raw_close"
            if "raw_close" in bars.columns
            else ("unadjusted_close" if "unadjusted_close" in bars.columns else "close")
        )
        if col not in bars.columns:
            return None
        ts = pd.Timestamp(day)
        if ts in bars.index:
            val = float(bars[col].loc[ts])
            if math.isfinite(val):
                return val
        day_labels = cast(pd.DatetimeIndex, bars.index).normalize()
        day_rows = bars[day_labels == ts.normalize()]
        if day_rows.empty:
            return None
        val = float(day_rows.iloc[-1][col])
        return val if math.isfinite(val) else None

    def _signal_on(sym: str, day: date, series_map: dict[str, pd.Series]) -> bool:
        series = series_map.get(sym)
        if series is None or series.empty:
            return False
        ts = pd.Timestamp(day)
        if ts in series.index:
            return bool(series.loc[ts])
        day_rows = series[
            cast(pd.DatetimeIndex, series.index).normalize() == ts.normalize()
        ]
        if day_rows.empty:
            return False
        return bool(day_rows.iloc[-1])

    def _available_buying_power() -> float:
        locked = sum(pos.margin_locked for pos in open_positions.values())
        short_mtm_loss = sum(
            max(0.0, pos.entry_premium - pos.last_mark_premium)
            for pos in open_positions.values()
            if any(leg.side < 0 for leg in pos.legs)
            and not _is_vertical_spread(pos.legs)
        )
        return cash - locked - short_mtm_loss

    def _open_equity() -> float:
        total = cash
        for pos in open_positions.values():
            total += pos.last_mark_premium
        return total

    for day in days:
        try:
            chains = loader(day, symbol_set)
        except Exception as exc:
            LOG.warning("options chain unavailable for %s: %s", day, exc)
            warnings.append(f"{day}: chain load failed ({exc})")
            chains = {}

        last_day_chains = dict(chains)

        day_marks: dict[str, tuple[list[float], bool]] = {}
        for sym, pos in open_positions.items():
            u_close = _underlying_close(sym, day)
            chain = chains.get(sym)
            marks, carry_marks[sym], fresh = _mark_legs(
                pos,
                chain,
                as_of=day,
                underlying_close=u_close,
                carry=carry_marks.get(sym, {}),
            )
            pos.last_mark_premium = _mtm_premium(pos.legs, marks)
            day_marks[sym] = (marks, fresh)

        for sym, signal_date in list(pending_entries.items()):
            if sym in open_positions:
                del pending_entries[sym]
                continue
            chain = chains.get(sym)
            if chain is None:
                warnings.append(
                    f"{sym}: no chain on {day}; entry from {signal_date} dropped"
                )
                del pending_entries[sym]
                continue
            fills = _open_structure(
                chain, structure, as_of=day, cfg=cfg, warnings=warnings
            )
            if fills is None:
                del pending_entries[sym]
                continue
            entry_premium = _signed_premium(fills)
            gross = sum(
                abs(_leg_notional(leg.entry_price, leg.lots, leg.lot_size))
                for leg in fills
            )
            entry_costs = _entry_costs(fills, cost_model)
            spot_ref = (
                chain.spot if chain.spot is not None else _underlying_close(sym, day)
            )
            required_capital, margin_locked, capital_at_risk = (
                _position_capital_requirements(
                    fills,
                    entry_premium=entry_premium,
                    spot=spot_ref,
                    short_margin_pct=cfg.short_margin_pct,
                )
            )
            required_bp = required_capital + entry_costs
            available_bp = _available_buying_power()
            if required_bp > available_bp + 1e-9:
                warnings.append(
                    f"{sym} {day}: insufficient buying power "
                    f"(required {required_bp:.2f}, available {available_bp:.2f}); "
                    "entry skipped"
                )
                del pending_entries[sym]
                continue
            cash -= entry_premium + entry_costs
            open_positions[sym] = _OpenPosition(
                symbol=sym,
                structure=structure.name,
                signal_date=signal_date,
                entry_date=day,
                legs=fills,
                entry_premium=entry_premium,
                gross_premium=gross,
                capital_at_risk=capital_at_risk if capital_at_risk > 0 else gross,
                entry_costs=entry_costs,
                margin_locked=margin_locked,
                hold_days=0,
                last_mark_premium=entry_premium,
            )
            carry_marks[sym] = {
                (leg.right, leg.strike, leg.expiry): leg.entry_price for leg in fills
            }
            del pending_entries[sym]

        for sym, pos in list(open_positions.items()):
            u_close = _underlying_close(sym, day)
            chain = chains.get(sym)
            if sym in day_marks:
                marks, fresh = day_marks[sym]
            else:
                marks, carry_marks[sym], fresh = _mark_legs(
                    pos,
                    chain,
                    as_of=day,
                    underlying_close=u_close,
                    carry=carry_marks.get(sym, {}),
                )
                pos.last_mark_premium = _mtm_premium(pos.legs, marks)
            if day > pos.entry_date:
                pos.hold_days += 1

            exit_due = pos.pending_exit_date is not None and pos.pending_exit_date < day
            decision = _check_exit(
                pos,
                marks,
                day=day,
                exit_signal=exit_due,
                cfg=cfg,
                fresh=fresh,
            )
            if decision is not None:
                reason, at_expiry = decision
                if not at_expiry and not fresh:
                    if pos.deferred_exit_reason is None:
                        pos.deferred_exit_reason = reason
                    warnings.append(
                        f"{sym}: {reason} exit on {day} deferred; no live option quote"
                    )
                else:
                    carried_legs: list[bool] | None = None
                    if at_expiry:
                        marks, carried_legs, used_underlying_close = (
                            _expiry_settlement_marks(
                                pos,
                                chain,
                                as_of=day,
                                underlying_close=u_close,
                                marks=marks,
                            )
                        )
                        if used_underlying_close and not is_unadjusted_source:
                            warnings.append(
                                f"{sym}: chain spot unavailable on expiry {day}; "
                                "intrinsic fallback used potentially adjusted underlying close"
                            )
                    carried_exit = bool(carried_legs and any(carried_legs))
                    if carried_exit:
                        warnings.append(
                            f"{sym}: no settle price, chain spot, or underlying "
                            f"close on expiry {day}; settled at the last known mark"
                        )
                    trade = _close_position(
                        pos,
                        marks,
                        exit_date=day,
                        exit_reason=reason,
                        cfg=cfg,
                        cost_model=cost_model,
                        at_expiry=at_expiry,
                        carried_exit=carried_exit,
                        carried_legs=carried_legs,
                        exit_delayed=pos.deferred_exit_reason is not None
                        and not at_expiry,
                    )
                    trades.append(trade)
                    cash += trade.exit_premium - float(trade.details["exit_costs"])
                    del open_positions[sym]
                    carry_marks.pop(sym, None)
                    continue

            if (
                exit_ast is not None
                and pos.pending_exit_date is None
                and _signal_on(sym, day, exit_signals)
            ):
                pos.pending_exit_date = day

        for sym in symbols:
            if sym in open_positions or sym in pending_entries:
                continue
            if _signal_on(sym, day, entry_signals):
                pending_entries[sym] = day

        equity_points.append((day, _open_equity()))

    if open_positions:
        last_day = days[-1] if days else cfg.end
        for sym, pos in list(open_positions.items()):
            chain = last_day_chains.get(sym)
            u_close = _underlying_close(sym, last_day)
            marks, _, fresh = _mark_legs(
                pos,
                chain,
                as_of=last_day,
                underlying_close=u_close,
                carry=carry_marks.get(sym, {}),
            )
            pos.last_mark_premium = _mtm_premium(pos.legs, marks)
            if not fresh:
                warnings.append(
                    f"{sym}: open at end of window ({last_day}) with no live option quote; "
                    "retained in terminal MTM equity without closing"
                )
                continue
            trade = _close_position(
                pos,
                marks,
                exit_date=last_day,
                exit_reason="end",
                cfg=cfg,
                cost_model=cost_model,
                at_expiry=False,
                carried_exit=False,
            )
            trades.append(trade)
            cash += trade.exit_premium - float(trade.details["exit_costs"])
            del open_positions[sym]
        final_equity = _open_equity()
        if equity_points:
            equity_points[-1] = (equity_points[-1][0], final_equity)
        else:
            equity_points.append((last_day, final_equity))

    if equity_points:
        equity = pd.Series(
            {pd.Timestamp(d): v for d, v in equity_points}, dtype=float
        ).sort_index()
    else:
        equity = pd.Series(dtype=float)

    return OptionsBacktestResult(trades=trades, equity_curve=equity, warnings=warnings)


__all__ = [
    "CRITERION_EXPRS",
    "ChainLoader",
    "OptionsBacktestResult",
    "run_options_position_backtest",
]
