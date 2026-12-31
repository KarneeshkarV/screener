from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import TYPE_CHECKING, Literal, Protocol, cast

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
import pandas as pd

from screener.backtester.costs import corwin_schultz_half_spread
from screener.backtester.data import PriceFetcher, close_series_from_panel
from screener.backtester.fills import (
    FillModel,
    _at_or_above_level,
    _at_or_below_level,
    _nominal_price_ratio,
    _resolve_entry_fill,
    _scaled_price_level,
    _volume_price_ratio,
    is_limit_opening_fill,
)
from screener.backtester.models import BacktestConfig
from screener.backtester.pine import (
    PineError,
    evaluate,
    evaluate_panel,
    panel_index_key,
)
from screener.backtester.portfolio import Portfolio
from screener.backtester.sessions import (
    is_session_last,
    market_timezone,
    session_dates,
)
from screener.backtester.warmup import (
    _history_days_for_interval,
    _warmup_days_for_interval,
)
from screener.ledger import ExitReason

if TYPE_CHECKING:
    from screener.strategies.spec import StrategySpec


class UniverseSpec(Protocol):
    @property
    def tickers(self) -> tuple[str, ...] | None: ...

    @property
    def universe_file(self) -> str | None: ...

    @property
    def membership_windows(self) -> tuple[tuple[str, date, date | None], ...]: ...

    @property
    def dynamic_universe_size(self) -> int | None: ...

    @property
    def max_universe(self) -> int: ...


class LiquidityFilterSpec(Protocol):
    @property
    def min_price(self) -> float | None: ...

    @property
    def min_avg_dollar_volume(self) -> float | None: ...

    @property
    def avg_dollar_volume_window(self) -> int: ...


@dataclass(frozen=True)
class PendingEntryOrder:
    ticker: str
    signal_idx: int
    rank: int
    signal_date: date | datetime


def _bar_label(ts, cfg: BacktestConfig) -> date | datetime:
    if cfg.interval == "1d":
        if isinstance(ts, pd.Timestamp):
            return ts.date()
        if isinstance(ts, datetime):
            return ts.date()
        if isinstance(ts, date):
            return ts
        return pd.Timestamp(ts).date()
    return pd.Timestamp(ts).to_pydatetime()


def _trailing_liquidity(
    bars: pd.DataFrame, signal_idx: int, window: int = 20
) -> tuple[float, float]:
    if signal_idx < 0 or window <= 0:
        return 0.0, 0.0
    start = max(0, signal_idx - window + 1)
    window_bars = bars.iloc[start : signal_idx + 1]
    if window_bars.empty:
        return 0.0, 0.0
    vol = (
        window_bars["volume"].astype(float)
        if "volume" in window_bars.columns
        else pd.Series(dtype=float)
    )
    adv = float(vol.mean()) if vol.size else 0.0
    close = window_bars["close"].astype(float)
    if close.size < 2:
        sigma = 0.0
    else:
        rets = close.pct_change(fill_method=None).dropna()
        sigma = float(rets.std()) if rets.size else 0.0
    if not np.isfinite(adv):
        adv = 0.0
    if not np.isfinite(sigma):
        sigma = 0.0
    return adv, sigma


@dataclass
class _FrameCache:
    open_arr: np.ndarray
    high_arr: np.ndarray
    low_arr: np.ndarray
    close_arr: np.ndarray
    dividend_arr: np.ndarray | None
    index_i8: np.ndarray | None
    volume_arr: np.ndarray | None
    rets_arr: np.ndarray
    liquidity_by_idx: dict[tuple[int, int], tuple[float, float]] = field(
        default_factory=dict
    )
    liquidity_series: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = field(
        default_factory=dict
    )
    half_spread_s: pd.Series | None = None
    half_spread_arr: np.ndarray | None = None
    session_last: np.ndarray | None = None
    session_labels: np.ndarray | None = None
    sizing_series: dict[tuple[str, int], np.ndarray] = field(default_factory=dict)
    raw_close_arr: np.ndarray | None = None
    dollar_volume_arr: np.ndarray | None = None


def _build_frame_cache(bars: pd.DataFrame) -> _FrameCache:
    close_arr = bars["close"].to_numpy(dtype=float)
    index = bars.index
    index_i8: np.ndarray | None = None
    if (
        isinstance(index, pd.DatetimeIndex)
        and isinstance(index.dtype, np.dtype)
        and np.issubdtype(index.dtype, np.datetime64)
        and index.is_unique
        and index.is_monotonic_increasing
        and not index.hasnans
    ):
        # day_loop compares against Timestamp.value, which is always nanoseconds.
        # Pandas 3 defaults many calendars to datetime64[us]; viewing those as i8
        # without converting would make every searchsorted miss.
        index_i8 = index.as_unit("ns").to_numpy().view("i8")
    rets = np.empty(close_arr.shape[0], dtype=float)
    if rets.shape[0]:
        rets[0] = np.nan
        with np.errstate(divide="ignore", invalid="ignore"):
            rets[1:] = close_arr[1:] / close_arr[:-1] - 1.0
    return _FrameCache(
        open_arr=bars["open"].to_numpy(dtype=float),
        high_arr=bars["high"].to_numpy(dtype=float),
        low_arr=bars["low"].to_numpy(dtype=float),
        close_arr=close_arr,
        dividend_arr=(
            bars["dividend"].to_numpy() if "dividend" in bars.columns else None
        ),
        index_i8=index_i8,
        volume_arr=(
            bars["volume"].to_numpy(dtype=float) if "volume" in bars.columns else None
        ),
        rets_arr=rets,
        raw_close_arr=(
            bars["raw_close"].to_numpy(dtype=float)
            if "raw_close" in bars.columns
            else None
        ),
        dollar_volume_arr=(
            bars["dollar_volume"].to_numpy(dtype=float)
            if "dollar_volume" in bars.columns
            else None
        ),
    )


_PREWARM_BATCH = 1_000


@dataclass
class _RunCaches:
    entry_signals: dict[str, pd.Series | PineError] = field(default_factory=dict)
    exit_signals: dict[str, pd.Series | str] = field(default_factory=dict)
    exit_signal_values: dict[str, np.ndarray] = field(default_factory=dict)
    frames: dict[str, _FrameCache] = field(default_factory=dict)
    market_index: pd.DatetimeIndex | None = None

    def frame(self, ticker: str, bars: pd.DataFrame) -> _FrameCache:
        cache = self.frames.get(ticker)
        if cache is None:
            cache = _build_frame_cache(bars)
            self.frames[ticker] = cache
        return cache

    def entry_signal(
        self, ticker: str, bars: pd.DataFrame, entry_ast
    ) -> pd.Series | PineError:
        cached = self.entry_signals.get(ticker)
        if cached is None:
            try:
                cached = evaluate(entry_ast, bars).rename(None)
            except PineError as exc:
                cached = exc
            self.entry_signals[ticker] = cached
        return cached

    def prewarm_entry_signals(
        self, bars_by_ticker: dict[str, pd.DataFrame], entry_ast
    ) -> None:
        todo = [
            (ticker, bars)
            for ticker, bars in bars_by_ticker.items()
            if ticker not in self.entry_signals
        ]
        for start in range(0, len(todo), _PREWARM_BATCH):
            batch = dict(todo[start : start + _PREWARM_BATCH])
            for ticker, result in evaluate_panel(entry_ast, batch).items():
                if isinstance(result, pd.Series):
                    self.entry_signals[ticker] = pd.Series(
                        result.to_numpy(copy=False),
                        index=batch[ticker].index,
                        copy=False,
                    )

    def store_exit_signal(self, ticker: str, signal: pd.Series) -> pd.Series:
        normalised = signal.fillna(False).astype(bool)
        self.exit_signals[ticker] = normalised
        self.exit_signal_values[ticker] = np.asarray(normalised.to_numpy(), dtype=bool)
        return normalised

    def prewarm_exit_signals(
        self,
        bars_by_ticker: dict[str, pd.DataFrame],
        exit_ast,
        *,
        evaluated: dict[str, pd.Series | np.ndarray | PineError] | None = None,
    ) -> None:
        if exit_ast is None:
            return
        results = (
            evaluated
            if evaluated is not None
            else evaluate_panel(exit_ast, bars_by_ticker)
        )
        for ticker, result in results.items():
            if ticker in self.exit_signals:
                continue
            if isinstance(result, PineError):
                self.exit_signals[ticker] = f"exit eval failed: {result}"
                continue
            if isinstance(result, np.ndarray):
                bars = bars_by_ticker[ticker]
                values = (
                    result if result.dtype == bool else np.asarray(result, dtype=bool)
                )
                series = pd.Series(values, index=bars.index, dtype=bool, copy=False)
                self.exit_signals[ticker] = series
                self.exit_signal_values[ticker] = values
                continue
            self.store_exit_signal(ticker, result)


def _liquidity_series(
    frame_cache: _FrameCache, window: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    if window < 2 or frame_cache.close_arr.size < window:
        return None
    cached = frame_cache.liquidity_series.get(window)
    if cached is not None:
        return cached
    vol = frame_cache.volume_arr
    if vol is None:
        return None
    valid_volume = ~np.isnan(vol)
    vol_sum = sliding_window_view(np.where(valid_volume, vol, 0.0), window).sum(axis=1)
    count = sliding_window_view(valid_volume, window).sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        adv = np.where(count > 0, vol_sum / count, 0.0)
    rets = sliding_window_view(frame_cache.rets_arr[1:], window - 1)
    sigma = pd.DataFrame(rets, copy=False).std(axis=1).to_numpy(dtype=float)
    missing = np.isnan(frame_cache.close_arr) | np.isnan(frame_cache.rets_arr)
    missing[0] = np.isnan(frame_cache.close_arr[0])
    exact = np.asarray(~sliding_window_view(missing, window).any(axis=1))
    series = (adv, sigma, exact)
    frame_cache.liquidity_series[window] = series
    return series


def _cached_trailing_liquidity(
    frame_cache: _FrameCache,
    bars: pd.DataFrame,
    signal_idx: int,
    window: int = 20,
) -> tuple[float, float]:
    if signal_idx < 0 or window <= 0:
        return 0.0, 0.0
    memo = frame_cache.liquidity_by_idx
    cached = memo.get((signal_idx, window))
    if cached is not None:
        return cached
    start = max(0, signal_idx - window + 1)
    series = _liquidity_series(frame_cache, window)
    if series is not None and signal_idx - window + 1 >= 0:
        adv_s, sigma_s, exact = series
        j = signal_idx - window + 1
        if j < exact.size and exact[j]:
            adv = float(adv_s[j])
            sigma = float(sigma_s[j])
            result = (
                adv if np.isfinite(adv) else 0.0,
                sigma if np.isfinite(sigma) else 0.0,
            )
            memo[(signal_idx, window)] = result
            return result
    close_win = frame_cache.close_arr[start : signal_idx + 1]
    if close_win.size == 0:
        result = (0.0, 0.0)
    elif np.isnan(close_win).any():
        result = _trailing_liquidity(bars, signal_idx, window)
    else:
        vol = (
            frame_cache.volume_arr[start : signal_idx + 1]
            if frame_cache.volume_arr is not None
            else np.empty(0, dtype=float)
        )
        if vol.size:
            valid_volume = ~np.isnan(vol)
            count = int(valid_volume.sum())
            adv = (
                float(np.where(valid_volume, vol, 0.0).sum() / count) if count else 0.0
            )
        else:
            adv = 0.0
        if close_win.size < 2:
            sigma = 0.0
        else:
            rets = frame_cache.rets_arr[start + 1 : signal_idx + 1]
            rets = rets[~np.isnan(rets)]
            sigma = float(pd.Series(rets, copy=False).std()) if rets.size else 0.0
        if not np.isfinite(adv):
            adv = 0.0
        if not np.isfinite(sigma):
            sigma = 0.0
        result = (adv, sigma)
    memo[(signal_idx, window)] = result
    return result


def _passes_entry_filters(
    bars: pd.DataFrame,
    as_of_ts: pd.Timestamp,
    cfg: BacktestConfig,
    *,
    frame_cache: _FrameCache | None = None,
) -> tuple[bool, str | None]:
    pos = int(bars.index.searchsorted(as_of_ts, side="right"))
    if pos <= 0:
        return False, "no history"
    if frame_cache is not None:
        close = float(frame_cache.close_arr[pos - 1])
    else:
        close = float(bars["close"].iloc[pos - 1])
    if not np.isfinite(close):
        return False, f"price filter requires a finite close (close={close:.4f})"
    if cfg.min_price is None and cfg.min_avg_dollar_volume is None:
        return True, None
    if cfg.min_price is not None:
        if frame_cache is not None and frame_cache.raw_close_arr is not None:
            raw_val = float(frame_cache.raw_close_arr[pos - 1])
            filter_price = raw_val if np.isfinite(raw_val) else close
        elif "raw_close" in bars.columns:
            raw_val = float(bars["raw_close"].iloc[pos - 1])
            filter_price = raw_val if np.isfinite(raw_val) else close
        else:
            filter_price = close
        min_price = float(cfg.min_price)
        if (
            not np.isfinite(filter_price)
            or not np.isfinite(min_price)
            or filter_price < min_price
        ):
            return False, (
                "price filter requires finite close and min_price "
                f"(close={filter_price:.4f}, min_price={min_price})"
            )
    if cfg.min_avg_dollar_volume is not None:
        window = max(int(cfg.avg_dollar_volume_window), 1)
        start = max(0, pos - window)
        tail = bars.iloc[start:pos]
        if tail.empty:
            return False, "no volume history"
        turnover = (
            tail["dollar_volume"]
            if "dollar_volume" in tail.columns
            else tail["close"] * tail["volume"]
        )
        adv = float(turnover.mean())
        if not np.isfinite(adv) or adv < cfg.min_avg_dollar_volume:
            return False, f"adv {adv:.0f} < {cfg.min_avg_dollar_volume}"
    return True, None


@dataclass
class _SlotState:
    ticker: str
    entry_idx: int
    entry_date: date | datetime
    entry_fill: float
    signal_date: date | datetime
    rank: int
    stop_ref: float | None
    target_ref: float | None
    hold_limit_idx: int
    peak: float
    exit_signal: pd.Series | None
    adv_shares: float = 0.0
    sigma_daily: float = 0.0
    half_spread: float = 0.0
    partial_targets: tuple[float, ...] = ()
    partial_fractions: tuple[float, ...] = ()
    partial_fired: list[bool] = field(default_factory=list)
    target_levels: tuple[tuple[float, int], ...] = ()
    frame_cache: _FrameCache | None = None
    exit_signal_values: np.ndarray | None = None
    session_last: np.ndarray | None = None
    session_labels: np.ndarray | None = None
    entry_shares: float | None = None
    nominal_ratio: float = 1.0
    rank_exit: bool = False
    entry_at_open: bool = True
    exit_expr_pending: bool = False
    quote_gap: bool = False
    sell_bar: int = -1
    sell_remaining: float = math.inf
    sell_restriction: str | None = None
    pending_exit: ExitReason | None = None
    partial_remaining: dict[int, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.target_levels:
            return
        levels = [(price, tier) for tier, price in enumerate(self.partial_targets)]
        if self.target_ref is not None:
            levels.append((self.target_ref, -1))
        self.target_levels = tuple(sorted(levels))


def _half_spread_at_signal(
    bars: pd.DataFrame,
    signal_idx: int,
    cfg: BacktestConfig,
    frame_cache: _FrameCache | None = None,
) -> float:
    if not cfg.spread_proxy:
        return 0.0
    if signal_idx < 0 or signal_idx >= len(bars):
        return 0.0
    if "high" not in bars.columns or "low" not in bars.columns:
        return 0.0
    if frame_cache is not None and frame_cache.half_spread_arr is not None:
        try:
            value = float(frame_cache.half_spread_arr[signal_idx])
        except (TypeError, ValueError, IndexError):
            return 0.0
        if not np.isfinite(value) or value < 0.0:
            return 0.0
        return value
    series: pd.Series | None = None
    if frame_cache is not None and frame_cache.half_spread_s is not None:
        series = frame_cache.half_spread_s
    else:
        try:
            series = corwin_schultz_half_spread(bars["high"], bars["low"])
        except (TypeError, ValueError):
            return 0.0
        if frame_cache is not None:
            frame_cache.half_spread_s = series
            try:
                frame_cache.half_spread_arr = series.to_numpy(dtype=float)
            except (TypeError, ValueError):
                frame_cache.half_spread_arr = None
    try:
        value = float(series.iloc[signal_idx])
    except (TypeError, ValueError, IndexError):
        return 0.0
    if not np.isfinite(value) or value < 0.0:
        return 0.0
    return value


def _make_slot_state(
    ticker: str,
    bars: pd.DataFrame,
    signal_idx: int,
    cfg: BacktestConfig,
    exit_ast,
    rank: int,
    fill_model: FillModel | None = None,
    caches: _RunCaches | None = None,
    entry_budget: float | None = None,
    limit_bar_idx: int | None = None,
) -> tuple[_SlotState | None, str | None]:
    fills = fill_model if fill_model is not None else FillModel(cfg)
    frame_cache = caches.frame(ticker, bars) if caches is not None else None
    effective_limit_bar_idx = limit_bar_idx
    if effective_limit_bar_idx is None and cfg.entry_order_type == "limit":
        resolved_idx, _resolved_ref, resolved_warn = _resolve_entry_fill(
            bars, signal_idx, cfg, frame_cache, None
        )
        if resolved_idx is None:
            return None, resolved_warn
        effective_limit_bar_idx = resolved_idx
    target_entry_idx = (
        effective_limit_bar_idx
        if effective_limit_bar_idx is not None
        else signal_idx + 1
    )
    liq_idx = max(signal_idx, target_entry_idx - 1)
    if fills.needs_liquidity_inputs or cfg.max_volume_participation is not None:
        adv_shares, sigma_daily = (
            _cached_trailing_liquidity(frame_cache, bars, liq_idx)
            if frame_cache is not None
            else _trailing_liquidity(bars, liq_idx)
        )
    else:
        adv_shares, sigma_daily = 0.0, 0.0
    half_spread = _half_spread_at_signal(bars, liq_idx, cfg, frame_cache)
    quote = fills.resolve_entry_quote(
        bars,
        signal_idx,
        budget=entry_budget,
        adv_shares=adv_shares,
        sigma_daily=sigma_daily,
        half_spread=half_spread,
        arrays=frame_cache,
        limit_bar_idx=effective_limit_bar_idx,
    )
    entry_idx = quote.entry_idx
    entry_ref = quote.entry_ref
    entry_fill = quote.entry_fill
    entry_shares = quote.shares
    if (
        entry_idx is None
        or entry_ref is None
        or entry_fill is None
        or (quote.warning is not None and entry_shares <= 0.0)
    ):
        return None, quote.warning
    session_last = None
    session_labels = None
    if cfg.intraday_only:
        if frame_cache is not None and frame_cache.session_last is not None:
            session_last = frame_cache.session_last
            session_labels = frame_cache.session_labels
        else:
            bar_index = cast(pd.DatetimeIndex, bars.index)
            market_tz = market_timezone(cfg.market)
            session_last = is_session_last(
                bar_index,
                market_tz,
                caches.market_index if caches is not None else None,
            )
            session_labels = session_dates(bar_index, market_tz)
            if frame_cache is not None:
                frame_cache.session_last = session_last
                frame_cache.session_labels = session_labels
        if session_last[entry_idx]:
            return None, "entry skipped: session-last bar (intraday-only)"
    exit_signal = None
    exit_signal_values: np.ndarray | None = None
    if exit_ast is not None:
        cached_exit = caches.exit_signals.get(ticker) if caches is not None else None
        if isinstance(cached_exit, str):
            return None, cached_exit
        if cached_exit is not None:
            exit_signal = cached_exit
            if caches is not None:
                exit_signal_values = caches.exit_signal_values.get(ticker)
        else:
            try:
                raw_exit = evaluate(exit_ast, bars)
            except PineError as exc:
                warn = f"exit eval failed: {exc}"
                if caches is not None:
                    caches.exit_signals[ticker] = warn
                return None, warn
            if caches is not None:
                exit_signal = caches.store_exit_signal(ticker, raw_exit)
                exit_signal_values = caches.exit_signal_values[ticker]
            else:
                exit_signal = raw_exit.fillna(False).astype(bool)
        if exit_signal_values is None and exit_signal is not None:
            exit_signal_values = np.asarray(exit_signal.to_numpy(), dtype=bool)
            if caches is not None:
                caches.exit_signal_values[ticker] = exit_signal_values
    stop_ref = _stop_level(entry_ref, cfg.stop_loss) if cfg.stop_loss else None
    target_ref = _target_level(entry_fill, cfg.take_profit) if cfg.take_profit else None
    partial_targets = tuple(
        _target_level(entry_fill, pct) for pct, _frac in cfg.partial_exits
    )
    partial_fractions = tuple(frac for _pct, frac in cfg.partial_exits)
    exit_adv_shares = (
        adv_shares * _volume_price_ratio(bars, liq_idx, frame_cache)
        if fills.needs_liquidity_inputs and adv_shares > 0.0
        else adv_shares
    )
    return (
        _SlotState(
            ticker=ticker,
            entry_idx=entry_idx,
            entry_date=_bar_label(bars.index[entry_idx], cfg),
            entry_fill=entry_fill,
            signal_date=_bar_label(bars.index[signal_idx], cfg),
            rank=rank,
            stop_ref=stop_ref,
            target_ref=target_ref,
            hold_limit_idx=entry_idx + cfg.hold,
            peak=entry_ref,
            exit_signal=exit_signal,
            adv_shares=exit_adv_shares,
            sigma_daily=sigma_daily,
            half_spread=half_spread,
            partial_targets=partial_targets,
            partial_fractions=partial_fractions,
            partial_fired=[False] * len(partial_targets),
            frame_cache=frame_cache,
            exit_signal_values=exit_signal_values,
            session_last=session_last,
            session_labels=session_labels,
            entry_shares=(
                entry_shares
                if (
                    fills.needs_liquidity_inputs
                    or cfg.market.lower() == "india"
                    or cfg.max_volume_participation is not None
                )
                else None
            ),
            nominal_ratio=quote.nominal_ratio,
            entry_at_open=(
                cfg.entry_order_type == "moo"
                or (
                    cfg.entry_order_type == "limit"
                    and is_limit_opening_fill(
                        bars, signal_idx, entry_idx, cfg, frame_cache
                    )
                )
            ),
        ),
        None,
    )


def _maybe_credit_dividends(
    portfolio: Portfolio,
    state: _SlotState,
    bars: pd.DataFrame,
    i: int,
    cfg: BacktestConfig,
) -> None:
    if cfg.price_adjustment == "full":
        return
    frame_cache = state.frame_cache
    if frame_cache is not None:
        if frame_cache.dividend_arr is None:
            return
        try:
            div = float(frame_cache.dividend_arr[i])
        except (TypeError, ValueError):
            return
    else:
        if "dividend" not in bars.columns:
            return
        try:
            div = float(bars.iloc[i]["dividend"])
        except (KeyError, TypeError, ValueError):
            return
    if not math.isfinite(div) or div <= 0:
        return
    portfolio.credit_dividends(state.ticker, div)


def refresh_exit_liquidity(
    state: _SlotState,
    bars: pd.DataFrame,
    i: int,
    cfg: BacktestConfig,
    fill_model: FillModel,
) -> None:
    if not fill_model.needs_liquidity_inputs:
        return
    prior = i - 1
    if state.frame_cache is not None:
        raw_adv, state.sigma_daily = _cached_trailing_liquidity(
            state.frame_cache, bars, prior
        )
    else:
        raw_adv, state.sigma_daily = _trailing_liquidity(bars, prior)
    if raw_adv > 0.0:
        ratio_idx = prior if prior >= 0 else i
        volume_ratio = (
            _volume_price_ratio(bars, ratio_idx, state.frame_cache)
            if 0 <= ratio_idx < len(bars)
            else 1.0
        )
        state.adv_shares = raw_adv * volume_ratio
    else:
        state.adv_shares = raw_adv
    if prior >= 0:
        state.half_spread = _half_spread_at_signal(bars, prior, cfg, state.frame_cache)


def _exit_expr_due(state: _SlotState, i: int) -> bool:
    if state.exit_expr_pending:
        return True
    if i <= state.entry_idx or state.exit_signal is None:
        return False
    if state.exit_signal_values is not None:
        return bool(state.exit_signal_values[i - 1])
    return bool(state.exit_signal.iloc[i - 1])


def _target_level(entry_fill: float, pct: float) -> float:
    """Profit-target price for a fractional gain over the entry fill."""
    return _scaled_price_level(entry_fill, pct)


def _stop_level(reference: float, pct: float) -> float:
    """Stop or trailing-stop price for a fractional drawdown from reference."""
    return _scaled_price_level(reference, -pct)


def _fire_partial_exits_at_bar(
    state: _SlotState,
    bars: pd.DataFrame,
    i: int,
    cfg: BacktestConfig,
    portfolio: Portfolio,
    fill_model: FillModel,
    *,
    at_open: bool = False,
) -> None:
    if not at_open or state.target_ref is None:
        if not state.partial_targets or all(state.partial_fired):
            return
    pos = portfolio.get_position(state.ticker)
    if pos is None or pos.shares <= 0:
        return
    frame_cache = state.frame_cache
    if frame_cache is not None:
        bar_open = float(frame_cache.open_arr[i])
        high = float(frame_cache.high_arr[i])
    else:
        bar = bars.iloc[i]
        bar_open = float(bar["open"])
        high = float(bar["high"])
    reach = bar_open if at_open else high
    if not np.isfinite(reach):
        return
    bar_date: date | datetime | None = None
    for target_price, tier_idx in state.target_levels:
        if tier_idx >= 0 and state.partial_fired[tier_idx]:
            continue
        if not _at_or_above_level(reach, target_price):
            break
        pos = portfolio.get_position(state.ticker)
        if pos is None:
            break
        if state.sell_remaining <= 0:
            break
        if bar_date is None:
            bar_date = _bar_label(bars.index[i], cfg)
        if tier_idx == -1:
            fill = fill_model.exit_price(
                reason="target",
                bar_open=bar_open,
                level=target_price,
                shares=min(pos.shares, state.sell_remaining),
                adv_shares=state.adv_shares,
                sigma_daily=state.sigma_daily,
                half_spread=state.half_spread,
            )
            _sell_available(state, bars, i, portfolio, bar_date, fill, "target")
            break
        exit_share_scale = _nominal_price_ratio(
            bars, i, frame_cache, default=pos.share_scale
        )
        desired = state.partial_remaining.get(tier_idx)
        if desired is None:
            desired = portfolio.partial_exit_shares(
                pos.shares,
                state.partial_fractions[tier_idx],
                share_scale=exit_share_scale,
            )
        close_shares = min(desired, state.sell_remaining, pos.shares)
        if cfg.max_exit_volume_participation is not None and portfolio.whole_shares:
            close_shares = portfolio.partial_exit_shares(
                close_shares, 1.0, share_scale=exit_share_scale
            )
        if close_shares <= 0:
            continue
        fill = fill_model.exit_price(
            reason="target",
            bar_open=bar_open,
            level=target_price,
            shares=close_shares,
            adv_shares=state.adv_shares,
            sigma_daily=state.sigma_daily,
            half_spread=state.half_spread,
        )
        fraction = (
            close_shares / pos.shares
            if cfg.max_exit_volume_participation is not None
            else state.partial_fractions[tier_idx]
        )
        sold = portfolio.partial_close(
            ticker=state.ticker,
            exit_date=bar_date,
            exit_price=fill,
            reason="target",
            fraction=fraction,
            share_scale=exit_share_scale,
        )
        state.sell_remaining = (
            0.0
            if math.isclose(state.sell_remaining, sold.shares, rel_tol=1e-12)
            else max(0.0, state.sell_remaining - sold.shares)
        )
        if sold.shares + 1e-9 < desired:
            state.partial_remaining[tier_idx] = desired - sold.shares
        else:
            state.partial_fired[tier_idx] = True
        if state.stop_ref is None or state.stop_ref < state.entry_fill:
            state.stop_ref = state.entry_fill


def _sell_available(
    state: _SlotState,
    bars: pd.DataFrame,
    i: int,
    portfolio: Portfolio,
    day: date | datetime,
    fill: float,
    reason: ExitReason,
) -> bool:
    """Consume the remaining bar capacity once. Unfilled market exits stay pending."""
    position = portfolio.get_position(state.ticker)
    if position is None:
        return True
    if state.sell_remaining >= position.shares:
        portfolio.close(state.ticker, day, fill, reason)
        return True
    if state.sell_remaining > 0:
        scale = _nominal_price_ratio(
            bars, i, state.frame_cache, default=position.share_scale
        )
        portfolio.partial_close(
            state.ticker,
            day,
            fill,
            reason,
            state.sell_remaining / position.shares,
            share_scale=scale,
        )
        state.sell_remaining = 0.0
    if reason not in ("target", "eod"):
        state.pending_exit = reason
    return portfolio.get_position(state.ticker) is None


def _check_exit_at_bar(
    state: _SlotState,
    bars: pd.DataFrame,
    i: int,
    cfg: BacktestConfig,
    fill_model: FillModel,
    shares: float = 0.0,
    *,
    exit_phase: Literal["all", "protection", "remaining"] = "all",
    targets_allowed: bool = True,
) -> tuple[float, ExitReason] | None:
    frame_cache = state.frame_cache
    if frame_cache is not None:
        bar_open = float(frame_cache.open_arr[i])
        high = float(frame_cache.high_arr[i])
        low = float(frame_cache.low_arr[i])
        close = float(frame_cache.close_arr[i])
    else:
        bar = bars.iloc[i]
        bar_open = float(bar["open"])
        high = float(bar["high"])
        low = float(bar["low"])
        close = float(bar["close"])

    trail_ref = (
        _stop_level(state.peak, cfg.trailing_stop) if cfg.trailing_stop else None
    )
    # Stale prices on an ordinary zero-volume bar cannot trip or raise stops.
    price_observed = state.sell_restriction != "zero volume"
    stop_hit = (
        price_observed
        and state.stop_ref is not None
        and _at_or_below_level(low, state.stop_ref)
    )
    target_hit = (
        targets_allowed
        and state.target_ref is not None
        and _at_or_above_level(high, state.target_ref)
    )
    trail_hit = (
        price_observed and trail_ref is not None and _at_or_below_level(low, trail_ref)
    )

    def _sell(
        reason: ExitReason, level: float | None = None, *, at_open: bool = False
    ) -> float:
        return fill_model.exit_price(
            reason=reason,
            bar_open=bar_open,
            level=level,
            close=bar_open if at_open else close,
            shares=shares,
            adv_shares=state.adv_shares,
            sigma_daily=state.sigma_daily,
            half_spread=state.half_spread,
        )

    if exit_phase != "remaining":
        labels = state.session_labels
        if labels is not None and labels[i] != labels[state.entry_idx]:
            return _sell("session", at_open=True), "session"
        if _exit_expr_due(state, i):
            return _sell("exit_expr", at_open=True), "exit_expr"
        if trail_hit and (
            not stop_hit
            or not _at_or_below_level(
                cast(float, trail_ref), cast(float, state.stop_ref)
            )
        ):
            return _sell("trail", trail_ref), "trail"
        if stop_hit:
            return _sell("stop", state.stop_ref), "stop"
    if exit_phase == "protection":
        return None
    if target_hit and state.sell_remaining > 0:
        return _sell("target", state.target_ref), "target"

    if state.rank_exit:
        return _sell("rank"), "rank"

    if price_observed:
        state.peak = max(state.peak, high if targets_allowed else close)

    if state.session_last is not None and state.session_last[i]:
        return _sell("session"), "session"
    if i >= state.hold_limit_idx:
        return _sell("time"), "time"
    return None


_NO_UNIVERSE_MSG = (
    "No universe provided: pass --tickers or --universe-file. The TradingView "
    "current-screener fallback was removed because it injects survivorship bias "
    "(delisted or deleveraged tickers as of the signal date would be silently "
    "excluded)."
)


def _resolve_universe(cfg: UniverseSpec) -> tuple[list[str], list[str]]:
    warnings: list[str] = []
    skip_cap = cfg.dynamic_universe_size is not None or bool(cfg.membership_windows)

    def _cap(tickers: list[str]) -> list[str]:
        if skip_cap:
            return tickers
        max_universe = int(cfg.max_universe)
        if max_universe <= 0 or len(tickers) <= max_universe:
            return tickers
        warnings.append(
            f"capped universe from {len(tickers)} to {max_universe} tickers"
        )
        return tickers[:max_universe]

    if cfg.tickers:
        return _cap(list(cfg.tickers)), warnings
    if cfg.universe_file:
        from screener.universes import read_universe_file

        tickers = read_universe_file(cfg.universe_file, comment_prefixes=("#",))
        return _cap(tickers), warnings
    raise ValueError(_NO_UNIVERSE_MSG)


def strategy_required_lookback(
    strategy: str | StrategySpec | None,
    warnings: list[str] | None = None,
) -> int:
    from screener.strategies.spec import (
        ExpressionStrategySpec,
        resolve_strategy_spec,
    )

    if strategy is None:
        return 0
    try:
        spec = (
            resolve_strategy_spec(strategy) if isinstance(strategy, str) else strategy
        )
    except ValueError as exc:
        if warnings is not None:
            warnings.append(f"strategy lookback unavailable: {exc}")
        return 0
    if not isinstance(spec, ExpressionStrategySpec) or spec.required_lookback is None:
        return 0
    return int(spec.required_lookback())


def strategy_fetch_days(
    strategy: str | StrategySpec | None, lookback: int, interval: str
) -> int:
    """Calendar days to load before a window: the warm-up for `lookback`, or the
    strategy's declared `history_bars` where that reaches further back."""
    from screener.strategies.spec import (
        ExpressionStrategySpec,
        resolve_strategy_spec,
    )

    warmup_days = _warmup_days_for_interval(lookback, interval)
    try:
        spec = (
            resolve_strategy_spec(strategy) if isinstance(strategy, str) else strategy
        )
    except ValueError:
        return warmup_days
    if not isinstance(spec, ExpressionStrategySpec) or spec.history_bars is None:
        return warmup_days
    return max(warmup_days, _history_days_for_interval(spec.history_bars, interval))


def prepare_strategy_bars(
    strategy: str | StrategySpec | None,
    bars_by_tv: dict[str, pd.DataFrame],
    price_panel: dict[str, pd.DataFrame],
    tv_symbols: list[str],
    start: date,
    end: date,
    fetcher: PriceFetcher,
    warnings: list[str],
    *,
    market: str,
    benchmark: str,
    membership_windows: tuple[tuple[str, date, date | None], ...] = (),
    membership_added: tuple[tuple[str, date], ...] = (),
    dynamic_members: Callable[[], pd.DataFrame] | None = None,
) -> dict[str, pd.DataFrame]:
    from screener.strategies.spec import (
        ExpressionStrategySpec,
        PrepareCtx,
        resolve_strategy_spec,
    )

    if market == "india":
        from screener.backtester.price_frames import restore_cached_split_prices

        bars_by_tv = {
            ticker: restore_cached_split_prices(bars)
            for ticker, bars in bars_by_tv.items()
        }
    try:
        spec = (
            resolve_strategy_spec(strategy) if isinstance(strategy, str) else strategy
        )
    except ValueError as exc:
        warnings.append(f"strategy error: {exc}")
        return bars_by_tv
    if not isinstance(spec, ExpressionStrategySpec) or spec.prepare_bars is None:
        return bars_by_tv
    ctx = PrepareCtx(
        market=market,
        benchmark=benchmark,
        bars_by_tv=bars_by_tv,
        price_panel=price_panel,
        tv_symbols=tv_symbols,
        start=start,
        end=end,
        fetcher=fetcher,
        warnings=warnings,
        membership_windows=membership_windows,
        membership_added=membership_added,
        dynamic_members=dynamic_members,
    )
    return spec.prepare_bars(ctx)


def _benchmark_series_from_panel(
    price_panel: dict[str, pd.DataFrame], symbol: str
) -> pd.Series:
    return close_series_from_panel(price_panel, symbol)


def _slippage_model_is_zero(
    model: object, slippage_bps: float, spread_proxy: bool
) -> bool:
    from screener.backtester.slippage import (
        CompositeSlippage,
        EstimatedHalfSpreadSlippage,
        FixedBpsSlippage,
        HalfSpreadSlippage,
        VolumeImpactSlippage,
    )

    if spread_proxy:
        return False
    if model is None:
        return float(slippage_bps) == 0.0
    if isinstance(model, HalfSpreadSlippage):
        return float(model.half_spread_bps) == 0.0
    if type(model) is FixedBpsSlippage:
        return float(model.bps) == 0.0
    if isinstance(model, VolumeImpactSlippage):
        return float(model.k) == 0.0
    if isinstance(model, EstimatedHalfSpreadSlippage):
        return False
    if isinstance(model, CompositeSlippage):
        return all(_slippage_model_is_zero(item, 0.0, False) for item in model.models)
    return False


def execution_warnings(cfg: BacktestConfig, tickers: Iterable[str]) -> list[str]:
    warnings = []
    if cfg.constrained_exits and cfg.missing_quote_policy != "freeze":
        warnings.append("Exit constraints enable frozen holdings during quote gaps.")
    if cfg.block_circuit_lock_sells:
        if cfg.market.lower() == "india":
            warnings.append(
                "The lower-circuit stress proxy uses each complete bar where dated sell restrictions are unavailable. "
                "It cannot establish actual exchange lock status."
            )
        else:
            warnings.append(
                "The lower-circuit stress proxy applies only to Indian stocks."
            )
    if cfg.execution_evidence is not None:
        warning = cfg.execution_evidence.coverage_warning(tickers)
        if warning:
            warnings.append(warning)
    return warnings


def zero_cost_warning(cfg: BacktestConfig) -> str | None:
    if cfg.cost_model != "flat" or float(cfg.commission_bps) != 0.0:
        return None
    if not _slippage_model_is_zero(
        cfg.slippage_model, cfg.slippage_bps, cfg.spread_proxy
    ):
        return None
    return (
        "zero modeled execution costs (slippage=0, commission=0, cost_model='flat'); "
        "reported returns are gross of trading friction"
    )


def _benchmark_dividend_warning(
    price_panel: dict[str, pd.DataFrame], symbol: str, price_adjustment: str
) -> str | None:
    if price_adjustment == "full":
        if symbol.startswith("^"):
            return (
                f"benchmark {symbol} is a price-only index under price_adjustment="
                f"'full' while equities are total-return adjusted; "
                "benchmark_return is understated and alpha overstated by the "
                "index's dividend yield"
            )
        return None
    frame = price_panel.get(symbol)
    if frame is None or "dividend" not in frame.columns:
        return None
    if not (frame["dividend"] > 0).any():
        return None
    return (
        f"benchmark {symbol} is price-only under price_adjustment="
        f"{price_adjustment!r} while the portfolio is credited dividends; "
        "benchmark_return is understated and alpha overstated by the "
        "benchmark's dividend yield"
    )


def _eligible_reserve_signal_idx(
    bars: pd.DataFrame,
    exit_day: pd.Timestamp,
    cfg: BacktestConfig,
    entry_ast,
    lookback: int,
    *,
    ticker: str | None = None,
    caches: _RunCaches | None = None,
) -> int | None:
    pos = int(bars.index.searchsorted(exit_day, side="right")) - 1
    if pos < 0:
        return None
    if bars.index[pos] != exit_day:
        return None
    if pos + 1 < lookback + 1:
        return None
    if caches is not None and ticker is not None:
        signal = caches.entry_signal(ticker, bars, entry_ast)
        if isinstance(signal, PineError):
            return None
        if signal.empty:
            return None
        last = signal.iloc[pos]
        frame_cache = caches.frame(ticker, bars)
    else:
        try:
            signal = evaluate(entry_ast, bars.iloc[: pos + 1])
        except PineError:
            return None
        if signal.empty:
            return None
        last = signal.iloc[-1]
        frame_cache = None
    if pd.isna(last) or not bool(last):
        return None
    passes, _ = _passes_entry_filters(bars, exit_day, cfg, frame_cache=frame_cache)
    if not passes:
        return None
    return pos


def _bar_index_on_or_before(bars: pd.DataFrame, day: pd.Timestamp) -> int | None:
    pos = bars.index.searchsorted(day, side="right")
    if pos <= 0:
        return None
    return int(pos - 1)


def _active_or_pending_tickers(
    slot_states: dict[int, _SlotState | None],
) -> set[str]:
    return {state.ticker for state in slot_states.values() if state is not None}


def _precompute_entry_signals(
    bars_by_ticker: dict[str, pd.DataFrame],
    entry_ast,
    warnings: list[str],
    *,
    evaluated: dict[str, pd.Series | np.ndarray | PineError] | None = None,
) -> dict[str, pd.Series | np.ndarray]:
    results = (
        evaluated
        if evaluated is not None
        else evaluate_panel(entry_ast, bars_by_ticker)
    )
    signals: dict[str, pd.Series | np.ndarray] = {}
    for ticker in bars_by_ticker:
        result = results.get(ticker)
        if result is None:
            continue
        if isinstance(result, PineError):
            warnings.append(f"entry eval failed: {ticker}: {result}")
            continue
        if isinstance(result, np.ndarray):
            if result.dtype == bool:
                signals[ticker] = result
            else:
                signals[ticker] = np.asarray(result, dtype=bool)
            continue
        signals[ticker] = result.fillna(False).astype(bool)
    return signals


def _precompute_filter_signals(
    bars_by_ticker: dict[str, pd.DataFrame],
    cfg: LiquidityFilterSpec,
) -> dict[str, pd.Series]:
    if cfg.min_price is None and cfg.min_avg_dollar_volume is None:
        return {}
    window = max(int(cfg.avg_dollar_volume_window), 1)

    groups: dict[object, list[str]] = {}
    solo: list[str] = []
    for ticker, bars in bars_by_ticker.items():
        if bars is None or bars.empty:
            continue
        key = panel_index_key(bars.index)
        if key is None:
            solo.append(ticker)
            continue
        groups.setdefault(key, []).append(ticker)

    out: dict[str, pd.Series] = {}
    for tickers in groups.values():
        out.update(_filter_signals_for_group(tickers, bars_by_ticker, cfg, window))
    for ticker in solo:
        out[ticker] = _filter_signals_for_group([ticker], bars_by_ticker, cfg, window)[
            ticker
        ]
    return {t: out[t] for t in bars_by_ticker if t in out}


def _rolling_mean_min_periods_1(values: np.ndarray, window: int) -> np.ndarray:
    if window <= 0:
        raise ValueError("window must be positive")
    finite = np.isfinite(values)
    filled = np.where(finite, values, 0.0)
    count = finite.astype(np.float64, copy=False)
    sum_cs = np.cumsum(filled, axis=0)
    count_cs = np.cumsum(count, axis=0)
    sum_win = sum_cs.copy()
    count_win = count_cs.copy()
    if window < values.shape[0]:
        sum_win[window:] = sum_cs[window:] - sum_cs[:-window]
        count_win[window:] = count_cs[window:] - count_cs[:-window]
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.asarray(sum_win / count_win, dtype=float)
    out[count_win < 1.0] = np.nan
    return out


def _filter_signals_for_group(
    tickers: list[str],
    bars_by_ticker: dict[str, pd.DataFrame],
    cfg: LiquidityFilterSpec,
    window: int,
) -> dict[str, pd.Series]:
    frames = [bars_by_ticker[t] for t in tickers]
    index = frames[0].index
    n_bars, n_tickers = len(index), len(tickers)

    close_block = np.empty((n_bars, n_tickers), dtype=float)
    for position, frame in enumerate(frames):
        close_block[:, position] = frame["close"].to_numpy(dtype=float, copy=False)

    passes = np.isfinite(close_block)
    if cfg.min_price is not None:
        price_block = np.empty((n_bars, n_tickers), dtype=float)
        for position, frame in enumerate(frames):
            if "raw_close" in frame.columns:
                raw_col = frame["raw_close"].to_numpy(dtype=float, copy=False)
                price_block[:, position] = np.where(
                    np.isfinite(raw_col), raw_col, close_block[:, position]
                )
            else:
                price_block[:, position] = close_block[:, position]
        min_price = float(cfg.min_price)
        passes &= (
            np.isfinite(price_block)
            & np.isfinite(min_price)
            & (price_block >= min_price)
        )
    if cfg.min_avg_dollar_volume is not None:
        dollar_vol = np.empty((n_bars, n_tickers), dtype=float)
        for position, frame in enumerate(frames):
            if "dollar_volume" in frame.columns:
                dollar_vol[:, position] = frame["dollar_volume"].to_numpy(
                    dtype=float, copy=False
                )
            else:
                dollar_vol[:, position] = (
                    frame["volume"].to_numpy(dtype=float, copy=False)
                    * close_block[:, position]
                )
        adv = _rolling_mean_min_periods_1(dollar_vol, window)
        passes &= np.isfinite(adv) & (adv >= float(cfg.min_avg_dollar_volume))

    return {
        ticker: pd.Series(passes[:, position], index=index)
        for position, ticker in enumerate(tickers)
    }
