"""Daily OHLCV scenarios with a shared return sequence across the whole market."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from screener.backtester.core import _resolve_universe, strategy_required_lookback
from screener.backtester.data import PriceFetcher, tv_to_yf
from screener.backtester.models import BacktestConfig
from screener.backtester.pine import collect_names
from screener.backtester.price_frames import OHLCV_COLUMNS, empty_ohlcv_frame
from screener.backtester.price_panel import PricePanelInputs, price_fetch_start
from screener.backtester.signal_panel import SignalPanelInputs, parse_signal_program
from screener.options.backtest import referenced_options_fields

_PRICES = ("open", "high", "low", "close")
_PRICE_FIELDS = {
    *OHLCV_COLUMNS,
    "adj_close",
    "raw_close",
    "dividend",
    "dollar_volume",
    "stock_splits",
    "split_factor",
    "raw_split_factor",
}


@dataclass(frozen=True)
class FrozenPrices:
    """Each engine call receives a private, dated slice of one snapshot."""

    frames: dict[str, pd.DataFrame]

    def fetch(
        self, tickers: Iterable[str], start: date, end: date
    ) -> dict[str, pd.DataFrame]:
        result = {}
        for ticker in tickers:
            if ticker not in self.frames:
                raise ValueError(f"{ticker} is outside the frozen price snapshot")
            result[ticker] = (
                self.frames[ticker].loc[pd.Timestamp(start) : pd.Timestamp(end)].copy()
            )
        return result

    def perturb_after(self, cutoff: pd.Timestamp) -> FrozenPrices:
        """Change every future price and volume without changing dates or the prefix."""
        changed = {}
        rng = np.random.default_rng(cutoff.toordinal())
        for symbol, frame in sorted(self.frames.items()):
            later = frame.index > cutoff
            if not later.any():
                changed[symbol] = frame
                continue
            # Reverse the next move and candle direction. A common scale would
            # preserve both candle color and the position of the close in its range.
            close = frame["close"].to_numpy(dtype=float)
            prior = np.r_[close[0], close[:-1]]
            shock = rng.uniform(0.20, 0.40, len(frame))
            new_close = prior * np.where(close > prior, 1 - shock, 1 + shock)
            up = close > frame["open"].to_numpy(dtype=float)
            body = rng.uniform(0.02, 0.08, len(frame))
            new_open = new_close * np.where(up, 1 + body, 1 - body)
            upper = (close - frame["low"]) > (frame["high"] - close)
            # The long wick exceeds the body plus the short wick. This puts
            # the new close in the other half of the high-low range.
            long_wick = new_close * rng.uniform(0.11, 0.16, len(frame))
            short_wick = new_close * rng.uniform(0.005, 0.02, len(frame))
            volume = frame["volume"].to_numpy(dtype=float)
            volume_scale = np.where(
                volume < np.r_[volume[0], volume[:-1]],
                rng.uniform(1.5, 3.0, len(frame)),
                rng.uniform(0.3, 0.8, len(frame)),
            )
            updates = {
                "close": new_close,
                "open": new_open,
                "high": np.maximum(new_close, new_open)
                + np.where(upper, long_wick, short_wick),
                "low": np.minimum(new_close, new_open)
                - np.where(upper, short_wick, long_wick),
                "volume": volume * volume_scale,
            }
            scale = new_close / close
            for col in ("raw_close", "adj_close", "dividend", "dollar_volume"):
                if col in frame:
                    factor = scale * volume_scale if col == "dollar_volume" else scale
                    updates[col] = frame[col].to_numpy(dtype=float) * factor
            prices = frame.copy()
            for col, values in updates.items():
                prices[col] = frame[col].where(~later, values)
            changed[symbol] = prices
        return FrozenPrices(changed)


def freeze_daily_prices(
    cfg: BacktestConfig,
    fetcher: PriceFetcher,
    start: date,
    end: date,
    warnings: list[str],
) -> tuple[BacktestConfig, FrozenPrices]:
    """Resolve the universe once and request the same warmup as the rolling engine."""
    if cfg.interval != "1d" or cfg.evaluation_end is not None:
        raise ValueError("The audit requires a daily rolling window")
    if end <= start:
        raise ValueError("Audit end must be after start")
    program = parse_signal_program(SignalPanelInputs.from_config(cfg))
    if (
        cfg.fundamentals_provider
        or cfg.earnings_blackout_days is not None
        or cfg.sector_neutral
        or referenced_options_fields(program.entry_ast, program.exit_ast)
    ):
        raise ValueError(
            "The audit supports price-driven strategies only. Dated fundamentals, earnings, sectors and options require separate inputs."
        )
    tickers, notes = _resolve_universe(cfg)
    warnings.extend(notes)
    cfg = cfg.validated_update({"tickers": tuple(tickers), "universe_file": None})
    lookback = max(
        program.lookback, strategy_required_lookback(cfg.strategy_name, warnings)
    )
    first = price_fetch_start(
        PricePanelInputs.from_config(cfg), lookback, pd.Timestamp(start)
    )
    symbols = {tv: tv_to_yf(tv, cfg.market) for tv in tickers}
    if len(set(symbols.values())) != len(symbols):
        raise ValueError("Audit tickers must map to distinct provider symbols")
    requested = list(dict.fromkeys([*symbols.values(), cfg.benchmark]))
    raw = fetcher.fetch(requested, first, end)
    names = collect_names(program.entry_ast)
    if program.exit_ast:
        names |= collect_names(program.exit_ast)
    frames = {}
    for symbol in requested:
        frame = raw.get(symbol)
        if frame is None or frame.empty:
            frames[symbol] = empty_ohlcv_frame()
            continue
        idx = frame.index
        if (
            not isinstance(idx, pd.DatetimeIndex)
            or idx.tz is not None
            or not idx.is_unique
            or not idx.is_monotonic_increasing
            or not idx.equals(idx.normalize())
        ):
            raise ValueError(f"{symbol} requires ordered, unique daily price labels")
        frame = frame.loc[pd.Timestamp(first) : pd.Timestamp(end)].copy()
        external = names.intersection(frame.columns) - _PRICE_FIELDS
        if external:
            raise ValueError(
                f"{symbol} has external signal inputs that cannot be resampled: {sorted(external)}"
            )
        # Derived features must be prepared anew by the strategy on each replay.
        frames[symbol] = frame.loc[:, frame.columns.isin(_PRICE_FIELDS)]
    if cfg.execution_evidence:
        frames = cfg.execution_evidence.valid_prices(frames, symbols, warnings)
    for symbol, frame in frames.items():
        _validate_bars(symbol, frame, rounding_warnings=warnings)
    return cfg, FrozenPrices(frames)


def _validate_bars(
    symbol: str, frame: pd.DataFrame, *, rounding_warnings: list[str] | None = None
) -> None:
    """Repair one-step rounding on private input frames only. Draws must be exact."""
    if not set(OHLCV_COLUMNS).issubset(frame):
        raise ValueError(f"{symbol} requires open, high, low, close and volume")
    values = frame[OHLCV_COLUMNS].to_numpy(dtype=float)
    if (
        not np.isfinite(values).all()
        or (values[:, :4] <= 0).any()
        or (values[:, 4] < 0).any()
    ):
        raise ValueError(f"{symbol} has invalid prices or volume")
    opening, high, low, close, _ = values.T
    upper, lower = np.maximum(opening, close), np.minimum(opening, close)
    short_high, raised_low = high < upper, low > lower
    affected = short_high | raised_low
    if not affected.any():
        return
    if (
        rounding_warnings is None
        or (high < np.nextafter(upper, -np.inf)).any()
        or (low > np.nextafter(lower, np.inf)).any()
    ):
        raise ValueError(f"{symbol} has an inconsistent OHLC range")
    if short_high.any():
        frame.loc[short_high, "high"] = upper[short_high]
    if raised_low.any():
        frame.loc[raised_low, "low"] = lower[raised_low]
    count = int(affected.sum())
    rounding_warnings.append(
        f"Corrected OHLC rounding by one floating-point step on {count} "
        f"{symbol} {'bar' if count == 1 else 'bars'}, first on {frame.index[affected][0].date()}."
    )


def _continuity_factors(levels: np.ndarray, draws: np.ndarray) -> np.ndarray:
    # Join a sampled bar at its previous close. Consecutive source bars keep one scale.
    prior = np.r_[levels[0], levels[draws[:-1] + 1]]
    return np.cumprod(prior / levels[draws])


class UnsupportedMarket(ValueError):
    """A valid observed market that the scenario model cannot resample."""


@dataclass(frozen=True)
class MarketTape:
    prices: FrozenPrices
    dates: pd.DatetimeIndex

    def __post_init__(self) -> None:
        if len(self.dates) < 3:
            raise ValueError("Market replay needs at least two daily returns")
        for symbol, frame in self.prices.frames.items():
            window = frame.loc[self.dates[0] : self.dates[-1]]
            if not window.index.equals(self.dates):
                raise ValueError(f"{symbol} has incomplete market dates")
            if (
                "stock_splits" in window
                and (window["stock_splits"].iloc[1:].fillna(0) != 0).any()
            ):
                raise UnsupportedMarket(
                    f"{symbol} has a split inside the sampled period"
                )
            for col in ("split_factor", "raw_split_factor"):
                if col in window and not window[col].eq(1).all():
                    raise UnsupportedMarket(
                        f"{symbol} has unresolved split adjustments"
                    )
            for col in ("raw_close", "adj_close"):
                if col in window:
                    levels = window[col].to_numpy(dtype=float)
                    if not np.isfinite(levels).all() or (levels <= 0).any():
                        raise ValueError(f"{symbol} has invalid {col} values")

    def draw(self, indices: np.ndarray) -> FrozenPrices:
        """Retain all warmup and the anchor bar. Rebuild every later bar on target dates."""
        if (
            indices.shape != (len(self.dates) - 1,)
            or indices.dtype.kind not in "iu"
            or (indices < 0).any()
            or (indices >= len(indices)).any()
        ):
            raise ValueError("Expected one valid source index per return")
        indices = indices.astype(np.intp, copy=False)
        rebuilt = {}
        for symbol, frame in self.prices.frames.items():
            source = frame.loc[self.dates[0] : self.dates[-1]]
            sample = source.iloc[indices + 1].copy()
            sample.index = self.dates[1:]
            factors = _continuity_factors(
                source["close"].to_numpy(dtype=float), indices
            )
            for col in _PRICES:
                sample[col] = sample[col].to_numpy(dtype=float) * factors
            if "dividend" in sample:
                sample["dividend"] *= factors
            turnover_factors = factors
            for col in ("raw_close", "adj_close"):
                if col in sample:
                    scale = _continuity_factors(
                        source[col].to_numpy(dtype=float), indices
                    )
                    sample[col] *= scale
                    if col == "raw_close":
                        turnover_factors = scale
            if "dollar_volume" in sample:
                sample["dollar_volume"] *= turnover_factors
            _validate_bars(symbol, sample)
            rebuilt[symbol] = pd.concat([frame.loc[: self.dates[0]], sample])
        return FrozenPrices(rebuilt)
