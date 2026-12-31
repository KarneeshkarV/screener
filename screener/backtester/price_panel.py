from __future__ import annotations

from dataclasses import dataclass, fields
from datetime import date
from functools import partial
from typing import Literal

import numpy as np
import pandas as pd

from screener.backtester.core import (
    _benchmark_dividend_warning,
    _benchmark_series_from_panel,
    _resolve_universe,
    prepare_strategy_bars,
    strategy_fetch_days,
    strategy_required_lookback,
)
from screener.backtester.data import PriceFetcher
from screener.backtester.execution_evidence import ExecutionEvidence
from screener.backtester.fundamentals import (
    FundamentalFetcher,
    merge_fundamentals_into_bars,
)
from screener.backtester.models import BacktestConfig
from screener.backtester.rolling_candidates import (
    _build_rolling_candidate_matrices,
    _preview_warning,
)
from screener.factors.fundamentals import (
    EFFECTIVE_DATE_KIND_ESTIMATED_PERIOD_END_LAG,
    EFFECTIVE_DATE_KIND_FILING_TIMESTAMP,
)


@dataclass(frozen=True)
class PricePanelInputs:
    market: str
    benchmark: str
    tickers: tuple[str, ...] | None
    universe_file: str | None
    membership_windows: tuple[tuple[str, date, date | None], ...]
    dynamic_universe_size: int | None
    max_universe: int
    interval: str
    price_adjustment: Literal["full", "splits_only", "none"]
    strategy_name: str | None
    fundamentals_provider: str | None
    execution_evidence: ExecutionEvidence | None = None
    membership_added: tuple[tuple[str, date], ...] = ()
    dynamic_universe_lookback: int = 60
    dynamic_universe_rebalance: str = "monthly"
    regime_filter: tuple[str, ...] = ()
    avg_dollar_volume_window: int = 20
    sizing_atr_window: int = 14
    sizing_vol_window: int = 20

    @classmethod
    def from_config(cls, cfg: BacktestConfig) -> PricePanelInputs:
        return cls(
            market=cfg.market,
            benchmark=cfg.benchmark,
            tickers=cfg.tickers,
            universe_file=cfg.universe_file,
            membership_windows=cfg.membership_windows,
            membership_added=cfg.membership_added,
            dynamic_universe_size=cfg.dynamic_universe_size,
            max_universe=cfg.max_universe,
            interval=cfg.interval,
            price_adjustment=cfg.price_adjustment,
            strategy_name=cfg.strategy_name,
            fundamentals_provider=cfg.fundamentals_provider,
            dynamic_universe_lookback=cfg.dynamic_universe_lookback,
            dynamic_universe_rebalance=cfg.dynamic_universe_rebalance,
            regime_filter=cfg.regime_filter,
            avg_dollar_volume_window=cfg.avg_dollar_volume_window,
            sizing_atr_window=cfg.sizing_atr_window,
            sizing_vol_window=cfg.sizing_vol_window,
            execution_evidence=cfg.execution_evidence,
        )


_INDIRECT_PRICE_PANEL_FIELDS = frozenset(
    {"as_of", "fundamental_fields", "fundamental_lag_days"}
)

PRICE_PANEL_CONFIG_FIELDS = (
    frozenset(f.name for f in fields(PricePanelInputs)) | _INDIRECT_PRICE_PANEL_FIELDS
)


@dataclass(frozen=True)
class PricePanel:
    tv_symbols: list[str]
    yf_by_tv: dict[str, str]
    bars_by_tv: dict[str, pd.DataFrame]
    benchmark: pd.Series
    lookback: int
    master_dates: list[pd.Timestamp]


def _merge_missing_benchmark_sessions(
    stock_index: pd.DatetimeIndex,
    benchmark: pd.Series | None,
    start_ts: pd.Timestamp,
    end_ts: pd.Timestamp,
    *,
    min_session_day: pd.Timestamp | None = None,
) -> pd.DatetimeIndex:
    """Count market sessions even when no portfolio symbol printed a bar."""
    if (
        (stock_index.empty and min_session_day is None)
        or benchmark is None
        or benchmark.empty
        or not isinstance(benchmark.index, pd.DatetimeIndex)
    ):
        return stock_index
    bench_idx = benchmark.index
    if (stock_index.tz is None) != (bench_idx.tz is None):
        return stock_index
    if stock_index.tz is not None and bench_idx.tz != stock_index.tz:
        bench_idx = bench_idx.tz_convert(stock_index.tz)
    bench_window = bench_idx[(bench_idx >= start_ts) & (bench_idx <= end_ts)]
    stock_sessions = stock_index.tz_localize(None).normalize()
    bench_sessions = bench_window.tz_localize(None).normalize()
    floor_session = (
        min_session_day if min_session_day is not None else stock_sessions[0]
    )
    # Do not insert a daily midnight bar into an intraday session.
    keep = (bench_sessions > floor_session) & ~bench_sessions.isin(stock_sessions)
    return stock_index.union(bench_window[keep]) if keep.any() else stock_index


def _master_dates(
    bars_by_tv: dict[str, pd.DataFrame],
    start_ts: pd.Timestamp,
    end_ts: pd.Timestamp,
    *,
    benchmark: pd.Series | None = None,
) -> list[pd.Timestamp]:
    day_arrays: list[np.ndarray] = []
    for bars in bars_by_tv.values():
        if bars is None or bars.empty:
            continue
        idx = bars.index
        if (
            isinstance(idx, pd.DatetimeIndex)
            and not pd.isna(start_ts)
            and not pd.isna(end_ts)
            and idx.is_monotonic_increasing
        ):
            # pandas refuses a bound it cannot convert to the index unit
            # exactly (finer unit, out of range, other timezone); the mask
            # below then gives the same answer as before.
            try:
                lo = idx.searchsorted(start_ts, side="left")
                hi = idx.searchsorted(end_ts, side="right")
            except (TypeError, ValueError, OverflowError):
                pass
            else:
                if hi > lo:
                    day_arrays.append(idx.to_numpy()[lo:hi])
                continue
        mask = (idx >= start_ts) & (idx <= end_ts)
        if mask.any():
            day_arrays.append(idx[mask].to_numpy())
    if not day_arrays:
        return []
    stock_index = pd.DatetimeIndex(np.unique(np.concatenate(day_arrays)))
    merged = _merge_missing_benchmark_sessions(stock_index, benchmark, start_ts, end_ts)
    return list(merged)


def _warn_missing_price_history(
    bars_by_tv: dict[str, pd.DataFrame],
    warnings: list[str],
) -> None:
    missing = [tv for tv, bars in bars_by_tv.items() if bars is None or bars.empty]
    if not missing:
        return
    warnings.append(
        _preview_warning(
            missing,
            (
                "{count} requested symbols have no price-provider history in this "
                "window (vendor gap, delisting, rename, or failed download): "
                "{preview}. Names with any bars, including mid-window IPOs, are "
                "kept; only fully empty series are listed."
            ),
        )
    )


def _warn_fallback_prices(
    price_panel: dict[str, pd.DataFrame], warnings: list[str]
) -> None:
    from screener.backtester.data import PRICE_SOURCE_KEY

    by_source: dict[str, list[str]] = {}
    for ticker, bars in price_panel.items():
        source = None if bars is None else bars.attrs.get(PRICE_SOURCE_KEY)
        if source:
            by_source.setdefault(source, []).append(ticker)
    for source, tickers in sorted(by_source.items()):
        warnings.append(
            _preview_warning(
                tickers,
                (
                    "{count} symbols use fallback prices from "
                    f"{source}, not the primary provider: "
                    "{preview}."
                ),
            )
        )


def price_fetch_start(
    inputs: PricePanelInputs, lookback: int, start_ts: pd.Timestamp
) -> date:
    from screener.regime import TREND_SLOW_WINDOW

    fetch_lookback = max(
        lookback,
        inputs.dynamic_universe_lookback
        if inputs.dynamic_universe_size is not None
        else 0,
        TREND_SLOW_WINDOW if inputs.regime_filter else 0,
        inputs.avg_dollar_volume_window,
        inputs.sizing_atr_window,
        inputs.sizing_vol_window + 1,
    )
    fetch_days = strategy_fetch_days(
        inputs.strategy_name, fetch_lookback, inputs.interval
    )
    return (start_ts - pd.Timedelta(days=fetch_days)).date()


def _dynamic_members(
    bars_by_tv: dict[str, pd.DataFrame],
    inputs: PricePanelInputs,
    start_ts: pd.Timestamp,
    end_ts: pd.Timestamp,
    benchmark: pd.Series,
    max_stale_sessions: int,
) -> pd.DataFrame:
    def members(first: pd.Timestamp) -> pd.DataFrame:
        return _build_rolling_candidate_matrices(
            bars_by_tv,
            {
                tv: np.ones(len(bars), dtype=bool)
                for tv, bars in bars_by_tv.items()
                if bars is not None and not bars.empty
            },
            {},
            _master_dates(bars_by_tv, first, end_ts, benchmark=benchmark),
            0,
            dynamic_universe_size=inputs.dynamic_universe_size,
            dynamic_universe_lookback=inputs.dynamic_universe_lookback,
            dynamic_universe_rebalance=inputs.dynamic_universe_rebalance,
            max_stale_sessions=max_stale_sessions,
        ).signal_mat

    first_bar = min(
        (bars.index[0] for bars in bars_by_tv.values() if not bars.empty),
        default=start_ts,
    )
    history = members(min(first_bar, start_ts))
    return pd.concat([history.loc[history.index < start_ts], members(start_ts)])


def build_price_panel(
    inputs: PricePanelInputs,
    fetcher: PriceFetcher,
    *,
    lookback: int,
    start_ts: pd.Timestamp,
    end_ts: pd.Timestamp,
    warnings: list[str],
    fundamental_fetcher: FundamentalFetcher | None = None,
    max_stale_sessions: int = 0,
) -> PricePanel:
    from screener.backtester.data import tv_to_yf

    tv_symbols, univ_warnings = _resolve_universe(inputs)
    warnings.extend(univ_warnings)
    yf_by_tv = {tv: tv_to_yf(tv, inputs.market) for tv in tv_symbols}
    yf_symbols = list(dict.fromkeys(list(yf_by_tv.values()) + [inputs.benchmark]))

    lookback = max(lookback, strategy_required_lookback(inputs.strategy_name, warnings))
    fetch_start = price_fetch_start(inputs, lookback, start_ts)
    fetch_end = end_ts.date()
    price_panel = fetcher.fetch(yf_symbols, fetch_start, fetch_end)
    _warn_fallback_prices(price_panel, warnings)

    if inputs.execution_evidence is not None:
        price_panel = inputs.execution_evidence.valid_prices(
            price_panel, yf_by_tv, warnings
        )
    if inputs.price_adjustment == "splits_only":
        from screener.backtester.data import (
            apply_splits_only_adjustment,
            warn_unadjustable_fmp_frames,
        )

        warn_unadjustable_fmp_frames(price_panel)
        price_panel = apply_splits_only_adjustment(price_panel)

    bars_by_tv = {}
    for tv in tv_symbols:
        panel_bars = price_panel.get(yf_by_tv[tv])
        bars_by_tv[tv] = pd.DataFrame() if panel_bars is None else panel_bars
    _warn_missing_price_history(bars_by_tv, warnings)
    benchmark = _benchmark_series_from_panel(price_panel, inputs.benchmark)
    dynamic_members = None
    if inputs.dynamic_universe_size is not None:
        dynamic_members = partial(
            _dynamic_members,
            bars_by_tv,
            inputs,
            start_ts,
            end_ts,
            benchmark,
            max_stale_sessions,
        )
    bars_by_tv = prepare_strategy_bars(
        inputs.strategy_name,
        bars_by_tv,
        price_panel,
        tv_symbols,
        fetch_start,
        fetch_end,
        fetcher,
        warnings,
        market=inputs.market,
        benchmark=inputs.benchmark,
        membership_windows=inputs.membership_windows,
        membership_added=inputs.membership_added,
        dynamic_members=dynamic_members,
    )

    if fundamental_fetcher is not None:
        fundamentals = fundamental_fetcher.fetch(
            yf_by_tv.values(), fetch_start, fetch_end
        )
        date_kind = fundamental_fetcher.effective_date_kind
        if date_kind == EFFECTIVE_DATE_KIND_ESTIMATED_PERIOD_END_LAG:
            warnings.append(
                "Fundamental dates are estimated period-end plus lag, not actual "
                "publication timestamps; original restatement vintages are unavailable."
            )
        elif date_kind == EFFECTIVE_DATE_KIND_FILING_TIMESTAMP:
            warnings.append(
                "Fundamental values use filing timestamps, but standard statement "
                "endpoints serve restated figures rather than original as-reported "
                "vintages."
            )
        bars_by_tv = merge_fundamentals_into_bars(
            bars_by_tv,
            fundamentals,
            yf_by_tv,
            filing_lag_days=fundamental_fetcher.lag_days,
            effective_date_kind=date_kind,
        )

    dividend_warning = _benchmark_dividend_warning(
        price_panel, inputs.benchmark, inputs.price_adjustment
    )
    if dividend_warning is not None:
        warnings.append(dividend_warning)

    return PricePanel(
        tv_symbols=tv_symbols,
        yf_by_tv=yf_by_tv,
        bars_by_tv=bars_by_tv,
        benchmark=benchmark,
        lookback=lookback,
        master_dates=_master_dates(bars_by_tv, start_ts, end_ts, benchmark=benchmark),
    )
