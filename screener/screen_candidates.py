from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import pandas as pd

from screener.markets import get_market
from screener.scoring.bar_scores import (
    DEFAULT_PRICE_ADJUSTMENT,
    PriceAdjustment,
)
from screener.strategies.spec import (
    DEFAULT_STRATEGY_PROFILE,
    ExpressionStrategySpec,
    StrategyProfile,
    StrategySpec,
    resolve_strategy_profile,
)
from screener.strategies.spec import registry as strategy_registry

if TYPE_CHECKING:
    from screener.backtester.fundamentals import FundamentalFetcher
    from screener.backtester.signal_panel import Candidate

#: The interval a screen runs at unless asked otherwise. Daily bars are the
#: only ones the dated inputs (fundamentals, earnings) have a meaning for.
DEFAULT_INTERVAL = "1d"

_WINDOW_SLACK_DAYS = 15

_FUNDAMENTAL_WINDOW_DAYS = 460

_DISPLAY_COLUMNS = (
    "name",
    "description",
    "close",
    "change",
    "volume",
    "market_cap_basic",
)

OUTPUT_SCORE_COLUMN = "setup_score"


class UnscreenableStrategyError(ValueError):
    """Raised when a strategy has no expression the candidate layer can run.

    Four strategies generate trades with a backward search that carries state
    between bars rather than with a per-bar boolean (``heikin_ashi``,
    ``shooting_star``, ``bb_pattern``, ``rsi_pattern``). They have no entry
    expression, so there is nothing for the shared candidate layer to evaluate.
    Refusing them by *kind* rather than by name means a future callable-only
    strategy is refused too, instead of silently screening as something else.
    """


@dataclass(frozen=True)
class ScreenStrategy:
    criterion: str
    spec: ExpressionStrategySpec

    @property
    def tv_prefilter(self) -> str | None:
        profile = self.spec.profile or DEFAULT_STRATEGY_PROFILE
        return profile.tv_prefilter


_STRATEGY_ALIASES = {
    "ema": "ema_stack",
}


def aliased_strategy(criterion: str) -> StrategySpec | None:
    return strategy_registry.get_optional(_STRATEGY_ALIASES.get(criterion, criterion))


def ensure_screenable(spec: StrategySpec) -> ExpressionStrategySpec:
    if isinstance(spec, ExpressionStrategySpec):
        return spec
    raise UnscreenableStrategyError(
        f"strategy {spec.name!r} is callable-only: its trades come from a "
        "stateful backward search over bars, not from a per-bar entry "
        "expression, so the shared candidate layer cannot evaluate it. Screen "
        "it through the backtester's own callable path instead."
    )


def resolve_screen_strategy(names: Sequence[str]) -> ScreenStrategy | None:
    selected = tuple(names)
    aliased = [name for name in selected if aliased_strategy(name) is not None]
    if not aliased:
        return None
    if len(selected) > 1:
        others = sorted(set(selected) - set(aliased))
        combined = f"with {others}" if others else "with each other"
        raise UnscreenableStrategyError(
            f"criteria {sorted(aliased)} name strategies, which carry a whole "
            "entry rule rather than a filter set, so they cannot be combined "
            f"{combined}. Screen one at a time."
        )
    name = aliased[0]
    spec = aliased_strategy(name)
    assert spec is not None
    return ScreenStrategy(criterion=name, spec=ensure_screenable(spec))


_FINGERPRINT_WIDTH = 8

_UNFINGERPRINTED_GATES = frozenset({"tv_prefilter"})


def settings_fingerprint(
    gates: StrategyProfile,
    *,
    price_adjustment: PriceAdjustment = DEFAULT_PRICE_ADJUSTMENT,
    interval: str = DEFAULT_INTERVAL,
    universe_policy: Mapping[str, Any] | None = None,
) -> str:
    import hashlib
    import json

    payload = {
        name: value
        for name, value in sorted(gates.model_dump().items())
        if name not in _UNFINGERPRINTED_GATES
    }
    payload["price_adjustment"] = price_adjustment
    payload["interval"] = interval
    if universe_policy is not None:
        payload["universe_policy"] = dict(universe_policy)
    digest = hashlib.sha256(
        json.dumps(payload, sort_keys=True, default=str).encode()
    ).hexdigest()
    return digest[:_FINGERPRINT_WIDTH]


def screen_label(
    names: Sequence[str],
    *,
    strategy: ScreenStrategy | None,
    universe: str | None,
    fingerprint: str | None = None,
) -> str:
    joined = "+".join(names)
    if strategy is None:
        return joined
    label = f"{joined}@universe:{universe}" if universe else f"{joined}@tv"
    return label if fingerprint is None else f"{label}#{fingerprint}"


def prefilter_filters(strategy: ScreenStrategy) -> list:
    return []


@dataclass(frozen=True)
class UniverseField:
    tickers: list[str]
    note: str = ""
    benchmark: str | None = None
    dynamic_size: int | None = None
    dynamic_lookback: int = 60
    dynamic_rebalance: str = "monthly"
    policy: Mapping[str, Any] | None = None
    membership_windows: tuple[tuple[str, date, date | None], ...] = ()


def _members_open_on(
    windows: Sequence[tuple[str, date, date | None]], as_of: date
) -> list[str]:
    return list(
        dict.fromkeys(
            symbol
            for symbol, start, end in windows
            if start <= as_of and (end is None or as_of < end)
        )
    )


def resolve_universe_field(
    universe: str,
    market: str,
    *,
    config_path: str | Path | None = None,
    as_of: date | None = None,
    dynamic_base: str | None = None,
    dynamic_size: int = 100,
    dynamic_lookback: int = 60,
    dynamic_rebalance: str = "monthly",
) -> UniverseField:
    from screener.universes import (
        UniverseRequest,
        UniverseSource,
        available_universes,
        load_universe_selection,
        resolve_universe,
    )

    is_index = universe in available_universes()
    is_dynamic = universe.strip().lower() == "dynamic"
    if is_dynamic or (not is_index and config_path is not None):
        today = as_of or date.today()
        selection = load_universe_selection(
            universe,
            market=market,
            as_of=today,
            config_path=config_path,
            dynamic_base=dynamic_base,
            dynamic_size=dynamic_size,
            dynamic_lookback=dynamic_lookback,
            dynamic_rebalance=dynamic_rebalance,
        )
        if selection.membership_windows:
            tickers = _members_open_on(selection.membership_windows, today)
            return UniverseField(
                tickers,
                f"{selection.name}: {len(tickers)} names in the membership "
                f"window open on {today.isoformat()} ({selection.source})",
                benchmark=selection.benchmark,
                membership_windows=selection.membership_windows,
            )
        policy = None
        if selection.dynamic_size is not None:
            if is_dynamic:
                base = (
                    (dynamic_base or ("nifty500" if market == "india" else "sp500"))
                    .strip()
                    .lower()
                )
                definition_policy: Mapping[str, Any] = {"base": base}
            else:
                from screener.universes import _config_entry

                assert config_path is not None
                entry, _ = _config_entry(universe.strip().lower(), Path(config_path))
                if entry.get("symbols") is not None:
                    definition_policy = {"symbols": sorted(selection.symbols)}
                elif entry.get("path"):
                    source_path = Path(str(entry["path"]))
                    if not source_path.is_absolute():
                        source_path = Path(config_path).parent / source_path
                    definition_policy = {"path": str(source_path.resolve())}
                else:
                    definition_policy = {"base": str(entry["base"]).strip().lower()}
            policy = {
                "kind": "dynamic",
                "market": selection.market,
                "benchmark": selection.benchmark,
                "size": selection.dynamic_size,
                "lookback": selection.dynamic_lookback,
                "rebalance": selection.dynamic_rebalance,
                "definition": definition_policy,
            }
        return UniverseField(
            list(selection.symbols),
            f"{selection.name}: {len(selection.symbols)} names ({selection.source})",
            benchmark=selection.benchmark,
            dynamic_size=selection.dynamic_size,
            dynamic_lookback=selection.dynamic_lookback,
            dynamic_rebalance=selection.dynamic_rebalance,
            policy=policy,
        )

    source = UniverseSource.INDEX_CURRENT if is_index else UniverseSource.FILE
    request = UniverseRequest(
        source=source,
        market=market,
        index_name=universe if is_index else None,
        file=None if is_index else universe,
        comment_prefixes=("#",),
    )
    return UniverseField(resolve_universe(request))


def resolve_universe_tickers(
    universe: str, market: str, *, config_path: str | Path | None = None
) -> list[str]:
    return resolve_universe_field(universe, market, config_path=config_path).tickers


def _bar_display_row(
    bars: pd.DataFrame, ticker: str, as_of: pd.Timestamp | None = None
) -> dict[str, object]:
    if as_of is not None:
        bars = bars.loc[bars.index <= as_of]
    close = float(bars["close"].iloc[-1])
    previous = float(bars["close"].iloc[-2]) if len(bars) > 1 else close
    change = (close / previous - 1.0) * 100.0 if previous else float("nan")
    return {
        "ticker": ticker,
        "name": ticker.split(":", 1)[-1],
        "description": "",
        "close": close,
        "change": change,
        "volume": float(bars["volume"].iloc[-1]),
        "market_cap_basic": float("nan"),
    }


_FIELD_COVERAGE_FLOOR = 0.9


def _warn_thin_field(
    bars_by_tv: dict[str, pd.DataFrame],
    *,
    requested: int,
    as_of: pd.Timestamp | None,
    warnings: list[str],
) -> None:
    if as_of is None or requested <= 0:
        return
    loaded = sum(
        1 for bars in bars_by_tv.values() if bars is not None and not bars.empty
    )
    if loaded >= requested * _FIELD_COVERAGE_FLOOR:
        return
    warnings.append(
        f"only {loaded} of {requested} requested names arrived with bars, so "
        f"the rule judged that many as of {pd.Timestamp(as_of).date()} and "
        "setup_score is a percentile of them; the rest served no history at "
        "all this run (vendor gaps, or downloads that failed). Re-run with "
        "--refresh to fill them in."
    )


def resolve_screen_gates(
    strategy: ScreenStrategy,
    *,
    market: str,
    overrides: Mapping[str, Any] | None = None,
) -> StrategyProfile:
    return resolve_strategy_profile(strategy.spec, overrides, market=market)


def screen_candidates(
    strategy: ScreenStrategy,
    *,
    market: str,
    tickers: Sequence[str],
    as_of: date,
    scanned: pd.DataFrame | None = None,
    limit: int | None = None,
    order_by: str | None = None,
    refresh: bool = False,
    price_adjustment: PriceAdjustment = DEFAULT_PRICE_ADJUSTMENT,
    strict: bool = False,
    gates: StrategyProfile | None = None,
    interval: str = DEFAULT_INTERVAL,
    max_universe: int = 0,
    benchmark: str | None = None,
    dynamic_universe_size: int | None = None,
    dynamic_universe_lookback: int = 60,
    dynamic_universe_rebalance: str = "monthly",
    membership_windows: tuple[tuple[str, date, date | None], ...] = (),
    warnings: list[str],
) -> pd.DataFrame:
    from screener.backtester.data import build_price_fetcher
    from screener.backtester.price_panel import PricePanelInputs, build_price_panel
    from screener.backtester.signal_panel import (
        DEFAULT_MAX_STALE_SESSIONS,
        DEFAULT_MIN_AS_OF_COVERAGE,
        SignalPanelInputs,
        build_day_candidates,
        parse_signal_program,
    )

    if not tickers:
        return pd.DataFrame(columns=[*_DISPLAY_COLUMNS, OUTPUT_SCORE_COLUMN])

    profile = (
        gates if gates is not None else resolve_screen_gates(strategy, market=market)
    )
    venue = get_market(market)
    entry_expr = profile.entry_expr or strategy.spec.entry
    exit_expr = profile.exit_expr or strategy.spec.exit
    fundamental_fetcher, fundamentals_provider = _fundamentals_for(
        entry_expr, exit_expr, market=market, refresh=refresh
    )
    _check_interval(
        interval,
        fundamental_fetcher=fundamental_fetcher,
        earnings_blackout_days=profile.earnings_blackout_days,
    )
    end_ts = _end_of_window(as_of, interval)
    start_ts = _screen_window_start(
        end_ts,
        fundamental_fetcher=fundamental_fetcher,
        dynamic_universe_size=dynamic_universe_size,
        dynamic_universe_rebalance=dynamic_universe_rebalance,
    )

    signal_inputs = SignalPanelInputs(
        market=market,
        entry_expr=entry_expr,
        exit_expr=exit_expr,
        regime_filter=profile.regime_filter,
        earnings_blackout_days=profile.earnings_blackout_days,
        sector_neutral=profile.sector_neutral,
        min_price=profile.min_price,
        min_avg_dollar_volume=profile.min_avg_dollar_volume,
        avg_dollar_volume_window=profile.avg_dollar_volume_window,
        min_score=profile.min_score,
        membership_added=(),
        membership_windows=(),
        dynamic_universe_size=dynamic_universe_size,
        dynamic_universe_lookback=dynamic_universe_lookback,
        dynamic_universe_rebalance=dynamic_universe_rebalance,
    )
    program = parse_signal_program(signal_inputs)

    if membership_windows and 0 < max_universe < len(tickers):
        warnings.append(
            f"capped universe from {len(tickers)} to {max_universe} tickers"
        )
        tickers = tickers[:max_universe]
    panel_inputs = PricePanelInputs(
        market=market,
        benchmark=benchmark or venue.benchmark,
        tickers=tuple(tickers),
        universe_file=None,
        membership_windows=membership_windows,
        dynamic_universe_size=dynamic_universe_size,
        dynamic_universe_lookback=dynamic_universe_lookback,
        dynamic_universe_rebalance=dynamic_universe_rebalance,
        max_universe=max_universe,
        interval=interval,
        price_adjustment=price_adjustment,
        strategy_name=strategy.spec.name,
        fundamentals_provider=fundamentals_provider,
    )
    fetcher = build_price_fetcher(
        auto_adjust=(price_adjustment == "full"),
        refresh=refresh,
        strict=strict,
        interval=interval,
    )
    panel = build_price_panel(
        panel_inputs,
        fetcher,
        lookback=max(
            program.lookback,
            profile.avg_dollar_volume_window,
            dynamic_universe_lookback if dynamic_universe_size is not None else 0,
        ),
        start_ts=start_ts,
        end_ts=end_ts,
        warnings=warnings,
        fundamental_fetcher=fundamental_fetcher,
        max_stale_sessions=DEFAULT_MAX_STALE_SESSIONS,
    )
    day = build_day_candidates(
        signal_inputs,
        panel,
        program=program,
        as_of=as_of,
        start_ts=start_ts,
        end_ts=end_ts,
        warnings=warnings,
        limit=None,
        min_coverage=DEFAULT_MIN_AS_OF_COVERAGE,
        require_next_bar=False,
        max_stale_sessions=DEFAULT_MAX_STALE_SESSIONS,
    )
    _warn_thin_field(
        panel.bars_by_tv,
        requested=len(tickers),
        as_of=day.as_of,
        warnings=warnings,
    )
    return _candidate_frame(
        day.candidates,
        panel.bars_by_tv,
        scanned,
        as_of=day.as_of,
        limit=limit,
        order_by=order_by,
        warnings=warnings,
        columns=strategy.spec.screen_columns,
    )


def _candidate_frame(
    candidates: Sequence[Candidate],
    bars_by_tv: dict[str, pd.DataFrame],
    scanned: pd.DataFrame | None,
    *,
    limit: int | None = None,
    order_by: str | None = None,
    warnings: list[str] | None = None,
    as_of: pd.Timestamp | None = None,
    columns: Sequence[str] = (),
) -> pd.DataFrame:
    if not candidates:
        return pd.DataFrame(columns=[*_DISPLAY_COLUMNS, OUTPUT_SCORE_COLUMN])
    scores = {c.ticker: c.setup_score for c in candidates}
    order = [c.ticker for c in candidates]
    rank_order = order_by is None or order_by == OUTPUT_SCORE_COLUMN
    if rank_order and limit is not None:
        if scanned is None or scanned.empty or "ticker" not in scanned.columns:
            order = [
                ticker
                for ticker in order
                if ticker in bars_by_tv and not bars_by_tv[ticker].empty
            ]
        order = order[:limit]

    if scanned is not None and not scanned.empty and "ticker" in scanned.columns:
        rows = scanned.set_index("ticker").reindex(order).reset_index()
        if as_of is not None:
            for row_index, ticker in enumerate(order):
                bars = bars_by_tv.get(ticker)
                if bars is None or bars.empty:
                    continue
                display = _bar_display_row(bars, ticker, as_of)
                for column in ("close", "change", "volume"):
                    rows.at[row_index, column] = cast(float, display[column])
    else:
        rows = pd.DataFrame(
            [
                _bar_display_row(bars_by_tv[t], t, as_of)
                for t in order
                if t in bars_by_tv and not bars_by_tv[t].empty
            ]
        )
        if rows.empty:
            return pd.DataFrame(columns=[*_DISPLAY_COLUMNS, OUTPUT_SCORE_COLUMN])
        order = list(rows["ticker"])
    rows[OUTPUT_SCORE_COLUMN] = [float(scores[t]) for t in order]
    signal_idx = {c.ticker: c.signal_idx for c in candidates}
    for column in columns:
        rows[column] = [float(bars_by_tv[t][column].iloc[signal_idx[t]]) for t in order]
    rows = _sorted_rows(rows, order_by, warnings)
    if limit is not None and not rank_order:
        rows = rows.head(limit)
    return rows.reset_index(drop=True)


def _sorted_rows(
    rows: pd.DataFrame, order_by: str | None, warnings: list[str] | None
) -> pd.DataFrame:
    if order_by is None or order_by == OUTPUT_SCORE_COLUMN:
        return rows
    if order_by not in rows.columns:
        if warnings is not None:
            warnings.append(
                f"--sort {order_by} is not a column of this screen's results, "
                "so the rows keep the rule's own rank order."
            )
        return rows
    return rows.sort_values(order_by, ascending=False, kind="stable")


class IntervalNotScreenableError(ValueError):
    """Raised when an interval cannot answer the question being asked.

    A domain error, like :class:`UnscreenableStrategyError`: the Click adapter
    turns it into a ``UsageError`` so this module stays free of the CLI.
    """


def _check_interval(
    interval: str,
    *,
    fundamental_fetcher: FundamentalFetcher | None,
    earnings_blackout_days: int | None,
) -> None:
    if interval == DEFAULT_INTERVAL:
        return
    if fundamental_fetcher is not None:
        raise IntervalNotScreenableError(
            f"--interval {interval} cannot be used with a strategy that reads "
            "fundamental fields: filings are dated to a day and are merged onto "
            f"daily bars. Screen this strategy at --interval {DEFAULT_INTERVAL}."
        )
    if earnings_blackout_days is not None:
        raise IntervalNotScreenableError(
            f"--interval {interval} cannot be used with --earnings-blackout: "
            "the blackout suppresses whole calendar days, which has no intraday "
            f"meaning. Screen at --interval {DEFAULT_INTERVAL}, or drop the "
            "blackout."
        )


def _end_of_window(as_of: date, interval: str) -> pd.Timestamp:
    end = pd.Timestamp(as_of)
    if interval == DEFAULT_INTERVAL:
        return end
    return end + pd.Timedelta(days=1) - pd.Timedelta(nanoseconds=1)


def _window_days(fundamental_fetcher: FundamentalFetcher | None) -> int:
    return (
        _WINDOW_SLACK_DAYS
        if fundamental_fetcher is None
        else max(_WINDOW_SLACK_DAYS, _FUNDAMENTAL_WINDOW_DAYS)
    )


def _screen_window_start(
    end_ts: pd.Timestamp,
    *,
    fundamental_fetcher: FundamentalFetcher | None,
    dynamic_universe_size: int | None,
    dynamic_universe_rebalance: str,
) -> pd.Timestamp:
    ordinary = end_ts - pd.Timedelta(days=_window_days(fundamental_fetcher))
    if dynamic_universe_size is None or dynamic_universe_rebalance == "daily":
        return ordinary
    period_frequency = {
        "weekly": "W-FRI",
        "monthly": "M",
        "quarterly": "Q",
    }[dynamic_universe_rebalance]
    period_start = (end_ts.normalize().to_period(period_frequency) - 1).start_time
    return min(ordinary, period_start)


def _fundamentals_for(
    entry_expr: str | None,
    exit_expr: str | None,
    *,
    market: str,
    refresh: bool,
) -> tuple[FundamentalFetcher | None, str | None]:
    from screener.backtester.fundamentals import (
        build_fundamental_fetcher,
        fundamental_filing_lag_days,
        referenced_fundamental_fields,
    )

    needed = referenced_fundamental_fields(entry_expr, exit_expr)
    if not needed:
        return None, None
    provider = "fmp" if market == "us" else "openscreener"
    try:
        fetcher = build_fundamental_fetcher(
            provider,
            market=market,
            fields=tuple(sorted(needed)),
            lag_days=max(fundamental_filing_lag_days(provider), 0),
            refresh=refresh,
        )
    except ValueError as exc:
        raise UnscreenableStrategyError(
            f"this strategy reads {sorted(needed)}, which needs a fundamentals "
            f"provider, and none supports -m {market}: {exc}"
        ) from exc
    return fetcher, provider


__all__ = [
    "DEFAULT_INTERVAL",
    "OUTPUT_SCORE_COLUMN",
    "IntervalNotScreenableError",
    "ScreenStrategy",
    "UniverseField",
    "UnscreenableStrategyError",
    "aliased_strategy",
    "ensure_screenable",
    "prefilter_filters",
    "resolve_screen_gates",
    "resolve_screen_strategy",
    "settings_fingerprint",
    "resolve_universe_field",
    "resolve_universe_tickers",
    "screen_candidates",
    "screen_label",
]
