from __future__ import annotations

import logging
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from enum import Enum
from pathlib import Path
from typing import Any

import pandas as pd

from screener.cache import parse_ttl
from screener.criteria import resolve_criteria
from screener.screen_candidates import (
    DEFAULT_INTERVAL,
    ScreenStrategy,
    UniverseField,
    UnscreenableStrategyError,
    prefilter_filters,
    resolve_screen_strategy,
    resolve_screen_gates,
    resolve_universe_field,
    screen_candidates,
    screen_label,
    settings_fingerprint,
)
from screener.enrich import enrich_days_to_earnings, filter_earnings_buffer
from screener.history import diff, previous_run, save_run
from screener.markets import get_market
from screener.scanner import scan
from screener.scoring import (
    DEFAULT_PRICE_ADJUSTMENT,
    OUTPUT_SCORE_COLUMN,
    PriceAdjustment,
    resolve_scorer,
)


LOG = logging.getLogger(__name__)

_PREFILTER_CANDIDATE_CAP = 5000


def temp_report_path(prefix: str) -> Path:
    from screener.reporting import temp_report_path as _impl

    return _impl(prefix)


def render_screen_report(*args: Any, **kwargs: Any) -> Path:
    from screener.commands.screen_report import render_screen_report as _impl

    return _impl(*args, **kwargs)


class ScreenMode(str, Enum):
    CSV = "csv"
    RESULTS = "results"


@dataclass(frozen=True)
class ScreenRequest:
    market: str
    criteria_names: tuple[str, ...]
    limit: int
    order_by: str
    output_csv: bool
    detail: bool
    refresh: bool
    cache_ttl: str
    report_path: Path | None
    open_report: bool = False
    earnings: bool = False
    # Drop final result rows whose next earnings date is within N calendar days.
    # ``None`` disables the filter. Unknown earnings dates are always kept.
    earnings_buffer: int | None = None
    # Price adjustment for bar-derived ranking scores. Same spelling as the
    # backtester's ``--price-adjustment``. Snapshot scorers ignore it.
    price_adjustment: PriceAdjustment = DEFAULT_PRICE_ADJUSTMENT
    # Named universe or universe file for the exact path (D9). ``None`` uses
    # the unfiltered TradingView field. Only a criterion that
    # aliases a strategy has a bar rule to run, so this is refused otherwise.
    universe: str | None = None
    # TOML/YAML/JSON definitions for custom static, snapshot, or dynamic
    # universes, spelled the same as ``backtest-rolling --universe-config``.
    # A snapshot universe is screened on the membership window that is open
    # today, so the live screen sees the book the backtest would have held.
    universe_config: str | None = None
    # Selection policy for ``--universe dynamic``, spelled and defaulted as on
    # ``backtest-rolling`` so the screen holds the book the backtest would.
    # Ignored by every other universe, as it is there.
    dynamic_base: str | None = None
    dynamic_size: int = 100
    dynamic_lookback: int = 60
    dynamic_rebalance: str = "monthly"
    strict: bool = False
    # Per-request socket timeout forwarded to requests.post by
    # tradingview_screener; None keeps the library's blocking default.
    timeout: float | None = None
    # Retry attempts for this scan; attempts x timeout is the real wall-clock
    # budget, so callers cap both together. None keeps the resilience default.
    retries: int | None = None
    defer_report: bool = False
    skip_temp_report: bool = False
    # The candidate gates the user actually typed, as
    # ``resolve_strategy_profile`` overrides. Empty means "whatever the
    # strategy declares", which is what the rolling backtest would have used.
    # Built by ``screener.gate_options.gate_overrides`` so a flag cannot mean
    # one thing here and another on ``backtest-rolling``.
    gate_overrides: Mapping[str, Any] = field(default_factory=dict)
    # Bar interval for the exact path. Only ``1d`` can honour the dated inputs
    # (fundamentals, earnings), which ``screen_candidates`` enforces.
    interval: str = DEFAULT_INTERVAL
    # Cap on the field before bars are fetched; 0 means no cap. Run-scoped,
    # like the universe itself, so no strategy profile carries it.
    max_universe: int = 0


@dataclass(frozen=True)
class SignalRow:
    """One ranked screen row as plain Python types.

    Exists so a consumer of :meth:`ScreenOutcome.signals` can read results
    without importing pandas: every field is a ``str``/``int``/``float``/None,
    and the row itself is JSON-serializable. ``rank`` is 1-based row order;
    an absent or non-positive close is ``None``, never ``0.0``.
    """

    ticker: str
    rank: int
    score: float | None
    close: float | None


_TICKER_COLUMN = "ticker"
_SCORE_COLUMN = "setup_score"
_CLOSE_COLUMN = "close"


@dataclass(frozen=True)
class ScreenOutcome:
    mode: ScreenMode
    market: str
    label: str
    total: int
    df: pd.DataFrame
    # When the payload behind this result was fetched - not when this workflow
    # returned, always timezone-aware UTC. A cache hit carries the original
    # fetch time. With --universe
    # there is no vendor payload, so it is when the bars were read.
    as_of: datetime
    added: tuple[str, ...] = ()
    removed: tuple[str, ...] = ()
    first_run: bool = False
    report_path: Path | None = None
    # Set only for a ``defer_report`` request: writes the HTML report to
    # :attr:`report_path` and returns it. ``None`` means the report is already
    # written, or that this is a CSV outcome, which has none.
    render_report: Callable[[], Path] | None = None

    def signals(self) -> list[SignalRow]:
        """The ranked rows as plain objects; no pandas needed to read them.

        Rank follows row order (the frame is already sorted by the workflow).
        Missing score/close columns degrade to ``None`` rather than raising,
        so a consumer gets usable output from any shaped frame.
        """
        rows: list[SignalRow] = []
        for _, record in self.df.iterrows():
            raw_ticker = record.get(_TICKER_COLUMN)
            if raw_ticker is None or pd.isna(raw_ticker):
                continue
            ticker = str(raw_ticker).strip()
            if not ticker:
                continue
            rows.append(
                SignalRow(
                    ticker=ticker,
                    rank=len(rows) + 1,
                    score=_plain_float(record.get(_SCORE_COLUMN)),
                    close=_plain_float(record.get(_CLOSE_COLUMN), positive=True),
                )
            )
        return rows


def _plain_float(value: Any, *, positive: bool = False) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(number):
        return None
    if positive and number <= 0:
        return None
    return number


def _run_bar_screen(
    request: ScreenRequest,
    strategy: ScreenStrategy,
    field: UniverseField | None = None,
) -> tuple[int, pd.DataFrame, datetime]:
    warnings: list[str] = []
    signal_date = date.today()

    if request.universe:
        field = field or resolve_universe_field(
            request.universe,
            request.market,
            config_path=request.universe_config,
            dynamic_base=request.dynamic_base,
            dynamic_size=request.dynamic_size,
            dynamic_lookback=request.dynamic_lookback,
            dynamic_rebalance=request.dynamic_rebalance,
        )
        tickers = field.tickers
        if field.note:
            warnings.append(field.note)
        scanned = None
        total = len(tickers)
        fetched_at = datetime.now(UTC)
    else:
        total, scanned, fetched_at = scan(
            market=request.market,
            filters=prefilter_filters(strategy),
            limit=_PREFILTER_CANDIDATE_CAP,
            order_by="volume",
            detail=request.detail,
            cache_ttl=parse_ttl(request.cache_ttl, default=900),
            refresh=request.refresh,
            scorer=None,
            price_adjustment=request.price_adjustment,
            strict=request.strict,
            timeout=request.timeout,
            retries=request.retries,
        )
        tickers = [str(t) for t in scanned.get("ticker", pd.Series(dtype=str))]
        if total > _PREFILTER_CANDIDATE_CAP:
            warnings.append(
                f"default-field scan returned {len(tickers)} of {total} matching "
                f"names (cap {_PREFILTER_CANDIDATE_CAP}, ordered by volume), "
                "so the low-volume tail was never evaluated against the bar "
                "rule and this result may be missing candidates. Re-run with "
                "--universe to screen the exact field."
            )

    df = screen_candidates(
        strategy,
        market=request.market,
        tickers=tickers,
        as_of=signal_date,
        scanned=scanned,
        limit=request.limit,
        order_by=request.order_by,
        refresh=request.refresh,
        price_adjustment=request.price_adjustment,
        strict=request.strict,
        gates=resolve_screen_gates(
            strategy, market=request.market, overrides=request.gate_overrides
        ),
        interval=request.interval,
        max_universe=request.max_universe,
        benchmark=field.benchmark if field is not None else None,
        dynamic_universe_size=field.dynamic_size if field is not None else None,
        dynamic_universe_lookback=(field.dynamic_lookback if field is not None else 60),
        dynamic_universe_rebalance=(
            field.dynamic_rebalance if field is not None else "monthly"
        ),
        membership_windows=field.membership_windows if field is not None else (),
        warnings=warnings,
    )
    for warning in warnings:
        LOG.warning("%s", warning)
    return total, df, fetched_at


_BAR_PATH_ONLY: tuple[tuple[str, str], ...] = (
    ("gate_overrides", "gate flags"),
    ("interval", "--interval"),
    ("max_universe", "--max-universe"),
)


def _with_market_price_floor(filters: list, *, market: str) -> list:
    from tradingview_screener import col

    floor = get_market(market).screen_min_close
    return [*filters, col("close") >= floor]


def _refuse_bar_path_options(request: ScreenRequest) -> None:
    empty = ScreenRequest(
        market=request.market,
        criteria_names=request.criteria_names,
        limit=request.limit,
        order_by=request.order_by,
        output_csv=request.output_csv,
        detail=request.detail,
        refresh=request.refresh,
        cache_ttl=request.cache_ttl,
        report_path=request.report_path,
    )
    given = [
        flag
        for name, flag in _BAR_PATH_ONLY
        if getattr(request, name) != getattr(empty, name)
    ]
    if given:
        raise UnscreenableStrategyError(
            f"{', '.join(given)} need a criterion that names a strategy, because "
            f"only a strategy carries a bar rule to gate; {request.criteria_names} "
            "names TradingView filters only."
        )


def run_screen_workflow(request: ScreenRequest) -> ScreenOutcome:
    """Run the full non-Click screen lifecycle and return its outcome."""
    strategy = resolve_screen_strategy(request.criteria_names)
    if strategy is None:
        _refuse_bar_path_options(request)
    if request.universe and strategy is None:
        raise UnscreenableStrategyError(
            f"--universe needs a criterion that names a strategy, because only "
            f"a strategy carries a bar rule to evaluate; {request.criteria_names} "
            "names TradingView filters only, which have nothing to run against "
            "a local universe."
        )
    if strategy is not None:
        field = (
            resolve_universe_field(
                request.universe,
                request.market,
                config_path=request.universe_config,
                dynamic_base=request.dynamic_base,
                dynamic_size=request.dynamic_size,
                dynamic_lookback=request.dynamic_lookback,
                dynamic_rebalance=request.dynamic_rebalance,
            )
            if request.universe
            else None
        )
        label = screen_label(
            request.criteria_names,
            strategy=strategy,
            universe=request.universe,
            fingerprint=settings_fingerprint(
                resolve_screen_gates(
                    strategy,
                    market=request.market,
                    overrides=request.gate_overrides,
                ),
                price_adjustment=request.price_adjustment,
                interval=request.interval,
                universe_policy=(
                    field.policy if field is not None else {"field": "tv_full"}
                ),
            ),
        )
        return _finish_screen(
            request, label, *_run_bar_screen(request, strategy, field)
        )

    selection = resolve_criteria(request.criteria_names)
    filters = _with_market_price_floor(selection.filters, market=request.market)
    scorer = (
        resolve_scorer(request.criteria_names, strict=False)
        if request.order_by == OUTPUT_SCORE_COLUMN
        else None
    )

    total, df, as_of = scan(
        market=request.market,
        filters=filters,
        limit=request.limit,
        order_by=request.order_by,
        detail=request.detail,
        cache_ttl=parse_ttl(request.cache_ttl, default=900),
        refresh=request.refresh,
        scorer=scorer,
        price_adjustment=request.price_adjustment,
        strict=request.strict,
        timeout=request.timeout,
        retries=request.retries,
    )

    return _finish_screen(request, selection.label, total, df, as_of)


def _finish_screen(
    request: ScreenRequest,
    label: str,
    total: int,
    df: pd.DataFrame,
    as_of: datetime,
) -> ScreenOutcome:
    as_of = as_of.replace(tzinfo=UTC) if as_of.tzinfo is None else as_of.astimezone(UTC)
    if request.earnings or request.earnings_buffer is not None:
        df = enrich_days_to_earnings(df, request.market)
    if request.earnings_buffer is not None:
        no_known_dates = not df.empty and (
            "days_to_earnings" not in df.columns or df["days_to_earnings"].isna().all()
        )
        if request.market == "india" and no_known_dates:
            LOG.warning(
                "--earnings-buffer %d on india had no upcoming earnings dates "
                "for any row, so nothing was filtered.",
                request.earnings_buffer,
            )
        df = filter_earnings_buffer(df, request.earnings_buffer)

    if request.output_csv:
        return ScreenOutcome(
            mode=ScreenMode.CSV,
            market=request.market,
            label=label,
            total=total,
            df=df,
            as_of=as_of,
        )

    run_id = save_run(request.market, label, total, df)
    prev = previous_run(request.market, label, run_id)
    if prev is None:
        added: list[str] = []
        removed: list[str] = []
        first_run = True
    else:
        added, removed = diff(df, prev)
        first_run = False

    generated_report = request.report_path
    if generated_report is None and not (
        request.skip_temp_report and not request.open_report
    ):
        generated_report = temp_report_path("screen")

    render_report: Callable[[], Path] | None = None
    if generated_report is not None:
        report_path = generated_report

        def render() -> Path:
            return render_screen_report(
                df,
                total,
                request.market,
                label,
                report_path,
                added=added,
                removed=removed,
                first_run=first_run,
                detail=request.detail,
                refresh=request.refresh,
                cache_ttl=request.cache_ttl,
                order_by=request.order_by,
            )

        if request.defer_report:
            render_report = render
        else:
            render()

    return ScreenOutcome(
        mode=ScreenMode.RESULTS,
        market=request.market,
        label=label,
        total=total,
        df=df,
        as_of=as_of,
        added=tuple(added),
        removed=tuple(removed),
        first_run=first_run,
        report_path=generated_report,
        render_report=render_report,
    )


__all__ = [
    "ScreenMode",
    "ScreenOutcome",
    "ScreenRequest",
    "SignalRow",
    "run_screen_workflow",
]
