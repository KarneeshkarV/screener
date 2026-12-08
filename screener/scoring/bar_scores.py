from __future__ import annotations

import logging
from collections.abc import Iterable
from datetime import date
from typing import TYPE_CHECKING, Any, Literal

import pandas as pd

from screener.factors import PriceScoreSpec, eligible_mask, score_bars
from screener.scoring.components import percentile

if TYPE_CHECKING:
    from screener.backtester.data import PriceFetcher

LOG = logging.getLogger(__name__)

_CALENDAR_DAYS_PER_SESSION = 1.6
_CALENDAR_SLACK_DAYS = 45

TICKER_COLUMN = "ticker"

PERCENTILE_SCALE = 100.0

PriceAdjustment = Literal["full", "splits_only", "none"]

DEFAULT_PRICE_ADJUSTMENT: PriceAdjustment = "full"

_PRICE_ADJUSTMENTS: frozenset[str] = frozenset(("full", "splits_only", "none"))

STALE_BAR_ALLOWANCE_DAYS = 10


def _fetch_start(as_of: date, lookback: int) -> date:
    span = int(lookback * _CALENDAR_DAYS_PER_SESSION) + _CALENDAR_SLACK_DAYS
    return (pd.Timestamp(as_of) - pd.Timedelta(days=span)).date()


def _stale_last_bar(series: pd.Series, as_of: date) -> bool:
    index = series.index
    if not isinstance(index, pd.DatetimeIndex) or len(index) == 0:
        return False
    try:
        gap_days = (pd.Timestamp(as_of) - index[-1]).days
    except TypeError:
        return False
    return gap_days > STALE_BAR_ALLOWANCE_DAYS


def _last_value(series: pd.Series, as_of: date) -> float:
    if series.empty or _stale_last_bar(series, as_of):
        return float("nan")
    return float(series.iloc[-1])


def _resolve_price_adjustment(price_adjustment: str) -> bool:
    if price_adjustment not in _PRICE_ADJUSTMENTS:
        raise ValueError(
            f"unknown price_adjustment {price_adjustment!r}; expected one of "
            f"{sorted(_PRICE_ADJUSTMENTS)} (the same spellings the backtester's "
            "--price-adjustment accepts, so both sides of the shared score "
            "layer adjust closes identically)"
        )
    return price_adjustment == "full"


def _log_missing_price_data(
    spec: PriceScoreSpec,
    *,
    total: int,
    no_price_data: int,
    short_history: int,
    stale_price_data: int = 0,
) -> None:
    if short_history:
        LOG.info(
            "%d/%d scanned tickers have too little history for scorer %r "
            "(needs %d sessions); dropped as ineligible.",
            short_history,
            total,
            spec.name,
            spec.required_lookback,
        )
    if stale_price_data:
        LOG.info(
            "%d/%d scanned tickers have a stale last bar for scorer %r. The "
            "fetch worked and history is long enough, but the newest bar "
            "predates the scan date by more than %d calendar days, so price "
            "coverage likely stopped. Dropped as untradeable instead of "
            "ranking on a months-old value.",
            stale_price_data,
            total,
            spec.name,
            STALE_BAR_ALLOWANCE_DAYS,
        )
    if not no_price_data:
        return
    message = (
        "%d/%d scanned tickers returned no price bars at all for scorer %r: "
        "the price provider failed, was rate limited, or does not list them. "
        "They are dropped unscored, so the result count understates the scan."
    )
    args = (no_price_data, total, spec.name)
    if no_price_data == total:
        LOG.error(
            "No price data for ANY scanned ticker. " + message + " Treat this "
            "as a price-provider outage, not as an empty screen.",
            *args,
        )
    else:
        LOG.warning(message, *args)


def _log_floor_drops(
    spec: PriceScoreSpec, *, total: int, below_floor: int, survivors: int
) -> None:
    if spec.eligible_above is None or not below_floor:
        return
    detail = (
        "%d/%d scanned tickers have a %s value at or below the recipe's "
        "eligible_above floor (%g). Dropped as ineligible."
    )
    args = (below_floor, total, spec.name, spec.eligible_above)
    if survivors == 0:
        LOG.warning(
            "No name passed the recipe's floor. " + detail + " This is not "
            '"nothing matched your filters". The scan matched, and every '
            "matched name failed the recipe's own eligibility floor.",
            *args,
        )
    else:
        LOG.info(detail, *args)


def bar_scores_for_tickers(
    tickers: Iterable[str],
    spec: PriceScoreSpec,
    *,
    market: str,
    as_of: date | None = None,
    fetcher: "PriceFetcher | None" = None,
    refresh: bool = False,
    price_adjustment: PriceAdjustment = DEFAULT_PRICE_ADJUSTMENT,
    strict: bool = False,
) -> dict[str, float]:
    from screener.backtester.data import build_price_fetcher, tv_to_yf

    auto_adjust = _resolve_price_adjustment(price_adjustment)
    symbols = [str(t) for t in tickers if isinstance(t, str) or pd.notna(t)]
    if not symbols:
        return {}
    resolved_as_of = as_of or date.today()
    yf_by_tv = {tv: tv_to_yf(tv, market) for tv in symbols}
    active = fetcher or build_price_fetcher(
        refresh=refresh, auto_adjust=auto_adjust, strict=strict
    )
    panel = active.fetch(
        list(dict.fromkeys(yf_by_tv.values())),
        _fetch_start(resolved_as_of, spec.required_lookback),
        resolved_as_of,
    )
    if price_adjustment == "splits_only":
        from screener.backtester.data import (
            apply_splits_only_adjustment,
            warn_unadjustable_fmp_frames,
        )

        warn_unadjustable_fmp_frames(panel)
        panel = apply_splits_only_adjustment(panel)
    scores: dict[str, float] = {}
    no_price_data = 0
    short_history = 0
    stale_price_data = 0
    for tv, yf_symbol in yf_by_tv.items():
        bars = panel.get(yf_symbol)
        if bars is None or bars.empty or "close" not in bars.columns:
            no_price_data += 1
            scores[tv] = float("nan")
            continue
        scored_series = score_bars(spec, bars)
        score = _last_value(scored_series, resolved_as_of)
        if score != score:
            if _stale_last_bar(scored_series, resolved_as_of):
                stale_price_data += 1
            else:
                short_history += 1
        scores[tv] = score
    _log_missing_price_data(
        spec,
        total=len(scores),
        no_price_data=no_price_data,
        short_history=short_history,
        stale_price_data=stale_price_data,
    )
    return scores


def apply_bar_score(
    df: pd.DataFrame,
    spec: PriceScoreSpec,
    *,
    market: str,
    output_column: str,
    as_of: date | None = None,
    fetcher: "PriceFetcher | None" = None,
    refresh: bool = False,
    price_adjustment: PriceAdjustment = DEFAULT_PRICE_ADJUSTMENT,
    strict: bool = False,
) -> pd.DataFrame:
    if df.empty:
        empty = df.assign(**{output_column: pd.Series(dtype=float)})
        if spec.aux_column:
            empty = empty.assign(**{spec.aux_column: pd.Series(dtype=float)})
        return empty
    if TICKER_COLUMN not in df.columns:
        raise KeyError(
            f"bar-derived scorer {spec.name!r} needs a {TICKER_COLUMN!r} column "
            "to resolve price history for the scanned rows"
        )
    scores = bar_scores_for_tickers(
        df[TICKER_COLUMN].tolist(),
        spec,
        market=market,
        as_of=as_of,
        fetcher=fetcher,
        refresh=refresh,
        price_adjustment=price_adjustment,
        strict=strict,
    )
    mapped: Any = df[TICKER_COLUMN].map(scores)
    raw = pd.to_numeric(mapped, errors="coerce").astype(float)
    scored = df if not spec.aux_column else df.assign(**{spec.aux_column: raw})
    candidates = eligible_mask(spec, raw)
    _log_floor_drops(
        spec,
        total=len(raw),
        below_floor=int((raw.notna() & ~candidates).sum()),
        survivors=int(candidates.sum()),
    )
    scored = scored[candidates]
    ranked = PERCENTILE_SCALE * percentile(raw[candidates])
    return scored.assign(**{output_column: ranked})


__all__ = [
    "DEFAULT_PRICE_ADJUSTMENT",
    "PERCENTILE_SCALE",
    "TICKER_COLUMN",
    "PriceAdjustment",
    "apply_bar_score",
    "bar_scores_for_tickers",
]
