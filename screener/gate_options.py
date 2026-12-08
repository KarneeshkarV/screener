from __future__ import annotations

from collections.abc import Callable
from typing import Any

import click

from screener.regime import TREND_LABELS

ADV_WINDOW_DEFAULT = 20

OptionDecorator = Callable[[Any], Any]

_MIN_PRICE = click.option(
    "--min-price",
    type=float,
    default=None,
    help=(
        "Minimum signal-day close to admit a ticker. Defaults to the market "
        "floor ($1 US / ₹10 India). Pass 0 to disable."
    ),
)

_MIN_AVG_DOLLAR_VOLUME = click.option(
    "--min-avg-dollar-volume",
    type=float,
    default=None,
    help=(
        "Minimum rolling-mean turnover in market currency (INR for India; close*volume) over --adv-window. "
        "Defaults to the market floor ($1,000 US / ₹100,000 India). Pass 0 to "
        "disable."
    ),
)

_ADV_WINDOW = click.option(
    "--adv-window",
    type=int,
    default=ADV_WINDOW_DEFAULT,
    help="Lookback bars for the average dollar-volume filter.",
)

_REGIME_FILTER = click.option(
    "--regime-filter",
    "regime_filter_args",
    multiple=True,
    type=click.Choice(list(TREND_LABELS)),
    help=(
        "Only allow entries on days whose benchmark trend regime matches "
        "(repeatable). Warmup days with an unknown regime are suppressed."
    ),
)

_SECTOR_NEUTRAL = click.option(
    "--sector-neutral",
    is_flag=True,
    default=False,
    help=(
        "Z-score rank_score within each sector group per day before ranking "
        "(factor strategies only; no-op when no rank_score column exists)."
    ),
)

_EARNINGS_BLACKOUT = click.option(
    "--earnings-blackout",
    "earnings_blackout_days",
    type=int,
    default=None,
    help=(
        "Suppress entry signals within N calendar days before (and including) "
        "a known earnings date for each ticker. Tickers with no known earnings "
        "dates remain eligible (a warning is recorded)."
    ),
)

_MIN_SCORE = click.option(
    "--min-score",
    type=float,
    default=None,
    help=(
        "Minimum setup_score (0-100) to admit a candidate. The score is a "
        "cross-sectional percentile of the day's eligible field, so this is a "
        "statement about standing in the field, not an absolute bar."
    ),
)

_GATE_OPTIONS: dict[str, OptionDecorator] = {
    "min-price": _MIN_PRICE,
    "min-avg-dollar-volume": _MIN_AVG_DOLLAR_VOLUME,
    "adv-window": _ADV_WINDOW,
    "regime-filter": _REGIME_FILTER,
    "sector-neutral": _SECTOR_NEUTRAL,
    "earnings-blackout": _EARNINGS_BLACKOUT,
    "min-score": _MIN_SCORE,
}

GATE_OPTION_NAMES = tuple(_GATE_OPTIONS)


def gate_options(*names: str) -> OptionDecorator:
    selected = names or GATE_OPTION_NAMES

    def decorator(command: Any) -> Any:
        for name in reversed(selected):
            command = _GATE_OPTIONS[name](command)
        return command

    return decorator


def gate_overrides(
    *,
    min_price: float | None = None,
    min_avg_dollar_volume: float | None = None,
    adv_window: int = ADV_WINDOW_DEFAULT,
    adv_window_was_explicit: bool = False,
    regime_filter_args: tuple[str, ...] = (),
    earnings_blackout_days: int | None = None,
    sector_neutral: bool = False,
    min_score: float | None = None,
) -> dict[str, Any]:
    overrides: dict[str, Any] = {}
    if min_price is not None:
        overrides["min_price"] = float(min_price)
    if min_avg_dollar_volume is not None:
        overrides["min_avg_dollar_volume"] = float(min_avg_dollar_volume)
    if adv_window_was_explicit or int(adv_window) != ADV_WINDOW_DEFAULT:
        overrides["avg_dollar_volume_window"] = int(adv_window)
    regime_filter = tuple(dict.fromkeys(regime_filter_args))
    if regime_filter:
        overrides["regime_filter"] = regime_filter
    if earnings_blackout_days is not None:
        overrides["earnings_blackout_days"] = int(earnings_blackout_days)
    if sector_neutral:
        overrides["sector_neutral"] = True
    if min_score is not None:
        overrides["min_score"] = float(min_score)
    return overrides
