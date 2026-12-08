from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date
from typing import TYPE_CHECKING, Literal, TypeVar

import pandas as pd

from screener._registry import Registry
from screener.factors import PriceScoreSpec, get_price_score
from screener.scoring.bar_scores import DEFAULT_PRICE_ADJUSTMENT, PriceAdjustment

if TYPE_CHECKING:
    from screener.backtester.data import PriceFetcher

ScoreFn = Callable[[pd.DataFrame], pd.Series]
_RegisteredScoreFn = TypeVar("_RegisteredScoreFn", bound=ScoreFn)

ScoreDataSource = Literal["snapshot", "bars"]
SNAPSHOT_SOURCE: ScoreDataSource = "snapshot"
BARS_SOURCE: ScoreDataSource = "bars"

OUTPUT_SCORE_COLUMN = "setup_score"
DEFAULT_SCORER_NAME = "ema"

registry: Registry[ScoreFn] = Registry("scorer")


@dataclass(frozen=True)
class ScoreSpec:
    name: str
    columns: tuple[str, ...]
    score_fn: ScoreFn
    description: str = ""
    data_source: ScoreDataSource = SNAPSHOT_SOURCE
    bar_score: PriceScoreSpec | None = None


def _bar_derived_score_fn(name: str) -> ScoreFn:

    def _fail(_df: pd.DataFrame) -> pd.Series:
        raise TypeError(
            f"scorer {name!r} is bar-derived: score it with apply_score(..., "
            "market=...) so its price history can be loaded, not from the "
            "TradingView snapshot row"
        )

    return _fail


def register_bar_scorer(
    name: str,
    price_score_name: str,
    *,
    description: str = "",
) -> None:
    spec = get_price_score(price_score_name)
    registry.add(
        name,
        _bar_derived_score_fn(name),
        columns=(),
        description=description or spec.description,
        data_source=BARS_SOURCE,
        bar_score=spec,
    )


def scorer(
    name: str,
    *,
    columns: Sequence[str] = (),
    description: str = "",
    data_source: ScoreDataSource,
) -> Callable[[_RegisteredScoreFn], _RegisteredScoreFn]:

    def _wrap(fn: _RegisteredScoreFn) -> _RegisteredScoreFn:
        registry.add(
            name,
            fn,
            columns=tuple(columns),
            description=description,
            data_source=data_source,
        )
        return fn

    return _wrap


def get_scorer(name: str) -> ScoreSpec:
    fn = registry.get(name)
    meta = registry.meta(name)
    return ScoreSpec(
        name=name,
        columns=tuple(meta.get("columns", ())),
        score_fn=fn,
        description=str(meta.get("description", "")),
        data_source=meta.get("data_source", SNAPSHOT_SOURCE),
        bar_score=meta.get("bar_score"),
    )


def default_scorer() -> ScoreSpec:
    return get_scorer(DEFAULT_SCORER_NAME)


class IncompatibleScorerBlendError(ValueError): ...


def resolve_scorer(names: Sequence[str], *, strict: bool = True) -> ScoreSpec:
    selected = tuple(names)
    if not selected:
        raise ValueError("resolve_scorer requires at least one criterion name")
    if not strict:
        try:
            return resolve_scorer(selected)
        except KeyError:
            return default_scorer()
    if len(selected) == 1:
        return get_scorer(selected[0])

    specs = [get_scorer(name) for name in selected]
    bar_derived = [spec.name for spec in specs if spec.bar_score is not None]
    if bar_derived:
        raise IncompatibleScorerBlendError(
            "cannot blend bar-derived scorer(s) "
            f"{sorted(bar_derived)} with other criteria: a bar-derived "
            "percentile is computed from price history, not from the snapshot "
            "row. Screen them one criterion at a time."
        )
    columns: list[str] = []
    seen: set[str] = set()
    for spec in specs:
        for col in spec.columns:
            if col not in seen:
                seen.add(col)
                columns.append(col)

    descriptions = [s.description for s in specs if s.description]
    label = "+".join(selected)

    def blended(df: pd.DataFrame) -> pd.Series:
        parts = [spec.score_fn(df) for spec in specs]
        stacked = pd.concat(parts, axis=1)
        return stacked.mean(axis=1)

    return ScoreSpec(
        name=label,
        columns=tuple(columns),
        score_fn=blended,
        description="Equal blend: " + "; ".join(descriptions)
        if descriptions
        else f"Equal blend of {label}",
    )


class SnapshotOnlyScorerError(ValueError): ...


def ensure_backtestable_scorer(name: str) -> None:
    fn = registry.get_optional(name)
    if fn is None:
        return
    spec = get_scorer(name)
    if spec.data_source == BARS_SOURCE:
        return
    raise SnapshotOnlyScorerError(
        f"{name!r} is a screen-only scorer (data_source={spec.data_source!r}) "
        "and cannot be used in the backtest path: it reads TradingView "
        "snapshot columns, which carry only today's values, so replaying them "
        "through history is lookahead. Use a bar-derived factor strategy "
        f"instead (backtestable scorers: {sorted(backtestable_scorer_names())})."
    )


def backtestable_scorer_names() -> list[str]:
    return [
        name
        for name in registry.names()
        if registry.meta(name).get("data_source") == BARS_SOURCE
    ]


def apply_score(
    df: pd.DataFrame,
    spec: ScoreSpec,
    *,
    market: str | None = None,
    as_of: date | None = None,
    fetcher: "PriceFetcher | None" = None,
    refresh: bool = False,
    price_adjustment: PriceAdjustment = DEFAULT_PRICE_ADJUSTMENT,
    strict: bool = False,
) -> pd.DataFrame:
    if df.empty:
        return df.assign(**{OUTPUT_SCORE_COLUMN: pd.Series(dtype=float)})
    if spec.bar_score is not None:
        if market is None:
            raise ValueError(
                f"scorer {spec.name!r} is bar-derived and needs a market to "
                "resolve price history; pass apply_score(..., market=...)"
            )
        from screener.scoring.bar_scores import apply_bar_score

        return apply_bar_score(
            df,
            spec.bar_score,
            market=market,
            output_column=OUTPUT_SCORE_COLUMN,
            as_of=as_of,
            fetcher=fetcher,
            refresh=refresh,
            price_adjustment=price_adjustment,
            strict=strict,
        )
    scores = spec.score_fn(df)
    return df.assign(**{OUTPUT_SCORE_COLUMN: pd.to_numeric(scores, errors="coerce")})


def _register_plugins() -> None:
    from screener.scoring.plugins import fundamental, technical  # noqa: F401


_register_plugins()

SCORERS: dict[str, ScoreFn] = registry.as_dict()

__all__ = [
    "BARS_SOURCE",
    "DEFAULT_PRICE_ADJUSTMENT",
    "DEFAULT_SCORER_NAME",
    "OUTPUT_SCORE_COLUMN",
    "PriceAdjustment",
    "SCORERS",
    "SNAPSHOT_SOURCE",
    "ScoreDataSource",
    "ScoreFn",
    "ScoreSpec",
    "IncompatibleScorerBlendError",
    "SnapshotOnlyScorerError",
    "apply_score",
    "backtestable_scorer_names",
    "default_scorer",
    "ensure_backtestable_scorer",
    "get_scorer",
    "register_bar_scorer",
    "registry",
    "resolve_scorer",
    "scorer",
]
