from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import TypeVar

import pandas as pd

from screener._registry import Registry
from screener.factors.fundamentals import (
    FUNDAMENTAL_COLUMNS,
    fundamental_provenance,
)


@dataclass(frozen=True)
class BarFeatures:
    close: pd.Series
    open: pd.Series | None = None
    high: pd.Series | None = None
    low: pd.Series | None = None
    volume: pd.Series | None = None
    benchmark_close: pd.Series | None = None
    fundamentals: Mapping[str, pd.Series] = field(default_factory=dict)
    fundamental_filing_lag_days: int | None = None
    fundamental_effective_date_kind: str | None = None

    def fundamental(self, name: str) -> pd.Series | None:
        return self.fundamentals.get(name)

    @classmethod
    def from_frame(
        cls,
        bars: pd.DataFrame,
        *,
        benchmark_close: pd.Series | None = None,
    ) -> BarFeatures:

        def _column(name: str) -> pd.Series | None:
            if name not in bars.columns:
                return None
            return pd.to_numeric(bars[name], errors="coerce").astype(float)

        close = _column("close")
        if close is None:
            raise KeyError("bar features require a 'close' column")
        aligned_benchmark = None
        if benchmark_close is not None:
            aligned_benchmark = (
                pd.to_numeric(benchmark_close, errors="coerce")
                .astype(float)
                .reindex(bars.index)
            )
        stamp = fundamental_provenance(bars)
        declared = set(stamp.columns) if stamp is not None else set()
        undeclared = sorted(
            name
            for name in FUNDAMENTAL_COLUMNS
            if name in bars.columns and name not in declared
        )
        if undeclared:
            raise ValueError(
                f"fundamental column(s) {undeclared} are on these bars without "
                "the point-in-time provenance stamp; a fundamental may only "
                "reach bars through merge_fundamentals_into_bars, which applies "
                "the filing lag. Direct assignment is lookahead."
            )
        fundamentals: dict[str, pd.Series] = {}
        for name in sorted(declared):
            series = _column(name)
            if series is not None:
                fundamentals[name] = series
        return cls(
            close=close,
            open=_column("open"),
            high=_column("high"),
            low=_column("low"),
            volume=_column("volume"),
            benchmark_close=aligned_benchmark,
            fundamentals=fundamentals,
            fundamental_filing_lag_days=(
                stamp.filing_lag_days if stamp is not None else None
            ),
            fundamental_effective_date_kind=(
                stamp.effective_date_kind if stamp is not None else None
            ),
        )


PriceScoreFn = Callable[[BarFeatures], pd.Series]
_RegisteredPriceScoreFn = TypeVar("_RegisteredPriceScoreFn", bound=PriceScoreFn)


@dataclass(frozen=True)
class PriceScoreSpec:
    name: str
    score_fn: PriceScoreFn
    required_lookback: int
    description: str = ""
    aux_column: str | None = None
    eligible_above: float | None = None


registry: Registry[PriceScoreSpec] = Registry("price score")


def price_score(
    name: str,
    *,
    required_lookback: int,
    description: str = "",
    aux_column: str | None = None,
    eligible_above: float | None = None,
) -> Callable[[_RegisteredPriceScoreFn], _RegisteredPriceScoreFn]:

    def _wrap(fn: _RegisteredPriceScoreFn) -> _RegisteredPriceScoreFn:
        registry.add(
            name,
            PriceScoreSpec(
                name=name,
                score_fn=fn,
                required_lookback=int(required_lookback),
                description=description,
                aux_column=aux_column,
                eligible_above=(
                    None if eligible_above is None else float(eligible_above)
                ),
            ),
        )
        return fn

    return _wrap


def eligible_mask(spec: PriceScoreSpec, scores: pd.Series) -> pd.Series:
    values = pd.to_numeric(scores, errors="coerce").astype(float)
    mask = values.notna()
    if spec.eligible_above is not None:
        mask &= values > spec.eligible_above
    return mask


def _format_threshold(value: float) -> str:
    return str(int(value)) if float(value).is_integer() else repr(float(value))


def entry_gate_expression(spec: PriceScoreSpec) -> str:
    if spec.aux_column is None or spec.eligible_above is None:
        raise ValueError(
            f"price score {spec.name!r} declares no entry gate: an expression "
            "needs both an aux_column to read and an eligible_above floor to "
            "compare it against"
        )
    return f"{spec.aux_column} > {_format_threshold(spec.eligible_above)}"


def get_price_score(name: str) -> PriceScoreSpec:
    return registry.get(name)


def get_price_score_optional(name: str | None) -> PriceScoreSpec | None:
    return registry.get_optional(name)


def score_bars(
    spec: PriceScoreSpec,
    bars: pd.DataFrame,
    *,
    benchmark_close: pd.Series | None = None,
) -> pd.Series:
    if bars is None or bars.empty:
        return pd.Series(dtype=float)
    features = BarFeatures.from_frame(bars, benchmark_close=benchmark_close)
    return spec.score_fn(features).reindex(bars.index).astype(float)


def score_panel(
    spec: PriceScoreSpec,
    bars_by_symbol: Mapping[str, pd.DataFrame],
    *,
    benchmark_close: pd.Series | None = None,
) -> dict[str, pd.Series]:
    return {
        symbol: score_bars(spec, bars, benchmark_close=benchmark_close)
        for symbol, bars in bars_by_symbol.items()
        if bars is not None and not bars.empty
    }


def _register_recipes() -> None:
    from screener.factors import recipes  # noqa: F401


_register_recipes()

__all__ = [
    "FUNDAMENTAL_COLUMNS",
    "BarFeatures",
    "PriceScoreFn",
    "PriceScoreSpec",
    "eligible_mask",
    "entry_gate_expression",
    "get_price_score",
    "get_price_score_optional",
    "price_score",
    "registry",
    "score_bars",
    "score_panel",
]
