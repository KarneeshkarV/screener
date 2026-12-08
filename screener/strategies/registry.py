from __future__ import annotations

from functools import lru_cache
from typing import cast

import numpy as np
import pandas as pd
from pydantic import BaseModel

from screener.backtester.pine import (
    FUNC_NAMES,
    SERIES_NAMES,
    Name,
    Node,
    PineError,
    _call_names,
    evaluate,
    parse,
)
from screener.strategies.base import StrategyFn
from screener.strategies.spec import (
    CallableStrategySpec,
    apply_bar_columns,
    DerivedView,
    ExpressionStrategySpec,
    StrategySpec,
    discover_plugins,
    is_derived_from_bar_columns,
)
from screener.strategies.trades import ResearchTrade, _walk

discover_plugins()


@lru_cache(maxsize=None)
def _parsed(expr: str) -> Node:
    return parse(expr)


def _mask(expr: str | None, bars: pd.DataFrame) -> np.ndarray:
    if expr is None:
        return np.zeros(len(bars), dtype=bool)
    series = evaluate(_parsed(expr), bars)
    return series.fillna(False).to_numpy(dtype=bool)


def _identifiers(node: Node) -> set[str]:
    if isinstance(node, Name):
        return {node.name}
    found: set[str] = set()
    for value in node.__dict__.values():
        if isinstance(value, BaseModel):
            found |= _identifiers(cast(Node, value))
        elif isinstance(value, (list, tuple)):
            for item in value:
                if isinstance(item, BaseModel):
                    found |= _identifiers(cast(Node, item))
    return found


def _is_self_contained(spec: ExpressionStrategySpec) -> bool:
    if spec.prepare_bars is not None and not is_derived_from_bar_columns(
        spec.prepare_bars
    ):
        return False
    try:
        asts = [_parsed(spec.entry)]
        if spec.exit is not None:
            asts.append(_parsed(spec.exit))
    except PineError:
        return False
    names: set[str] = set()
    called: set[str] = set()
    for ast in asts:
        names |= _identifiers(ast)
        called |= _call_names(ast)
    if not called <= FUNC_NAMES:
        return False
    available = SERIES_NAMES | set(spec.bar_columns or ())
    return names <= available


_SYNTHESISED: dict[int, tuple[ExpressionStrategySpec, StrategyFn]] = {}


def _expression_callable(spec: ExpressionStrategySpec) -> StrategyFn:
    cached = _SYNTHESISED.get(id(spec))
    if cached is not None:
        return cached[1]

    def _run(df: pd.DataFrame) -> list[ResearchTrade]:
        bars = apply_bar_columns(spec.bar_columns, df)
        return _walk(
            _mask(spec.entry, bars),
            _mask(spec.exit, bars),
            bars["close"].to_numpy(dtype=float),
            bars["date"].values,
        )

    _run.__name__ = f"strat_{spec.name}"
    _run.__doc__ = f"Expression strategy {spec.name!r}: entry={spec.entry!r}."
    _SYNTHESISED[id(spec)] = (spec, _run)
    return _run


def _callable_of(spec: StrategySpec) -> StrategyFn | None:
    if isinstance(spec, CallableStrategySpec):
        return spec.callable_fn
    if isinstance(spec, ExpressionStrategySpec) and _is_self_contained(spec):
        return _expression_callable(spec)
    return None


STRATEGIES: DerivedView[StrategyFn] = DerivedView(_callable_of)
