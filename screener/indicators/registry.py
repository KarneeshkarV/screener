from __future__ import annotations

from collections.abc import Callable
from typing import Any, TypeVar, cast

from screener._registry import Registry

IndicatorFn = Callable[..., Any]

F = TypeVar("F", bound=IndicatorFn)

registry: Registry[IndicatorFn] = Registry("indicator")


def indicator(name: str, **meta) -> Callable[[F], F]:
    return cast(Callable[[F], F], registry.register(name, **meta))


def _register_plugins() -> None:
    from screener.indicators.plugins import (  # noqa: F401
        atr,
        bollinger_bands,
        ema,
        heikin_ashi,
        rma,
        rsi,
        sar,
        sma,
        stdev,
        supertrend,
    )


_register_plugins()


__all__ = ["IndicatorFn", "indicator", "registry"]
