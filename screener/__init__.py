"""Screening, ranking, and backtesting for US and Indian equities.

The supported surface for outside callers is re-exported here and defined in
:mod:`screener.api`; see that module's docstring for the usage contract.
Everything else under ``screener.`` is internal.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from screener.api import (
        ScreenMode,
        ScreenOutcome,
        ScreenRequest,
        SignalRow,
        StaleDataError,
        list_criteria,
        list_markets,
        list_universes,
        run_screen_workflow,
        screen,
    )


def _version() -> str:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version("screener")
    except PackageNotFoundError:
        return "0.0.0+unknown"


_EXPORTS = frozenset(
    {
        "DEFAULT_INTERVAL",
        "IntervalNotScreenableError",
        "ScreenMode",
        "ScreenOutcome",
        "ScreenRequest",
        "SignalRow",
        "StaleDataError",
        "StrategyProfile",
        "UnscreenableStrategyError",
        "list_criteria",
        "list_markets",
        "list_universes",
        "run_screen_workflow",
        "screen",
    }
)


def __getattr__(name: str) -> Any:
    if name == "__version__":
        return _version()
    if name in _EXPORTS:
        import screener.api

        return getattr(screener.api, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(_EXPORTS | {"__version__"})


__all__ = [
    "DEFAULT_INTERVAL",
    "IntervalNotScreenableError",
    "ScreenMode",
    "ScreenOutcome",
    "ScreenRequest",
    "SignalRow",
    "StaleDataError",
    "StrategyProfile",
    "UnscreenableStrategyError",
    "__version__",
    "list_criteria",
    "list_markets",
    "list_universes",
    "run_screen_workflow",
    "screen",
]
