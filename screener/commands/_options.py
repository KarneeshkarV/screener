"""Click options and CLI-side helpers shared by commands across packages.

Domain modules such as ``screener.markets`` hold data only; the Click layer
that exposes them as options lives here.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any, TypeVar

import click

from screener.markets import MARKET_NAMES

if TYPE_CHECKING:
    from screener.backtester.data import PriceFetcher

F = TypeVar("F", bound=Callable[..., Any])


def market_option(
    *,
    default: str = "india",
    choices: tuple[str, ...] = MARKET_NAMES,
    help: str = "Market to screen.",
    show_default: bool = False,
) -> Callable[[F], F]:
    return click.option(
        "-m",
        "--market",
        type=click.Choice(list(choices)),
        default=default,
        show_default=show_default,
        help=help,
    )


def as_of_option(
    *,
    param_name: str = "as_of_arg",
    required: bool = False,
    help: str = "Trading date to evaluate (default: today).",
) -> Callable[[F], F]:
    return click.option(
        "--as-of",
        param_name,
        required=required,
        type=click.DateTime(formats=["%Y-%m-%d"]),
        default=None,
        help=help,
    )


def get_price_fetcher(
    ctx_obj_or_none: PriceFetcher | None,
    *,
    builder: Callable[..., PriceFetcher] | None = None,
    **build_kwargs: Any,
) -> PriceFetcher:
    if ctx_obj_or_none:
        return ctx_obj_or_none
    if builder is None:
        from screener.backtester.data import build_price_fetcher

        builder = build_price_fetcher
    return builder(**build_kwargs)
