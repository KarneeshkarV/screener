from __future__ import annotations

import logging
from datetime import date
from typing import Protocol

from screener.options.models import OptionChain, OptionsMarket


class OptionsProvider(Protocol):
    def fetch_chain(
        self,
        symbol: str,
        market: OptionsMarket,
        expiry: date | None = None,
        *,
        refresh: bool = False,
    ) -> OptionChain | None: ...


LOG = logging.getLogger(__name__)


class FallbackOptionsProvider:
    def __init__(self, *providers: OptionsProvider) -> None:
        self.providers = tuple(providers)

    def fetch_chain(
        self,
        symbol: str,
        market: OptionsMarket,
        expiry: date | None = None,
        *,
        refresh: bool = False,
    ) -> OptionChain | None:
        for provider in self.providers:
            try:
                chain = provider.fetch_chain(symbol, market, expiry, refresh=refresh)
            except Exception as exc:
                LOG.warning(
                    "options provider %s failed for %s: %s",
                    type(provider).__name__,
                    symbol,
                    exc,
                )
                continue
            if chain is not None:
                return chain
        return None


def default_us_provider() -> FallbackOptionsProvider:
    from screener.options.cboe import CboeOptionsProvider
    from screener.options.yf_chain import YFinanceOptionsProvider

    return FallbackOptionsProvider(CboeOptionsProvider(), YFinanceOptionsProvider())


__all__ = ["FallbackOptionsProvider", "OptionsProvider", "default_us_provider"]
