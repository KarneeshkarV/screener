from __future__ import annotations

#: ``dividends_yield_current`` rather than ``dividends_yield``: the latter is
#: distorted on some listings - it reports 6.37% for Alphabet's GOOGM line,
#: whose actual yield is the 0.25% ``dividends_yield_current`` gives.
DIVIDEND_YIELD_COLUMN = "dividends_yield_current"

__all__ = ["DIVIDEND_YIELD_COLUMN"]
