from __future__ import annotations

# TradingView writes both ``&`` and ``-`` as ``_`` in Indian symbols, so the
# underscore alone cannot say which separator the real ticker uses. yfinance,
# FMP and the NSE bhavcopy all want the true separator (``M_M`` resolves
# nowhere; ``M&M`` resolves everywhere), and leaving the underscore in place
# silently drops the symbol from every screen.
#
# The ``&`` side is a small closed set, enumerated from NSE's EQUITY_L master
# list; every other underscore is a ``-``. Refresh from
# https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv if NSE lists a
# new ``&`` name.
_NSE_AMPERSAND_SYMBOLS = frozenset(
    {
        "ARE&M",
        "GMRP&UI",
        "GVT&D",
        "IL&FSENGG",
        "IL&FSTRANS",
        "J&KBANK",
        "M&M",
        "M&MFIN",
        "S&SPOWER",
        "SURANAT&P",
    }
)


def restore_india_separator(symbol: str) -> str:
    if "_" not in symbol:
        return symbol
    ampersand = symbol.replace("_", "&")
    if ampersand in _NSE_AMPERSAND_SYMBOLS:
        return ampersand
    return symbol.replace("_", "-")


def tv_to_yf(symbol: str, market: str) -> str:
    sym = symbol.strip().upper()
    if ":" in sym:
        exch, rest = sym.split(":", 1)
        if exch == "NSE":
            return f"{restore_india_separator(rest)}.NS"
        if exch == "BSE":
            return f"{restore_india_separator(rest)}.BO"
        return rest.replace(".", "-") if market == "us" else rest
    if market == "india":
        base, dot, suffix = sym.partition(".")
        base = restore_india_separator(base)
        return f"{base}{dot}{suffix}" if dot else f"{base}.NS"
    return sym.replace(".", "-") if market == "us" else sym


def tv_to_nse(symbol: str, *, strip_suffix: bool = False) -> str:
    if ":" in symbol:
        return restore_india_separator(symbol.split(":", 1)[1].upper())
    if strip_suffix:
        return restore_india_separator(
            symbol.replace(".NS", "").replace(".BO", "").upper()
        )
    base, dot, suffix = symbol.upper().partition(".")
    return f"{restore_india_separator(base)}{dot}{suffix}"


def normalize_symbol(value: str) -> str:
    normalized = value.strip()
    if not normalized:
        raise ValueError("symbol must not be empty")
    return normalized
