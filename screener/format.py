from __future__ import annotations

import math


def is_missing(v) -> bool:
    return v is None or (isinstance(v, float) and math.isnan(v))


def fmt_float(v, ndp: int = 2) -> str:
    if is_missing(v):
        return "-"
    return f"{v:.{ndp}f}"


def fmt_pct(v) -> str:
    if is_missing(v):
        return "-"
    return f"{v:+.2f}%"


def fmt_money(v) -> str:
    if is_missing(v):
        return "-"
    return f"{v:,.2f}"


def fmt_volume(v) -> str:
    if is_missing(v):
        return "-"
    if v >= 1e9:
        return f"{v / 1e9:.2f}B"
    if v >= 1e6:
        return f"{v / 1e6:.2f}M"
    if v >= 1e3:
        return f"{v / 1e3:.1f}K"
    return f"{v:,.0f}"


def fmt_mcap(v) -> str:
    if is_missing(v):
        return "-"
    if v >= 1e12:
        return f"{v / 1e12:.2f}T"
    if v >= 1e9:
        return f"{v / 1e9:.2f}B"
    if v >= 1e6:
        return f"{v / 1e6:.1f}M"
    return f"{v:,.0f}"


def fmt_mcap_india(v) -> str:
    if is_missing(v):
        return "-"
    if v >= 1e12:
        return f"{v / 1e12:.2f} Lakh Cr"
    if v >= 1e7:
        return f"{v / 1e7:,.2f} Cr"
    if v >= 1e5:
        return f"{v / 1e5:.1f} Lakh"
    return f"{v:,.0f}"


def fmt_mcap_for_market(v, market: str = "") -> str:
    if str(market).lower() == "india":
        return fmt_mcap_india(v)
    return fmt_mcap(v)
