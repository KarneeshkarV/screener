"""Trade-date prices from the local NSE cash-market archive."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from screener.symbols import tv_to_nse


def apply_nse_exchange_prices(panel: dict[str, pd.DataFrame], archive: Path) -> None:
    """Use matching NSE prints without adding bars or changing the return series."""
    names = {
        ticker: tv_to_nse(ticker, strip_suffix=True)
        for ticker, frame in panel.items()
        if ticker.endswith(".NS") and not frame.empty and "raw_close" in frame
    }
    if not names or not archive.is_file():
        return
    # One filtered read for the entire batch. Never look up today's entity
    # name or apply an NSE price to a BSE fallback.
    prices = pd.read_parquet(
        archive,
        columns=["symbol", "date", "open", "high", "low", "close"],
        filters=[
            ("symbol", "in", list(names.values())),
            ("series", "=", "EQ"),
            ("date", ">=", min(panel[t].index.min() for t in names)),
            ("date", "<=", max(panel[t].index.max() for t in names)),
        ],
    )
    by_symbol = dict(tuple(prices.groupby("symbol", sort=False)))
    for ticker, symbol in names.items():
        if symbol not in by_symbol:
            continue
        bars = panel[ticker]
        exchange = by_symbol[symbol].set_index("date").drop(columns="symbol")
        exchange = exchange[~exchange.index.duplicated(keep=False)].reindex(bars.index)
        valid = (np.isfinite(exchange) & (exchange > 0)).all(axis=1) & (bars.close > 0)
        if not valid.any():
            continue
        # Bonuses and demergers need not appear in Yahoo's split events.
        # Put all four exchange prints on the same scale as the signal close.
        out = bars.copy()
        scale = exchange.close / bars.close
        for column in ("open", "high", "low"):
            # A round trip through the scale can put a tied high below the
            # adjusted close (or a tied low above it) by one floating-point step.
            adjusted = (exchange[column] / scale).mask(
                exchange[column] == exchange.close, bars.close
            )
            out[column] = bars[column].where(~valid, adjusted)
        out["raw_close"] = bars.raw_close.where(~valid, exchange.close)
        panel[ticker] = out
