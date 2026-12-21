"""Trade-date prices and sessions from the local NSE cash-market archive."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from screener.logging_config import get_logger
from screener.symbols import tv_to_nse

_INDIAN_SUFFIXES = (".NS", ".BO", "^NSEI", "^BSESN")
_SHORT_HISTORY_SESSIONS = 10
_OHLC = ("open", "high", "low", "close")


def drop_false_nse_sessions(panel: dict[str, pd.DataFrame], archive: Path) -> None:
    """Remove vendor bars dated on days when the exchange was closed."""
    names = [
        ticker
        for ticker, frame in panel.items()
        if ticker.endswith(_INDIAN_SUFFIXES) and not frame.empty
    ]
    if not names or not archive.is_file():
        return
    dates = pd.read_parquet(archive, columns=["date"])["date"].unique()
    sessions = pd.DatetimeIndex(dates)
    if sessions.empty:
        return
    for ticker in names:
        bars = panel[ticker]
        days = pd.DatetimeIndex(bars.index)
        outside = (
            (days >= sessions.min()) & (days <= sessions.max()) & ~days.isin(sessions)
        )
        # The archive download can miss a weekday, so a traded weekday stays.
        false = outside & (bars["volume"].eq(0) | (days.dayofweek >= 5))
        if false.any():
            panel[ticker] = bars[~false]


def _entity_symbols(symbols: set[str], archive: Path) -> dict[str, str]:
    """Map every NSE symbol the requested securities traded under to the request."""
    owner = {symbol: symbol for symbol in symbols}
    path = archive.with_name("entity_map.csv")
    if not path.is_file():
        return owner
    mapping = pd.read_csv(path, dtype=str, keep_default_na=False)
    for symbol, entity in zip(mapping["symbol"], mapping["entity"], strict=True):
        if entity in symbols:
            owner.setdefault(symbol, entity)
    return owner


def apply_nse_exchange_prices(panel: dict[str, pd.DataFrame], archive: Path) -> None:
    """Use matching NSE prints without adding bars.

    The adjusted close, and so the return series, stays the vendor's. The one
    exception is a zero-volume bar on a day the exchange traded: the vendor
    repeated the previous close, so the whole bar comes from the exchange.
    """
    names = {
        ticker: tv_to_nse(ticker, strip_suffix=True)
        for ticker, frame in panel.items()
        if ticker.endswith(".NS") and not frame.empty and "raw_close" in frame
    }
    if not names or not archive.is_file():
        return
    owner = _entity_symbols(set(names.values()), archive)
    # One filtered read for the entire batch. A BSE fallback has a .BO ticker
    # and never takes an NSE price.
    prices = pd.read_parquet(
        archive,
        columns=["symbol", "date", "open", "high", "low", "close", "volume"],
        filters=[
            ("symbol", "in", list(owner)),
            ("series", "=", "EQ"),
            ("date", ">=", min(panel[t].index.min() for t in names)),
            ("date", "<=", max(panel[t].index.max() for t in names)),
        ],
    )
    prices["entity"] = prices["symbol"].map(owner)
    # The requested symbol wins a day on which a linked symbol also traded.
    prices["linked"] = prices["symbol"] != prices["entity"]
    first = prices.groupby(["entity", "date"])["linked"].transform("min")
    prices = prices[prices["linked"] == first].drop(columns=["symbol", "linked"])
    by_symbol = dict(tuple(prices.groupby("entity", sort=False)))
    short: list[str] = []
    for ticker, symbol in names.items():
        if symbol not in by_symbol:
            continue
        bars = panel[ticker]
        exchange = by_symbol[symbol].set_index("date").drop(columns="entity")
        exchange = exchange[~exchange.index.duplicated(keep=False)]
        if (exchange.index > bars.index.max()).sum() > _SHORT_HISTORY_SESSIONS:
            short.append(ticker)
        panel[ticker] = _with_exchange_prints(bars, exchange.reindex(bars.index))
    if short:
        get_logger(__name__).warning(
            "price_history_ends_before_nse",
            count=len(short),
            tickers=sorted(short)[:20],
        )


def _with_exchange_prints(bars: pd.DataFrame, exchange: pd.DataFrame) -> pd.DataFrame:
    prints = {name: exchange[name].to_numpy(float) for name in _OHLC}
    close = bars["close"].to_numpy(float)
    valid = close > 0
    for values in prints.values():
        valid &= np.isfinite(values) & (values > 0)
    if not valid.any():
        return bars
    updates: dict[str, np.ndarray] = {}
    # Bonuses and demergers need not appear in Yahoo's split events.
    # Put all four exchange prints on the same scale as the signal close.
    with np.errstate(divide="ignore", invalid="ignore"):
        scale = prints["close"] / close
    repeated = (
        valid
        & (bars["volume"].to_numpy(float) == 0)
        & (exchange["volume"].to_numpy(float) > 0)
    )
    if repeated.any():
        scale, repeated = _scale_of_repeated_bars(bars, scale, valid, repeated)
        rebuilt = np.where(repeated, prints["close"] / scale, close)
        updates = _rebuilt_columns(bars, exchange, repeated, rebuilt / close)
        updates["close"] = close = rebuilt
    for name in ("open", "high", "low"):
        # A round trip through the scale can put a tied high below the
        # adjusted close (or a tied low above it) by one floating-point step.
        tied = prints[name] == prints["close"]
        with np.errstate(divide="ignore", invalid="ignore"):
            adjusted = np.where(tied, close, prints[name] / scale)
        updates[name] = np.where(valid, adjusted, bars[name].to_numpy(float))
    updates["raw_close"] = np.where(
        valid, prints["close"], bars["raw_close"].to_numpy(float)
    )
    return bars.assign(**updates)


def _scale_of_repeated_bars(
    bars: pd.DataFrame, scale: np.ndarray, valid: np.ndarray, repeated: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Take the scale of a repeated bar from the nearest sound bar."""
    known = pd.Series(np.where(valid & ~repeated, scale, np.nan))
    ex_date = np.zeros(len(bars), dtype=bool)
    for column in ("dividend", "stock_splits"):
        if column in bars:
            ex_date |= bars[column].fillna(0).to_numpy(float) != 0
    after = known.bfill()
    nearest = known.ffill().where(~ex_date, after).fillna(after).to_numpy()
    repeated = repeated & np.isfinite(nearest)
    return np.where(repeated, nearest, scale), repeated


def _rebuilt_columns(
    bars: pd.DataFrame, exchange: pd.DataFrame, repeated: np.ndarray, move: np.ndarray
) -> dict[str, np.ndarray]:
    volume = exchange["volume"].to_numpy(float)
    split_factor = (
        bars["raw_split_factor"].to_numpy(float) if "raw_split_factor" in bars else 1.0
    )
    columns = {
        "volume": np.where(
            repeated, volume * split_factor, bars["volume"].to_numpy(float)
        )
    }
    if "adj_close" in bars:
        columns["adj_close"] = np.where(
            repeated, bars["adj_close"] * move, bars["adj_close"]
        )
    if "dollar_volume" in bars:
        columns["dollar_volume"] = np.where(
            repeated, exchange["close"] * volume, bars["dollar_volume"]
        )
    return columns
