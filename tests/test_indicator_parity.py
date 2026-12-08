from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from screener.backtester.pine import _atr as pine_atr
from screener.backtester.pine import _rsi as pine_rsi
from screener.indicators.plugins.atr import atr as pp_atr
from screener.indicators.plugins.ema import ema as pp_ema
from screener.indicators.plugins.rsi import rsi as pp_rsi
from screener.indicators.plugins.sma import sma as pp_sma


@pytest.fixture(scope="module")
def bars():
    np.random.seed(0)
    n = 500
    close = 100.0 + np.cumsum(np.random.randn(n) * 0.5)
    high = close + np.abs(np.random.randn(n) * 0.3)
    low = close - np.abs(np.random.randn(n) * 0.3)
    idx = pd.bdate_range("2020-01-01", periods=n)
    return pd.DataFrame(
        {"open": close, "high": high, "low": low, "close": close, "volume": 1_000_000},
        index=idx,
    )


def _aligned_mask(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return ~np.isnan(a) & ~np.isnan(b)


def test_sma_parity(bars):
    engine = bars["close"].rolling(20, min_periods=20).mean().to_numpy()
    port = pp_sma(bars["close"].to_numpy(), 20)
    mask = _aligned_mask(engine, port)
    assert mask.sum() > 0
    assert np.max(np.abs(engine[mask] - port[mask])) < 1e-9


def test_ema_parity(bars):
    engine = bars["close"].ewm(span=20, adjust=False, min_periods=20).mean().to_numpy()
    port = pp_ema(bars["close"].to_numpy(), 20)
    mask = _aligned_mask(engine, port)
    assert mask.sum() > 0
    assert np.max(np.abs(engine[mask] - port[mask])) < 1e-9


def test_highest_lowest_parity(bars):
    for op in ("max", "min"):
        engine = getattr(bars["close"].rolling(20, min_periods=20), op)().to_numpy()
        port = getattr(
            pd.Series(bars["close"].to_numpy()).rolling(20, min_periods=20), op
        )().to_numpy()
        mask = _aligned_mask(engine, port)
        assert np.max(np.abs(engine[mask] - port[mask])) < 1e-9, f"{op} diverges"


def test_rsi_matches_exactly_including_the_warmup(bars):
    engine = pine_rsi(bars["close"], 14).to_numpy()
    port = pp_rsi(bars["close"].to_numpy(), 14)

    np.testing.assert_array_equal(np.isnan(engine), np.isnan(port))
    finite = ~np.isnan(engine)
    assert finite.sum() > 0
    np.testing.assert_allclose(engine[finite], port[finite], atol=1e-12, rtol=0)


def test_atr_matches_exactly_including_the_warmup(bars):
    engine = pine_atr(bars, 14).to_numpy()
    port = pp_atr(
        bars["high"].to_numpy(),
        bars["low"].to_numpy(),
        bars["close"].to_numpy(),
        14,
    )

    np.testing.assert_array_equal(np.isnan(engine), np.isnan(port))
    finite = ~np.isnan(engine)
    assert finite.sum() > 0
    np.testing.assert_allclose(engine[finite], port[finite], atol=1e-12, rtol=0)


def test_rsi_bounds_both_implementations(bars):
    engine = pine_rsi(bars["close"], 14).to_numpy()
    port = pp_rsi(bars["close"].to_numpy(), 14)
    for arr, name in [(engine, "engine"), (port, "port")]:
        finite = arr[~np.isnan(arr)]
        assert (finite >= 0).all() and (finite <= 100).all(), (
            f"{name} RSI out of bounds"
        )
