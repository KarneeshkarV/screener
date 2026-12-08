from __future__ import annotations

import numpy as np
import pandas as pd

from screener.indicators.frames import wilder_rsi
from screener.indicators.plugins.atr import atr
from screener.indicators.plugins.ema import ema
from screener.indicators.plugins.rma import rma
from screener.indicators.plugins.rsi import rsi
from screener.indicators.plugins.supertrend import supertrend_dir


def test_rma_seed_and_recursion_golden():
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    got = rma(x, 3)
    e2 = (1 + 2 + 3) / 3
    e3 = (1 / 3) * 4 + (2 / 3) * e2
    e4 = (1 / 3) * 5 + (2 / 3) * e3
    assert np.isnan(got[0]) and np.isnan(got[1])
    np.testing.assert_allclose(got[2:], [e2, e3, e4], atol=1e-12, rtol=0)


def test_ema_seed_golden():
    x = np.array([10.0, 20.0, 30.0])
    got = ema(x, 2)
    e0 = 10.0
    e1 = (2 / 3) * 20 + (1 / 3) * e0
    e2 = (2 / 3) * 30 + (1 / 3) * e1
    np.testing.assert_allclose(got, [e0, e1, e2], atol=1e-12, rtol=0)


def test_atr_first_bar_true_range_golden():
    high = np.array([10.0, 12.0, 11.0])
    low = np.array([8.0, 9.0, 9.0])
    close = np.array([9.0, 11.0, 10.0])
    got = atr(high, low, close, 2)
    tr0 = max(10 - 8, abs(10 - 9), abs(8 - 9))
    tr1 = max(12 - 9, abs(12 - 9), abs(9 - 9))
    a1 = (tr0 + tr1) / 2
    tr2 = max(11 - 9, abs(11 - 11), abs(9 - 11))
    a2 = (1 / 2) * tr2 + (1 / 2) * a1
    assert np.isnan(got[0])
    np.testing.assert_allclose(got[1:], [a1, a2], atol=1e-12, rtol=0)


def test_rsi_all_up_warmup_nan_then_100():
    n = 3
    close = np.array([10.0, 11.0, 12.0, 13.0, 14.0, 15.0])
    got = rsi(close, n)
    assert np.isnan(got[:n]).all()
    assert np.all(got[n:] == 100.0)


def test_rsi_mixed_golden():
    close = np.array([10.0, 11.0, 10.5, 11.5, 11.0])
    got = rsi(close, 3)
    rma_up3 = (1 + 0 + 1) / 3
    rma_dn3 = (0 + 0.5 + 0) / 3
    rsi3 = 100 - 100 / (1 + rma_up3 / rma_dn3)
    rma_up4 = (1 / 3) * 0 + (2 / 3) * rma_up3
    rma_dn4 = (1 / 3) * 0.5 + (2 / 3) * rma_dn3
    rsi4 = 100 - 100 / (1 + rma_up4 / rma_dn4)
    assert np.isnan(got[:3]).all()
    np.testing.assert_allclose(got[3:], [rsi3, rsi4], atol=1e-9, rtol=0)


def test_the_two_rsi_implementations_are_now_the_same_number():
    close = np.array([10.0, 11.0, 10.5, 11.5, 11.0, 12.0, 11.5, 12.5, 12.0])
    numpy_side = rsi(close, 3)
    pandas_side = wilder_rsi(pd.Series(close), 3).to_numpy()

    np.testing.assert_array_equal(np.isnan(numpy_side), np.isnan(pandas_side))
    finite = ~np.isnan(numpy_side)
    assert finite.sum() > 0
    np.testing.assert_allclose(
        numpy_side[finite], pandas_side[finite], atol=1e-12, rtol=0
    )


def test_wilder_rsi_is_100_on_a_flat_window_like_the_plugin():
    close = np.full(40, 5.0)
    pandas_side = wilder_rsi(pd.Series(close), 14, min_periods=14).to_numpy()
    np.testing.assert_array_equal(pandas_side, rsi(close, 14))
    assert pandas_side[-1] == 100.0


def test_supertrend_direction_trend_contract():
    up = np.linspace(100, 200, 60)
    high_up, low_up, close_up = up + 1, up - 1, up
    dir_up = supertrend_dir(high_up, low_up, close_up, 10, 3.0)
    assert dir_up[-1] < 0

    down = np.linspace(200, 100, 60)
    high_dn, low_dn, close_dn = down + 1, down - 1, down
    dir_dn = supertrend_dir(high_dn, low_dn, close_dn, 10, 3.0)
    assert dir_dn[-1] > 0


def test_supertrend_flips_on_the_active_band_after_an_up_gap():
    close = np.r_[np.linspace(100.0, 115.0, 30), 200.0, 150.0, 150.0]
    high, low = close + 1.0, close - 1.0
    got = supertrend_dir(high, low, close, 10, 3.0)
    assert got[30] < 0
    assert got[31] > 0
    panel = supertrend_dir(
        np.c_[high, high], np.c_[low, low], np.c_[close, close], 10, 3.0
    )
    assert np.array_equal(panel[:, 1], got)


def test_wilder_rsi_seeds_from_the_sma_like_pine_ta_rma():
    close = pd.Series([10.0, 11.0, 10.5, 11.5, 11.0, 12.0])
    got = wilder_rsi(close, 3, min_periods=3)

    g3 = (1 + 0 + 1) / 3
    l3 = (0 + 0.5 + 0) / 3
    g4 = (1 / 3) * 0 + (2 / 3) * g3
    l4 = (1 / 3) * 0.5 + (2 / 3) * l3
    g5 = (1 / 3) * 1 + (2 / 3) * g4
    l5 = (1 / 3) * 0 + (2 / 3) * l4
    expected = [100 - 100 / (1 + g / lo) for g, lo in ((g3, l3), (g4, l4), (g5, l5))]

    assert got.iloc[:3].isna().all()
    np.testing.assert_allclose(got.iloc[3:], expected, atol=1e-12, rtol=0)


def test_wilder_rsi_min_periods_masks_without_moving_the_seed():
    close = pd.Series([10.0, 11.0, 10.5, 11.5, 11.0, 12.0, 11.5, 12.5])

    unmasked = wilder_rsi(close, 3)
    masked = wilder_rsi(close, 3, min_periods=3)

    both = unmasked.notna() & masked.notna()
    assert both.sum() > 0
    pd.testing.assert_series_equal(unmasked[both], masked[both])
