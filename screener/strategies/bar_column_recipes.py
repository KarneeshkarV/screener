from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

from screener.indicators.plugins.bollinger_bands import bollinger_bands
from screener.indicators.plugins.rsi import rsi
from screener.indicators.plugins.sar import sar
from screener.indicators.plugins.supertrend import supertrend_dir
from screener.indicators.plugins.ema import ema
from screener.strategies.spec import bar_column, shared_intermediate

ST_PERIOD = 10
ST_MULT = 3.0

RECURSIVE_WARMUP = 250


def _supertrend_direction_panel(panel: Mapping[str, np.ndarray]) -> np.ndarray:
    return supertrend_dir(
        panel["high"], panel["low"], panel["close"], period=ST_PERIOD, mult=ST_MULT
    )


@bar_column(RECURSIVE_WARMUP, panel=_supertrend_direction_panel)
def supertrend_direction(bars: pd.DataFrame) -> pd.Series:
    values = supertrend_dir(
        bars["high"].to_numpy(dtype=float),
        bars["low"].to_numpy(dtype=float),
        bars["close"].to_numpy(dtype=float),
        period=ST_PERIOD,
        mult=ST_MULT,
    )
    return pd.Series(values, index=bars.index, dtype=float)


def _parabolic_sar_panel(panel: Mapping[str, np.ndarray]) -> np.ndarray:
    return sar(panel["high"], panel["low"], panel["close"])


@bar_column(RECURSIVE_WARMUP, panel=_parabolic_sar_panel)
def parabolic_sar(bars: pd.DataFrame) -> pd.Series:
    return pd.Series(
        sar(
            bars["high"].to_numpy(dtype=float),
            bars["low"].to_numpy(dtype=float),
            bars["close"].to_numpy(dtype=float),
        ),
        index=bars.index,
        dtype=float,
    )


def _band(bars: pd.DataFrame, which: int, period: int, mult: float) -> pd.Series:
    bands = bollinger_bands(bars["close"].to_numpy(dtype=float), period, mult)
    return pd.Series(bands[which], index=bars.index, dtype=float)


@bar_column(350)
def bb_upper_350(bars: pd.DataFrame) -> pd.Series:
    return _band(bars, 2, 350, 2.5)


@bar_column(350)
def bb_mid_350(bars: pd.DataFrame) -> pd.Series:
    return _band(bars, 1, 350, 2.5)


@bar_column(21)
def donchian_prior_high_20(bars: pd.DataFrame) -> pd.Series:
    return bars["high"].astype(float).rolling(20).max().shift(1)


@bar_column(11)
def donchian_prior_low_10(bars: pd.DataFrame) -> pd.Series:
    return bars["low"].astype(float).rolling(10).min().shift(1)


def _rsi_series(bars: pd.DataFrame) -> pd.Series:
    return shared_intermediate(
        "rsi14",
        lambda: pd.Series(
            rsi(bars["close"].to_numpy(dtype=float), 14), index=bars.index, dtype=float
        ),
    )


@bar_column(16)
def rsi_prev5_min(bars: pd.DataFrame) -> pd.Series:
    return _rsi_series(bars).shift(1).rolling(5, min_periods=1).min()


@bar_column(16)
def rsi_prev5_max(bars: pd.DataFrame) -> pd.Series:
    return _rsi_series(bars).shift(1).rolling(5, min_periods=1).max()


@bar_column(26)
def macd_line(bars: pd.DataFrame) -> pd.Series:
    return pd.Series(_macd(bars), index=bars.index, dtype=float)


@bar_column(35)
def macd_signal(bars: pd.DataFrame) -> pd.Series:
    return pd.Series(ema(_macd(bars), 9), index=bars.index, dtype=float)


def _macd(bars: pd.DataFrame) -> np.ndarray:
    def build() -> np.ndarray:
        close = bars["close"].to_numpy(dtype=float)
        macd: np.ndarray = ema(close, 12) - ema(close, 26)
        return macd

    return shared_intermediate("macd_12_26", build)


def _ao(bars: pd.DataFrame) -> pd.Series:
    def build() -> pd.Series:
        mid = (bars["high"].astype(float) + bars["low"].astype(float)) / 2.0
        fast = mid.rolling(5, min_periods=5).mean()
        return fast - mid.rolling(34, min_periods=34).mean()

    return shared_intermediate("ao_5_34", build)


@bar_column(34)
def awesome_oscillator(bars: pd.DataFrame) -> pd.Series:
    return _ao(bars)


@bar_column(35)
def ao_prev1(bars: pd.DataFrame) -> pd.Series:
    return _ao(bars).shift(1)


@bar_column(36)
def ao_prev2(bars: pd.DataFrame) -> pd.Series:
    return _ao(bars).shift(2)


def _red(bars: pd.DataFrame) -> pd.Series:
    return shared_intermediate(
        "red",
        lambda: (bars["open"].astype(float) > bars["close"].astype(float)).astype(
            float
        ),
    )


def _green(bars: pd.DataFrame) -> pd.Series:
    return shared_intermediate(
        "green",
        lambda: (bars["open"].astype(float) < bars["close"].astype(float)).astype(
            float
        ),
    )


@bar_column(2)
def red_prev1(bars: pd.DataFrame) -> pd.Series:
    return _red(bars).shift(1)


@bar_column(3)
def red_prev2(bars: pd.DataFrame) -> pd.Series:
    return _red(bars).shift(2)


@bar_column(2)
def green_prev1(bars: pd.DataFrame) -> pd.Series:
    return _green(bars).shift(1)


@bar_column(3)
def green_prev2(bars: pd.DataFrame) -> pd.Series:
    return _green(bars).shift(2)
