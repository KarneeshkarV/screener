from __future__ import annotations

import pandas as pd


_START = "2024-01-01"


def _bdate_range(n: int) -> pd.DatetimeIndex:
    return pd.bdate_range(_START, periods=n)


def _make_frame(rows: list[dict]) -> pd.DataFrame:
    idx = _bdate_range(len(rows))
    df = pd.DataFrame(rows, index=idx)
    for col in ("open", "high", "low", "close"):
        df[col] = df[col].astype(float)
    df["volume"] = df["volume"].astype(float)
    return df


def bars_s1_buy_and_hold() -> pd.DataFrame:
    rows = [
        {"open": 98.0, "high": 99.0, "low": 97.5, "close": 98.5, "volume": 10_000},
        {"open": 98.5, "high": 99.5, "low": 98.0, "close": 99.0, "volume": 10_000},
        {"open": 99.0, "high": 100.0, "low": 98.8, "close": 99.5, "volume": 10_000},
        {"open": 99.5, "high": 100.5, "low": 99.0, "close": 100.0, "volume": 10_000},
        {"open": 100.0, "high": 102.0, "low": 99.5, "close": 101.0, "volume": 10_000},
        {"open": 101.0, "high": 103.0, "low": 100.5, "close": 102.0, "volume": 10_000},
        {"open": 102.0, "high": 105.0, "low": 101.5, "close": 104.0, "volume": 10_000},
        {"open": 104.0, "high": 108.0, "low": 103.5, "close": 107.0, "volume": 10_000},
        {"open": 107.0, "high": 111.0, "low": 106.5, "close": 110.0, "volume": 10_000},
        {"open": 110.0, "high": 116.0, "low": 109.5, "close": 115.0, "volume": 10_000},
    ]
    return _make_frame(rows)


def bars_s2_stop_intrabar() -> pd.DataFrame:
    rows = [
        {"open": 98.0, "high": 99.0, "low": 97.5, "close": 98.5, "volume": 10_000},
        {"open": 98.5, "high": 99.5, "low": 98.0, "close": 99.0, "volume": 10_000},
        {"open": 99.0, "high": 100.0, "low": 98.8, "close": 99.5, "volume": 10_000},
        {"open": 99.5, "high": 100.5, "low": 99.0, "close": 100.0, "volume": 10_000},
        {"open": 100.0, "high": 100.5, "low": 99.8, "close": 100.2, "volume": 10_000},
        {"open": 99.0, "high": 99.5, "low": 89.0, "close": 94.0, "volume": 10_000},
        {"open": 94.0, "high": 95.0, "low": 93.0, "close": 94.5, "volume": 10_000},
    ]
    return _make_frame(rows)


def bars_s3_target_intrabar() -> pd.DataFrame:
    rows = [
        {"open": 98.0, "high": 99.0, "low": 97.5, "close": 98.5, "volume": 10_000},
        {"open": 98.5, "high": 99.5, "low": 98.0, "close": 99.0, "volume": 10_000},
        {"open": 99.0, "high": 100.0, "low": 98.8, "close": 99.5, "volume": 10_000},
        {"open": 99.5, "high": 100.5, "low": 99.0, "close": 100.0, "volume": 10_000},
        {"open": 100.0, "high": 100.5, "low": 99.8, "close": 100.2, "volume": 10_000},
        {"open": 102.0, "high": 115.0, "low": 101.5, "close": 112.0, "volume": 10_000},
        {"open": 112.0, "high": 113.0, "low": 111.5, "close": 112.5, "volume": 10_000},
    ]
    return _make_frame(rows)


def bars_s4_gap_down() -> pd.DataFrame:
    rows = [
        {"open": 98.0, "high": 99.0, "low": 97.5, "close": 98.5, "volume": 10_000},
        {"open": 98.5, "high": 99.5, "low": 98.0, "close": 99.0, "volume": 10_000},
        {"open": 99.0, "high": 100.0, "low": 98.8, "close": 99.5, "volume": 10_000},
        {"open": 99.5, "high": 100.5, "low": 99.0, "close": 100.0, "volume": 10_000},
        {"open": 100.0, "high": 100.5, "low": 99.8, "close": 100.2, "volume": 10_000},
        {"open": 90.0, "high": 91.0, "low": 88.0, "close": 89.0, "volume": 10_000},
        {"open": 89.0, "high": 90.0, "low": 88.5, "close": 89.5, "volume": 10_000},
    ]
    return _make_frame(rows)


def bars_s5_gap_up() -> pd.DataFrame:
    rows = [
        {"open": 98.0, "high": 99.0, "low": 97.5, "close": 98.5, "volume": 10_000},
        {"open": 98.5, "high": 99.5, "low": 98.0, "close": 99.0, "volume": 10_000},
        {"open": 99.0, "high": 100.0, "low": 98.8, "close": 99.5, "volume": 10_000},
        {"open": 99.5, "high": 100.5, "low": 99.0, "close": 100.0, "volume": 10_000},
        {"open": 100.0, "high": 100.5, "low": 99.8, "close": 100.2, "volume": 10_000},
        {"open": 115.0, "high": 116.0, "low": 114.0, "close": 115.5, "volume": 10_000},
        {"open": 115.5, "high": 116.0, "low": 115.0, "close": 115.8, "volume": 10_000},
    ]
    return _make_frame(rows)


def bars_s6_trailing_stop() -> pd.DataFrame:
    rows = [
        {"open": 98.0, "high": 99.0, "low": 97.5, "close": 98.5, "volume": 10_000},
        {"open": 98.5, "high": 99.5, "low": 98.0, "close": 99.0, "volume": 10_000},
        {"open": 99.0, "high": 100.0, "low": 98.8, "close": 99.5, "volume": 10_000},
        {"open": 99.5, "high": 100.5, "low": 99.0, "close": 100.0, "volume": 10_000},
        {"open": 100.0, "high": 100.5, "low": 99.8, "close": 100.2, "volume": 10_000},
        {"open": 100.0, "high": 120.0, "low": 99.5, "close": 119.0, "volume": 10_000},
        {"open": 119.0, "high": 119.5, "low": 105.0, "close": 112.0, "volume": 10_000},
        {"open": 112.0, "high": 113.0, "low": 111.5, "close": 112.5, "volume": 10_000},
    ]
    return _make_frame(rows)


def bars_s7_partial_then_time() -> pd.DataFrame:
    rows = [
        {"open": 98.0, "high": 99.0, "low": 97.5, "close": 98.5, "volume": 10_000},
        {"open": 98.5, "high": 99.5, "low": 98.0, "close": 99.0, "volume": 10_000},
        {"open": 99.0, "high": 100.0, "low": 98.8, "close": 99.5, "volume": 10_000},
        {"open": 99.5, "high": 100.5, "low": 99.0, "close": 100.0, "volume": 10_000},
        {"open": 100.0, "high": 100.5, "low": 99.8, "close": 100.2, "volume": 10_000},
        {"open": 102.0, "high": 115.0, "low": 101.5, "close": 112.0, "volume": 10_000},
        {"open": 112.0, "high": 113.0, "low": 111.0, "close": 111.5, "volume": 10_000},
        {"open": 111.5, "high": 112.0, "low": 110.5, "close": 111.0, "volume": 10_000},
        {"open": 111.0, "high": 112.0, "low": 110.0, "close": 111.5, "volume": 10_000},
        {"open": 111.5, "high": 113.0, "low": 111.0, "close": 112.0, "volume": 10_000},
        {"open": 112.0, "high": 114.0, "low": 111.5, "close": 113.0, "volume": 10_000},
    ]
    return _make_frame(rows)


def bars_s8_time_exit() -> pd.DataFrame:
    rows = [
        {"open": 98.0, "high": 99.0, "low": 97.5, "close": 98.5, "volume": 10_000},
        {"open": 98.5, "high": 99.5, "low": 98.0, "close": 99.0, "volume": 10_000},
        {"open": 99.0, "high": 100.0, "low": 98.8, "close": 99.5, "volume": 10_000},
        {"open": 99.5, "high": 100.5, "low": 99.0, "close": 100.0, "volume": 10_000},
        {"open": 100.0, "high": 100.5, "low": 99.8, "close": 100.2, "volume": 10_000},
        {"open": 100.2, "high": 101.0, "low": 99.5, "close": 101.5, "volume": 10_000},
        {"open": 101.5, "high": 102.0, "low": 100.8, "close": 103.0, "volume": 10_000},
        {"open": 103.0, "high": 106.0, "low": 102.5, "close": 105.0, "volume": 10_000},
        {"open": 105.0, "high": 107.0, "low": 104.5, "close": 106.0, "volume": 10_000},
    ]
    return _make_frame(rows)


def bars_s9_commission_slippage() -> pd.DataFrame:
    rows = [
        {"open": 98.0, "high": 99.0, "low": 97.5, "close": 98.5, "volume": 10_000},
        {"open": 98.5, "high": 99.5, "low": 98.0, "close": 99.0, "volume": 10_000},
        {"open": 99.0, "high": 100.0, "low": 98.8, "close": 99.5, "volume": 10_000},
        {"open": 99.5, "high": 100.5, "low": 99.0, "close": 100.0, "volume": 10_000},
        {"open": 100.5, "high": 101.0, "low": 100.0, "close": 100.8, "volume": 10_000},
        {"open": 119.4, "high": 120.0, "low": 119.0, "close": 119.8, "volume": 10_000},
        {"open": 119.8, "high": 120.5, "low": 119.5, "close": 120.0, "volume": 10_000},
    ]
    return _make_frame(rows)


def make_spy_bars(n: int) -> pd.DataFrame:
    idx = _bdate_range(n)
    rows = [
        {
            "open": 500.0,
            "high": 501.0,
            "low": 499.0,
            "close": 500.0,
            "volume": 1_000_000,
        }
        for _ in range(n)
    ]
    return pd.DataFrame(rows, index=idx).astype(float)
