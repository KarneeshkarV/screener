from __future__ import annotations

import io
from datetime import date
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

from screener.backtester.data import (
    OHLCV_COLUMNS,
    _empty_ohlcv_frame,
    _load_cached,
    _naive_normalized_index,
    _normalize_frame,
    tv_to_yf,
)
from screener.backtester.core import _precompute_filter_signals
from screener.backtester.price_frames import apply_full_price_adjustment
from screener.backtester.rolling_candidates import (
    _build_rolling_candidate_matrices,
    _candidate_rows_for_day,
)
from screener.operator.fetch import (
    _parse_bhavcopy_date,
    near_month_oi,
)


def _make_raw_df(
    dates: list[str],
    ohlcv: list[tuple],
    splits: list[float] | None = None,
    dividends: list[float] | None = None,
) -> pd.DataFrame:
    idx = pd.DatetimeIndex(dates)
    opens, highs, lows, closes, vols = zip(*ohlcv)
    data: dict = {
        "Open": list(opens),
        "High": list(highs),
        "Low": list(lows),
        "Close": list(closes),
        "Volume": list(vols),
    }
    if splits is not None:
        data["Stock Splits"] = splits
    if dividends is not None:
        data["Dividends"] = dividends
    return pd.DataFrame(data, index=idx)


class TestTvToYf:
    def test_nse_prefix_india(self):
        assert tv_to_yf("NSE:RELIANCE", "india") == "RELIANCE.NS"

    def test_bse_prefix_india(self):
        assert tv_to_yf("BSE:TCS", "india") == "TCS.BO"

    def test_nasdaq_prefix_us(self):
        assert tv_to_yf("NASDAQ:AAPL", "us") == "AAPL"

    def test_bare_symbol_us(self):
        assert tv_to_yf("AAPL", "us") == "AAPL"

    def test_bare_symbol_india_gets_ns_suffix(self):
        assert tv_to_yf("RELIANCE", "india") == "RELIANCE.NS"

    def test_already_ns_suffix_unchanged(self):
        assert tv_to_yf("RELIANCE.NS", "india") == "RELIANCE.NS"

    def test_strip_and_upper(self):
        assert tv_to_yf(" aapl ", "us") == "AAPL"

    def test_unknown_exchange_strips_prefix(self):
        assert tv_to_yf("NASDAQ:TSLA", "india") == "TSLA"

    def test_bse_prefix_us_market(self):
        assert tv_to_yf("BSE:WIPRO", "us") == "WIPRO.BO"

    def test_nse_prefix_us_market(self):
        assert tv_to_yf("NSE:INFY", "us") == "INFY.NS"

    def test_bare_with_dot_india_unchanged(self):
        assert tv_to_yf("RELIANCE.BO", "india") == "RELIANCE.BO"


class TestNormalizeFrameColumns:
    def test_lowercase_rename(self):
        df = _make_raw_df(
            ["2024-01-02", "2024-01-03"],
            [(100, 102, 99, 101, 1000), (101, 103, 100, 102, 1100)],
        )
        out = _normalize_frame(df)
        assert list(out.columns) == OHLCV_COLUMNS

    def test_dividend_adjustment_keeps_raw_turnover_for_adv(self):
        raw = _make_raw_df(["2024-01-02"], [(100, 102, 99, 100, 100)]).assign(
            **{"Adj Close": 90.0}
        )
        adjusted = apply_full_price_adjustment(_normalize_frame(raw))
        gates = SimpleNamespace(
            min_price=0.0,
            min_avg_dollar_volume=9_500.0,
            avg_dollar_volume_window=1,
        )

        assert adjusted["close"].iloc[0] == 90.0
        assert adjusted["dollar_volume"].iloc[0] == 10_000.0
        assert bool(_precompute_filter_signals({"AAA": adjusted}, gates)["AAA"].iloc[0])

    def test_candidate_rank_uses_raw_turnover_with_adjusted_prices(self):
        dates = pd.bdate_range("2024-01-02", periods=2)
        first = pd.DataFrame(
            {
                "close": [90.0, 90.0],
                "volume": [100.0, 100.0],
                "dollar_volume": [10_000.0, 10_000.0],
            },
            index=dates,
        )
        second = pd.DataFrame(
            {"close": [95.0, 95.0], "volume": [100.0, 100.0]}, index=dates
        )
        matrices = _build_rolling_candidate_matrices(
            {"AAA": first, "BBB": second},
            {"AAA": pd.Series(True, index=dates), "BBB": pd.Series(True, index=dates)},
            {},
            list(dates),
            lookback_required=0,
            require_next_bar=False,
        )

        ranked, _ = _candidate_rows_for_day(dates[-1], matrices, exclude=set())

        assert [row["ticker"] for row in ranked] == ["AAA", "BBB"]

    def test_extra_columns_dropped(self):
        df = _make_raw_df(
            ["2024-01-02"],
            [(100, 102, 99, 101, 1000)],
        )
        df["SomeExtra"] = 99
        out = _normalize_frame(df)
        assert "someextra" not in out.columns
        assert set(out.columns).issubset(
            set(OHLCV_COLUMNS)
            | {"adj_close", "dividend", "split_factor", "stock_splits"}
        )

    def test_none_returns_empty_frame(self):
        out = _normalize_frame(None)
        assert out.empty
        assert list(out.columns) == OHLCV_COLUMNS

    def test_empty_df_returns_empty_frame(self):
        out = _normalize_frame(pd.DataFrame())
        assert out.empty
        assert list(out.columns) == OHLCV_COLUMNS

    def test_multiindex_columns_droplevel(self):
        dates = pd.DatetimeIndex(["2024-01-02", "2024-01-03"])
        arrays = [
            ["Open", "High", "Low", "Close", "Volume"],
            ["AAPL", "AAPL", "AAPL", "AAPL", "AAPL"],
        ]
        mi = pd.MultiIndex.from_arrays(arrays)
        df = pd.DataFrame(
            [[100, 102, 99, 101, 1000], [101, 103, 100, 102, 1100]],
            index=dates,
            columns=mi,
        )
        out = _normalize_frame(df)
        assert not isinstance(out.columns, pd.MultiIndex)
        assert "open" in out.columns


class TestNormalizeFrameSplitFactor:
    def _make_split_df(self, splits: list[float]) -> pd.DataFrame:
        n = len(splits)
        dates = pd.bdate_range("2024-01-02", periods=n)
        return pd.DataFrame(
            {
                "Open": [100.0] * n,
                "High": [102.0] * n,
                "Low": [99.0] * n,
                "Close": [101.0] * n,
                "Volume": [1000.0] * n,
                "Stock Splits": splits,
            },
            index=dates,
        )

    def test_no_splits_factor_all_ones(self):
        df = self._make_split_df([0.0, 0.0, 0.0, 0.0, 0.0])
        out = _normalize_frame(df, source_adjustment="unadjusted")
        assert "split_factor" in out.columns
        np.testing.assert_array_equal(
            out["split_factor"].values, [1.0, 1.0, 1.0, 1.0, 1.0]
        )

    def test_single_split_2_at_index_2(self):
        df = self._make_split_df([0.0, 0.0, 2.0, 0.0, 0.0])
        out = _normalize_frame(df, source_adjustment="unadjusted")
        expected = [2.0, 2.0, 1.0, 1.0, 1.0]
        np.testing.assert_array_equal(out["split_factor"].values, expected)

    def test_double_split_compounds(self):
        df = self._make_split_df([0.0, 2.0, 0.0, 3.0, 0.0])
        out = _normalize_frame(df, source_adjustment="unadjusted")
        expected = [6.0, 3.0, 3.0, 1.0, 1.0]
        np.testing.assert_array_equal(out["split_factor"].values, expected)

    def test_split_at_first_bar(self):
        df = self._make_split_df([2.0, 0.0, 0.0])
        out = _normalize_frame(df, source_adjustment="unadjusted")
        expected = [1.0, 1.0, 1.0]
        np.testing.assert_array_equal(out["split_factor"].values, expected)

    def test_split_at_last_bar(self):
        df = self._make_split_df([0.0, 0.0, 2.0])
        out = _normalize_frame(df, source_adjustment="unadjusted")
        expected = [2.0, 2.0, 1.0]
        np.testing.assert_array_equal(out["split_factor"].values, expected)

    def test_stock_splits_column_preserved(self):
        df = self._make_split_df([0.0, 2.0, 0.0])
        out = _normalize_frame(df)
        assert "stock_splits" in out.columns
        np.testing.assert_array_equal(out["stock_splits"].values, [0.0, 2.0, 0.0])

    def test_no_stock_splits_column_no_split_factor(self):
        df = _make_raw_df(
            ["2024-01-02", "2024-01-03"],
            [(100, 102, 99, 101, 1000), (101, 103, 100, 102, 1100)],
        )
        out = _normalize_frame(df)
        assert "split_factor" not in out.columns

    def test_normalize_does_not_apply_split_to_ohlc(self):
        df = self._make_split_df([0.0, 0.0, 2.0, 0.0, 0.0])
        out = _normalize_frame(df)
        np.testing.assert_array_equal(out["close"].values, [101.0] * 5)


class TestNormalizeFrameDividend:
    def test_dividends_column_renamed_fillna(self):
        dates = pd.bdate_range("2024-01-02", periods=3)
        df = pd.DataFrame(
            {
                "Open": [100, 101, 102],
                "High": [103, 104, 105],
                "Low": [99, 100, 101],
                "Close": [101, 102, 103],
                "Volume": [1000, 1000, 1000],
                "Dividends": [0.0, float("nan"), 1.5],
            },
            index=dates,
        )
        out = _normalize_frame(df)
        assert "dividend" in out.columns
        assert out["dividend"].iloc[1] == 0.0
        assert out["dividend"].iloc[2] == 1.5

    def test_dividend_column_lowercase_preserved(self):
        dates = pd.bdate_range("2024-01-02", periods=2)
        df = pd.DataFrame(
            {
                "Open": [100, 101],
                "High": [103, 104],
                "Low": [99, 100],
                "Close": [101, 102],
                "Volume": [1000, 1000],
                "dividend": [0.5, float("nan")],
            },
            index=dates,
        )
        out = _normalize_frame(df)
        assert "dividend" in out.columns
        assert out["dividend"].iloc[1] == 0.0


class TestNormalizeFrameNanDrop:
    def test_nan_close_dropped(self):
        dates = pd.bdate_range("2024-01-02", periods=4)
        df = pd.DataFrame(
            {
                "Open": [100, 101, float("nan"), 103],
                "High": [102, 103, float("nan"), 105],
                "Low": [99, 100, float("nan"), 102],
                "Close": [101, 102, float("nan"), 104],
                "Volume": [1000, 1000, 1000, 1000],
            },
            index=dates,
        )
        out = _normalize_frame(df)
        assert len(out) == 3
        assert pd.Timestamp("2024-01-04") not in out.index

    def test_nan_volume_dropped(self):
        dates = pd.bdate_range("2024-01-02", periods=3)
        df = pd.DataFrame(
            {
                "Open": [100, 101, 102],
                "High": [102, 103, 104],
                "Low": [99, 100, 101],
                "Close": [101, 102, 103],
                "Volume": [1000, float("nan"), 1000],
            },
            index=dates,
        )
        out = _normalize_frame(df)
        assert len(out) == 2

    def test_all_valid_nothing_dropped(self):
        df = _make_raw_df(
            ["2024-01-02", "2024-01-03", "2024-01-04"],
            [(100, 102, 99, 101, 1000)] * 3,
        )
        out = _normalize_frame(df)
        assert len(out) == 3


class TestNormalizeFrameDedupe:
    def test_duplicate_date_keeps_last(self):
        idx = pd.DatetimeIndex(["2024-01-02", "2024-01-02", "2024-01-03"])
        df = pd.DataFrame(
            {
                "Open": [100, 200, 105],
                "High": [102, 202, 107],
                "Low": [99, 199, 104],
                "Close": [101, 999, 106],
                "Volume": [1000, 2000, 1100],
            },
            index=idx,
        )
        out = _normalize_frame(df)
        assert len(out) == 2
        assert out.loc[pd.Timestamp("2024-01-02"), "close"] == 999.0

    def test_no_duplicates_unchanged_length(self):
        df = _make_raw_df(
            ["2024-01-02", "2024-01-03", "2024-01-04"],
            [(100, 102, 99, 101, 1000)] * 3,
        )
        out = _normalize_frame(df)
        assert len(out) == 3


class TestNormalizeFrameIndex:
    def test_tz_aware_index_stripped(self):
        tz_idx = pd.DatetimeIndex(["2024-01-02", "2024-01-03"]).tz_localize("UTC")
        df = pd.DataFrame(
            {
                "Open": [100, 101],
                "High": [102, 103],
                "Low": [99, 100],
                "Close": [101, 102],
                "Volume": [1000, 1000],
            },
            index=tz_idx,
        )
        out = _normalize_frame(df)
        assert out.index.tz is None

    def test_naive_index_unchanged(self):
        df = _make_raw_df(
            ["2024-01-02", "2024-01-03"],
            [(100, 102, 99, 101, 1000)] * 2,
        )
        out = _normalize_frame(df)
        assert out.index.tz is None

    def test_index_is_datetime_index(self):
        df = _make_raw_df(
            ["2024-01-02", "2024-01-03"],
            [(100, 102, 99, 101, 1000)] * 2,
        )
        out = _normalize_frame(df)
        assert isinstance(out.index, pd.DatetimeIndex)

    def test_index_normalised_to_midnight(self):
        idx = pd.DatetimeIndex(["2024-01-02T10:30:00", "2024-01-03T15:00:00"])
        df = pd.DataFrame(
            {
                "Open": [100, 101],
                "High": [102, 103],
                "Low": [99, 100],
                "Close": [101, 102],
                "Volume": [1000, 1000],
            },
            index=idx,
        )
        out = _normalize_frame(df)
        for ts in out.index:
            assert ts.hour == 0 and ts.minute == 0 and ts.second == 0


class TestNaiveNormalizedIndex:
    def test_tz_aware_stripped(self):
        idx = pd.DatetimeIndex(["2024-01-02"]).tz_localize("America/New_York")
        result = _naive_normalized_index(idx)
        assert result.tz is None

    def test_already_naive_returned_as_is_type(self):
        idx = pd.DatetimeIndex(["2024-01-02"])
        result = _naive_normalized_index(idx)
        assert isinstance(result, pd.DatetimeIndex)
        assert result.tz is None

    def test_string_index_converted(self):
        idx = pd.Index(["2024-01-02", "2024-01-03"])
        result = _naive_normalized_index(idx)
        assert isinstance(result, pd.DatetimeIndex)

    def test_midnight_preserved(self):
        idx = pd.DatetimeIndex(["2024-01-02T14:30:00"])
        result = _naive_normalized_index(idx)
        assert result[0].hour == 0


class TestEmptyOhlcvFrame:
    def test_columns(self):
        f = _empty_ohlcv_frame()
        assert list(f.columns) == OHLCV_COLUMNS

    def test_empty(self):
        f = _empty_ohlcv_frame()
        assert f.empty

    def test_datetimeindex(self):
        f = _empty_ohlcv_frame()
        assert isinstance(f.index, pd.DatetimeIndex)


class TestLoadCached:
    def test_nan_rows_dropped_on_cache_hit(self, tmp_path):
        ticker = "TEST"
        dates = pd.bdate_range("2024-01-02", periods=3)
        df = pd.DataFrame(
            {
                "open": [100.0, float("nan"), 102.0],
                "high": [102.0, float("nan"), 104.0],
                "low": [99.0, float("nan"), 101.0],
                "close": [101.0, float("nan"), 103.0],
                "volume": [1000.0, float("nan"), 1000.0],
            },
            index=dates,
        )
        path = tmp_path / f"{ticker}.parquet"
        df.to_parquet(path)

        result = _load_cached(ticker, cache_dir=tmp_path)
        assert result is not None
        assert len(result) == 2
        assert not result["close"].isna().any()

    def test_missing_file_returns_none(self, tmp_path):
        result = _load_cached("NONEXISTENT", cache_dir=tmp_path)
        assert result is None

    def test_index_is_tz_naive(self, tmp_path):
        ticker = "TEST2"
        dates = pd.DatetimeIndex(["2024-01-02", "2024-01-03"]).tz_localize("UTC")
        df = pd.DataFrame(
            {
                "open": [100.0, 101.0],
                "high": [102.0, 103.0],
                "low": [99.0, 100.0],
                "close": [101.0, 102.0],
                "volume": [1000.0, 1000.0],
            },
            index=dates,
        )
        path = tmp_path / f"{ticker}.parquet"
        df.to_parquet(path)

        result = _load_cached(ticker, cache_dir=tmp_path)
        assert result is not None
        assert result.index.tz is None


class TestParseBhavcopDate:
    def _df_with_date1(self, raw: str) -> pd.DataFrame:
        return pd.DataFrame({"DATE1": [raw], "SYMBOL": ["RELIANCE"]})

    def test_ddmmmyyyy_dayfirst(self):
        df = self._df_with_date1("01-Mar-2024")
        result = _parse_bhavcopy_date(df)
        assert result == date(2024, 3, 1)

    def test_ddmmmyyyy_no_hyphen(self):
        df = self._df_with_date1("15JAN2024")
        result = _parse_bhavcopy_date(df)
        assert result == date(2024, 1, 15)

    def test_iso_format(self):
        df = self._df_with_date1("2024-03-15")
        result = _parse_bhavcopy_date(df)
        assert result == date(2024, 3, 15)

    def test_missing_date1_returns_none(self):
        df = pd.DataFrame({"SYMBOL": ["RELIANCE"]})
        result = _parse_bhavcopy_date(df)
        assert result is None

    def test_empty_df_returns_none(self):
        df = pd.DataFrame({"DATE1": []})
        result = _parse_bhavcopy_date(df)
        assert result is None

    def test_unparseable_returns_none(self):
        df = self._df_with_date1("NOT_A_DATE")
        result = _parse_bhavcopy_date(df)
        assert result is None


class TestFetchCashBhavcopy:
    RAW_CSV = (
        "SYMBOL,SERIES,PREV_CLOSE,CLOSE_PRICE,AVG_PRICE,TTL_TRD_QNTY,DELIV_QTY,DELIV_PER,DATE1\n"
        "RELIANCE,EQ,2900.00,2950.00,2925.00,1000000,600000,60.0,01-Mar-2024\n"
        "RELIANCE,BE,2900.00,2950.00,2925.00,50000,50000,100.0,01-Mar-2024\n"
        "TCS,EQ,3500.00,3550.00,3525.00,800000,400000,50.0,01-Mar-2024\n"
        "WIPRO,N1,200.00,205.00,202.50,200000,100000,50.0,01-Mar-2024\n"
    )

    def _mock_read(self, d):
        df = pd.read_csv(io.StringIO(self.RAW_CSV))
        df.columns = [c.strip() for c in df.columns]
        for c in df.columns:
            if df[c].dtype == object:
                df[c] = df[c].astype(str).str.strip()
        return df

    def test_only_eq_rows_returned(self):
        from screener.operator.fetch import fetch_cash_bhavcopy

        with patch("screener.operator.fetch._read_cash_bhavcopy_raw", self._mock_read):
            result = fetch_cash_bhavcopy(date(2024, 3, 1))

        symbols = result["SYMBOL"].tolist()
        assert "RELIANCE" in symbols
        assert "TCS" in symbols
        assert len(result) == 2

    def test_numeric_columns_coerced(self):
        from screener.operator.fetch import fetch_cash_bhavcopy

        with patch("screener.operator.fetch._read_cash_bhavcopy_raw", self._mock_read):
            result = fetch_cash_bhavcopy(date(2024, 3, 1))

        assert result["CLOSE_PRICE"].dtype in (float, np.float64)
        assert result["DELIV_PER"].dtype in (float, np.float64)

    def test_keep_columns_present(self):
        from screener.operator.fetch import fetch_cash_bhavcopy

        with patch("screener.operator.fetch._read_cash_bhavcopy_raw", self._mock_read):
            result = fetch_cash_bhavcopy(date(2024, 3, 1))

        expected_cols = [
            "SYMBOL",
            "PREV_CLOSE",
            "CLOSE_PRICE",
            "AVG_PRICE",
            "TTL_TRD_QNTY",
            "DELIV_QTY",
            "DELIV_PER",
        ]
        for col in expected_cols:
            assert col in result.columns


class TestFetchFoBhavcopy:
    RAW_CSV = (
        "TckrSymb,FinInstrmTp,XpryDt,OpnIntrst,SttlmPric\n"
        "RELIANCE,STF,2024-03-28,50000,2950.00\n"
        "RELIANCE,STF,2024-04-25,20000,2955.00\n"
        "RELIANCE,OPT,2024-03-28,30000,2900.00\n"
        "TCS,STF,2024-03-28,40000,3550.00\n"
        "NIFTY,IDF,2024-03-28,100000,22000.00\n"
    )

    def _patch_fo(self, tmp_path):
        d = date(2024, 3, 1)
        day_dir = tmp_path / d.isoformat()
        day_dir.mkdir(parents=True, exist_ok=True)
        fname = f"BhavCopy_NSE_FO_{d.strftime('%Y%m%d')}.csv"
        (day_dir / fname).write_text(self.RAW_CSV)
        return d, day_dir

    def test_only_stf_rows_returned(self, tmp_path):
        from screener.operator import fetch as fetch_mod

        d, _ = self._patch_fo(tmp_path)
        orig_cache_root = fetch_mod.CACHE_ROOT
        fetch_mod.CACHE_ROOT = tmp_path
        try:
            result = fetch_mod.fetch_fo_bhavcopy(d)
        finally:
            fetch_mod.CACHE_ROOT = orig_cache_root

        assert set(result["SYMBOL"].unique()) == {"RELIANCE", "TCS"}
        assert len(result) == 3

    def test_columns_renamed(self, tmp_path):
        from screener.operator import fetch as fetch_mod

        d, _ = self._patch_fo(tmp_path)
        orig_cache_root = fetch_mod.CACHE_ROOT
        fetch_mod.CACHE_ROOT = tmp_path
        try:
            result = fetch_mod.fetch_fo_bhavcopy(d)
        finally:
            fetch_mod.CACHE_ROOT = orig_cache_root

        assert "SYMBOL" in result.columns
        assert "EXPIRY" in result.columns
        assert "OI" in result.columns

    def test_expiry_is_datetime(self, tmp_path):
        from screener.operator import fetch as fetch_mod

        d, _ = self._patch_fo(tmp_path)
        orig_cache_root = fetch_mod.CACHE_ROOT
        fetch_mod.CACHE_ROOT = tmp_path
        try:
            result = fetch_mod.fetch_fo_bhavcopy(d)
        finally:
            fetch_mod.CACHE_ROOT = orig_cache_root

        assert pd.api.types.is_datetime64_any_dtype(result["EXPIRY"])


class TestNearMonthOi:
    def _make_fo_df(self, rows: list[dict]) -> pd.DataFrame:
        df = pd.DataFrame(rows)
        df["EXPIRY"] = pd.to_datetime(df["EXPIRY"])
        return df

    def test_two_expiries_populated(self):
        fo = self._make_fo_df(
            [
                {"SYMBOL": "RELIANCE", "EXPIRY": "2024-03-28", "OI": 50000},
                {"SYMBOL": "RELIANCE", "EXPIRY": "2024-04-25", "OI": 20000},
            ]
        )
        result = near_month_oi(fo)
        row = result[result["SYMBOL"] == "RELIANCE"].iloc[0]
        assert row["Current_OI"] == 50000
        assert row["Next_OI"] == 20000
        assert row["Cumulative_OI"] == 70000

    def test_one_expiry_next_oi_is_nan(self):
        fo = self._make_fo_df(
            [
                {"SYMBOL": "TCS", "EXPIRY": "2024-03-28", "OI": 40000},
            ]
        )
        result = near_month_oi(fo)
        row = result[result["SYMBOL"] == "TCS"].iloc[0]
        assert row["Current_OI"] == 40000
        assert pd.isna(row["Next_OI"])
        assert row["Cumulative_OI"] == 40000

    def test_three_expiries_only_first_two_used(self):
        fo = self._make_fo_df(
            [
                {"SYMBOL": "INFY", "EXPIRY": "2024-03-28", "OI": 10000},
                {"SYMBOL": "INFY", "EXPIRY": "2024-04-25", "OI": 8000},
                {"SYMBOL": "INFY", "EXPIRY": "2024-05-30", "OI": 5000},
            ]
        )
        result = near_month_oi(fo)
        row = result[result["SYMBOL"] == "INFY"].iloc[0]
        assert row["Current_OI"] == 10000
        assert row["Next_OI"] == 8000
        assert row["Cumulative_OI"] == 18000

    def test_multiple_symbols(self):
        fo = self._make_fo_df(
            [
                {"SYMBOL": "A", "EXPIRY": "2024-03-28", "OI": 100},
                {"SYMBOL": "A", "EXPIRY": "2024-04-25", "OI": 50},
                {"SYMBOL": "B", "EXPIRY": "2024-03-28", "OI": 200},
            ]
        )
        result = near_month_oi(fo)
        assert len(result) == 2
        a = result[result["SYMBOL"] == "A"].iloc[0]
        b = result[result["SYMBOL"] == "B"].iloc[0]
        assert a["Cumulative_OI"] == 150
        assert b["Cumulative_OI"] == 200

    def test_sorted_by_expiry_not_insertion_order(self):
        fo = self._make_fo_df(
            [
                {"SYMBOL": "X", "EXPIRY": "2024-04-25", "OI": 999},
                {"SYMBOL": "X", "EXPIRY": "2024-03-28", "OI": 100},
            ]
        )
        result = near_month_oi(fo)
        row = result[result["SYMBOL"] == "X"].iloc[0]
        assert row["Current_OI"] == 100
        assert row["Next_OI"] == 999
