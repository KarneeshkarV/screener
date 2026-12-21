from datetime import date
from types import SimpleNamespace

import pandas as pd
import pytest

from screener.backtester import data, price_cache, price_frames
from screener.backtester.nse_prices import (
    apply_nse_exchange_prices,
    drop_false_nse_sessions,
)


def yahoo_frame(index, close):
    return pd.DataFrame(
        {
            "Open": close,
            "High": close,
            "Low": close,
            "Close": close,
            "Volume": 1000.0,
            "Adj Close": close,
            "Stock Splits": 0.0,
        },
        index=index,
    )


def test_exchange_prints_override_incomplete_yahoo_splits_only_on_matching_nse_days(
    tmp_path, monkeypatch
):
    index = pd.bdate_range("2025-06-12", periods=3)
    raw = yahoo_frame(index, [944.9, 950.0, 955.0])
    raw["Adj Close"] = [900.0, 905.0, 910.0]
    raw["Stock Splits"] = [0.0, 0.0, 2.0]
    monkeypatch.setattr(data, "_configure_yfinance", lambda: None)
    monkeypatch.setattr(
        data._optional, "load", lambda _: SimpleNamespace(download=lambda *a, **k: raw)
    )
    archive = tmp_path / "india_pit" / "bhav.parquet"
    archive.parent.mkdir()
    pd.DataFrame(
        {
            "date": index[:2],
            "symbol": "BAJFINANCE",
            "series": ["EQ", "BE"],
            "open": 9449.0,
            "high": 9600.0,
            "low": 9300.0,
            "close": 9450.0,
            "volume": 1000,
        }
    ).to_parquet(archive)
    fetcher = data.YFinancePriceFetcher(cache_dir=tmp_path / "prices")
    for _ in range(2):
        bars = fetcher.fetch(["BAJFINANCE.NS"], index[0].date(), index[1].date())[
            "BAJFINANCE.NS"
        ]
        assert bars.close.tolist() == pytest.approx([900.0, 905.0])
        assert bars.raw_close.tolist() == [9450.0, 1900.0]
        scale = bars.raw_close.iloc[0] / bars.close.iloc[0]
        assert (
            bars.iloc[0][["open", "high", "low"]] * scale
        ).tolist() == pytest.approx([9449.0, 9600.0, 9300.0])
    bse = fetcher.fetch(["BAJFINANCE.BO"], index[0].date(), index[1].date())[
        "BAJFINANCE.BO"
    ]
    assert bse.raw_close.tolist() == pytest.approx([1889.8, 1900.0])


def test_pending_split_adjustment_is_idempotent():
    raw = yahoo_frame(pd.bdate_range("2024-01-01", periods=3), [100, 50, 50])
    raw.iloc[1, raw.columns.get_loc("Stock Splits")] = 2.0
    normalized = price_frames.normalize_price_frame(raw, source_adjustment="unadjusted")
    first = price_frames.apply_splits_only_adjustment({"AAA": normalized})
    second = price_frames.apply_splits_only_adjustment(first)
    pd.testing.assert_frame_equal(first["AAA"], second["AAA"])
    assert first["AAA"].close.tolist() == [50.0, 50.0, 50.0]


def test_nse_adjustment_preserves_exact_exchange_ties(tmp_path):
    # These two ratios round in opposite directions when a print equal to
    # the close is divided by the price scale a second time.
    dates = pd.to_datetime(["2026-09-29", "2026-11-06"])
    archive = tmp_path / "bhav.parquet"
    pd.DataFrame(
        {
            "date": dates,
            "symbol": ["TCS", "ICICIBANK"],
            "series": "EQ",
            "open": [2032.4, 1571.2],
            "high": [2085.1, 1571.2],
            "low": [2032.4, 1504.6],
            "close": [2032.4, 1571.2],
            "volume": 1000,
        }
    ).to_parquet(archive)
    panel = {
        name: pd.DataFrame(
            {
                "open": price,
                "high": price,
                "low": price,
                "close": price,
                "raw_close": price,
                "volume": 1000.0,
            },
            index=[day],
        )
        for name, day, price in (
            ("TCS.NS", dates[0], 2021.65283203125),
            ("ICICIBANK.NS", dates[1], 1571.199951171875),
        )
    }
    apply_nse_exchange_prices(panel, archive)
    first = panel["TCS.NS"].iloc[0]
    second = panel["ICICIBANK.NS"].iloc[0]
    assert first.low == first.close == first.open == 2021.65283203125
    assert second.high == second.close == second.open == 1571.199951171875
    assert first.high > first.close and second.low < second.close
    assert first.raw_close == 2032.4 and second.raw_close == 1571.2


def _archive(path, rows):
    pd.DataFrame(
        [
            {
                "date": pd.Timestamp(day),
                "symbol": symbol,
                "series": "EQ",
                "open": close,
                "high": close * 1.01,
                "low": close * 0.99,
                "close": close,
                "volume": volume,
            }
            for day, symbol, close, volume in rows
        ]
    ).to_parquet(path)
    return path


def _adjusted_bars(index, close, volume, **columns):
    price = pd.Series(close, index=pd.to_datetime(index), dtype=float)
    return pd.DataFrame(
        {
            "open": price,
            "high": price,
            "low": price,
            "close": price,
            "raw_close": price,
            "volume": pd.Series(volume, index=price.index, dtype=float),
            "dollar_volume": price * pd.Series(volume, index=price.index),
            **columns,
        }
    )


@pytest.mark.parametrize("ex_date", [False, True])
def test_a_repeated_zero_volume_bar_takes_the_exchange_print(tmp_path, ex_date):
    # The vendor halves prices before the 2:1 split. On an ex-date the repeated
    # bar already belongs to the scale of the bars after it.
    days = ["2025-03-17", "2025-03-18", "2025-03-19"]
    middle, adjusted = (55.0, 55.0) if ex_date else (110.0, 55.0)
    archive = _archive(
        tmp_path / "bhav.parquet",
        [
            (days[0], "AAA", 100.0, 10),
            (days[1], "AAA", middle, 20),
            (days[2], "AAA", 60.0, 30),
        ],
    )
    splits = [0.0, 2.0, 0.0] if ex_date else [0.0, 0.0, 2.0]
    factor = [2.0, 1.0, 1.0] if ex_date else [2.0, 2.0, 1.0]
    panel = {
        "AAA.NS": _adjusted_bars(
            days,
            [50.0, 50.0, 60.0],
            [20, 0, 30],
            stock_splits=splits,
            raw_split_factor=factor,
        )
    }
    apply_nse_exchange_prices(panel, archive)
    bar = panel["AAA.NS"].iloc[1]
    assert bar.close == pytest.approx(adjusted)
    assert bar.high == pytest.approx(adjusted * 1.01)
    assert bar.raw_close == middle
    assert bar.volume == 20 * factor[1]
    assert bar.dollar_volume == middle * 20
    assert panel["AAA.NS"].close.iloc[[0, 2]].tolist() == [50.0, 60.0]


def test_exchange_prints_follow_a_renamed_security(tmp_path):
    days = ["2025-05-15", "2025-05-16", "2025-05-19"]
    archive = _archive(
        tmp_path / "bhav.parquet",
        [
            (days[0], "SUVENPHAR", 1000.0, 5),
            (days[1], "SUVENPHAR", 1010.0, 5),
            (days[2], "COHANCE", 1020.0, 5),
        ],
    )
    (tmp_path / "entity_map.csv").write_text(
        "symbol,entity\nCOHANCE,COHANCE\nSUVENPHAR,COHANCE\n"
    )
    panel = {"COHANCE.NS": _adjusted_bars(days, [990.0, 990.0, 990.0], [5, 5, 5])}
    apply_nse_exchange_prices(panel, archive)
    assert panel["COHANCE.NS"].raw_close.tolist() == [1000.0, 1010.0, 1020.0]


def test_vendor_bars_on_exchange_holidays_are_dropped(tmp_path):
    archive = _archive(
        tmp_path / "bhav.parquet",
        [("2026-01-14", "AAA", 1.0, 1), ("2026-01-19", "AAA", 1.0, 1)],
    )
    # Wed, Thu holiday, Fri missing from the archive, Sun, Mon, after the archive.
    days = [f"2026-01-{day}" for day in (14, 15, 16, 18, 19, 20)]
    volume = [5, 0, 5, 5, 0, 0]
    kept = {"AAA.NS": [14, 16, 19, 20], "AAA.BO": [14, 16, 19, 20]}
    panel = {
        ticker: _adjusted_bars(days, [10.0] * 6, volume)
        for ticker in ("AAA.NS", "AAA.BO", "AAA")
    }
    drop_false_nse_sessions(panel, archive)
    assert {t: panel[t].index.day.tolist() for t in kept} == kept
    assert len(panel["AAA"]) == 6


def test_fallback_prices_name_their_source():
    from screener.backtester.price_panel import _warn_fallback_prices

    class Feed:
        def __init__(self, *served):
            self.served = served

        def fetch(self, tickers, start, end):
            return {
                t: _adjusted_bars(["2026-01-14"], [10.0], [5])
                for t in tickers
                if t in self.served
            }

    fetcher = data.ExchangeFallbackPriceFetcher(
        data.FallbackPriceFetcher(Feed("AAA.NS"), Feed("BBB.NS", "CCC.BO"))
    )
    day = date(2026, 1, 14)
    warnings: list[str] = []
    panel = fetcher.fetch(["AAA.NS", "BBB.NS", "CCC.NS"], day, day)
    _warn_fallback_prices(panel, warnings)
    assert [w.split(",")[0] for w in warnings] == [
        "1 symbols use fallback prices from BSE via FMP",
        "1 symbols use fallback prices from FMP",
    ]


@pytest.mark.parametrize("auto_adjust", [False, True])
def test_yahoo_rejects_legacy_price_cache(tmp_path, monkeypatch, auto_adjust):
    index = pd.bdate_range("2024-01-01", "2024-01-05")
    legacy_key = "AAA__full_turnover_v2" if auto_adjust else "AAA__raw"
    stale = price_frames.normalize_price_frame(yahoo_frame(index, 999.0))
    price_cache.save_cached_frame(legacy_key, stale, tmp_path)
    monkeypatch.setattr(data, "_configure_yfinance", lambda: None)
    monkeypatch.setattr(
        data._optional,
        "load",
        lambda _: SimpleNamespace(download=lambda *a, **k: yahoo_frame(index, 50.0)),
    )
    fetcher = data.YFinancePriceFetcher(cache_dir=tmp_path, auto_adjust=auto_adjust)
    result = fetcher.fetch(["AAA"], index[0].date(), index[-1].date())["AAA"]
    assert result.close.eq(50.0).all()


def test_full_replacement_does_not_need_two_bar_overlap(tmp_path, monkeypatch):
    calls = []

    def download(ticker, **kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            return yahoo_frame(pd.DatetimeIndex(["2024-01-05"]), 100.0)
        return yahoo_frame(
            pd.bdate_range(kwargs["start"], kwargs["end"], inclusive="left"), 50.0
        )

    monkeypatch.setattr(data, "_configure_yfinance", lambda: None)
    monkeypatch.setattr(
        data._optional, "load", lambda _: SimpleNamespace(download=download)
    )
    fetcher = data.YFinancePriceFetcher(cache_dir=tmp_path)
    fetcher.fetch(["AAA"], date(2024, 1, 5), date(2024, 1, 5))
    result = fetcher.fetch(["AAA"], date(2024, 1, 1), date(2024, 1, 12))["AAA"]
    assert result.close.eq(50.0).all()
    assert len(calls) == 2


def test_intraday_extension_without_usable_overlap_reloads_full_window(
    tmp_path, monkeypatch
):
    calls = []

    def download(ticker, **kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            index = pd.DatetimeIndex(["2024-01-05 14:00", "2024-01-05 15:00"])
            return yahoo_frame(index, 100.0)
        if len(calls) == 2:
            return yahoo_frame(
                pd.DatetimeIndex(["2024-01-15 14:00", "2024-01-15 15:00"]), 50.0
            )
        return yahoo_frame(
            pd.DatetimeIndex(
                [
                    "2024-01-05 14:00",
                    "2024-01-05 15:00",
                    "2024-01-15 14:00",
                    "2024-01-15 15:00",
                ]
            ),
            50.0,
        )

    monkeypatch.setattr(data, "_configure_yfinance", lambda: None)
    monkeypatch.setattr(
        data._optional, "load", lambda _: SimpleNamespace(download=download)
    )
    monkeypatch.setattr(
        data.YFinancePriceFetcher,
        "_intraday_chunks",
        lambda self, start, end: [(start, end)],
    )
    fetcher = data.YFinancePriceFetcher(cache_dir=tmp_path, interval="1h")
    fetcher.fetch(["AAA"], date(2024, 1, 5), date(2024, 1, 5))
    result = fetcher.fetch(["AAA"], date(2024, 1, 5), date(2024, 1, 15))["AAA"]
    assert result.close.eq(50.0).all()
    assert len(calls) == 3


def test_normalize_price_frame_defaults_to_split_adjusted_source():
    index = pd.date_range("2024-01-01", periods=3, freq="B")
    raw = yahoo_frame(index, 100.0)
    raw["Stock Splits"] = [0.0, 4.0, 0.0]
    normalized = price_frames.normalize_price_frame(raw)
    assert (normalized["split_factor"] == 1.0).all()
    assert normalized["raw_close"].tolist() == [400.0, 100.0, 100.0]
    assert normalized["raw_split_factor"].tolist() == [4.0, 1.0, 1.0]
    assert normalized["close"].tolist() == [100.0] * 3


def test_full_adjustment_preserves_raw_close_and_min_price_eligibility():
    from types import SimpleNamespace

    from screener.backtester.core import (
        _passes_entry_filters,
        _precompute_filter_signals,
    )
    from screener.backtester.models import BacktestConfig

    index = pd.bdate_range("2024-01-02", periods=5)
    raw_unscaled = pd.DataFrame(
        {
            "Open": [10.0] * 5,
            "High": [10.5] * 5,
            "Low": [9.5] * 5,
            "Close": [10.0] * 5,
            "Volume": [10_000.0] * 5,
            "Adj Close": [10.0] * 5,
        },
        index=index,
    )
    raw_dividend_scaled = raw_unscaled.copy()
    raw_dividend_scaled["Adj Close"] = 9.0

    frame_10 = price_frames.apply_full_price_adjustment(
        price_frames.normalize_price_frame(raw_unscaled)
    )
    frame_09 = price_frames.apply_full_price_adjustment(
        price_frames.normalize_price_frame(raw_dividend_scaled)
    )

    assert frame_10["close"].tolist() == [10.0] * 5
    assert frame_09["close"].tolist() == [9.0] * 5
    assert frame_10["raw_close"].tolist() == [10.0] * 5
    assert frame_09["raw_close"].tolist() == [10.0] * 5

    gates = SimpleNamespace(
        min_price=9.5,
        min_avg_dollar_volume=None,
        avg_dollar_volume_window=20,
    )
    sig_10 = _precompute_filter_signals({"AAA": frame_10}, gates)["AAA"]
    sig_09 = _precompute_filter_signals({"AAA": frame_09}, gates)["AAA"]
    pd.testing.assert_series_equal(sig_10, sig_09)
    assert sig_09.all()

    cfg = BacktestConfig(
        market="us",
        as_of=date(2024, 1, 8),
        hold=3,
        top=1,
        entry_expr="close > 0",
        exit_expr=None,
        stop_loss=None,
        take_profit=None,
        trailing_stop=None,
        slippage_bps=0.0,
        commission_bps=0.0,
        initial_capital=10_000.0,
        benchmark="SPY",
        tickers=("AAA",),
        min_price=9.5,
    )
    assert _passes_entry_filters(frame_10, index[-1], cfg) == (True, None)
    assert _passes_entry_filters(frame_09, index[-1], cfg) == (True, None)

    no_raw = frame_09.drop(columns=["raw_close"])
    assert not _precompute_filter_signals({"AAA": no_raw}, gates)["AAA"].any()
    passes, _ = _passes_entry_filters(no_raw, index[-1], cfg)
    assert not passes


def test_apply_full_price_adjustment_preserves_pre_dividend_raw_close():
    index = pd.bdate_range("2024-01-02", periods=3)
    raw = pd.DataFrame(
        {
            "open": [50.0, 50.0, 50.0],
            "high": [50.0, 50.0, 50.0],
            "low": [50.0, 50.0, 50.0],
            "close": [50.0, 50.0, 50.0],
            "volume": [1000.0, 1000.0, 1000.0],
            "adj_close": [45.0, 45.0, 45.0],
            "stock_splits": [0.0, 2.0, 0.0],
        },
        index=index,
    )
    adjusted = price_frames.apply_full_price_adjustment(raw)
    assert adjusted["close"].tolist() == [45.0, 45.0, 45.0]
    assert adjusted["raw_close"].tolist() == [50.0, 50.0, 50.0]

    nan_raw = adjusted.copy()
    nan_raw["raw_close"] = float("nan")
    from types import SimpleNamespace
    from screener.backtester.core import (
        _passes_entry_filters,
        _precompute_filter_signals,
    )
    from screener.backtester.models import BacktestConfig

    gates = SimpleNamespace(
        min_price=40.0, min_avg_dollar_volume=None, avg_dollar_volume_window=20
    )
    assert _precompute_filter_signals({"AAA": nan_raw}, gates)["AAA"].all()
    cfg = BacktestConfig(
        market="us",
        as_of=date(2024, 1, 4),
        hold=2,
        top=1,
        entry_expr="close > 0",
        exit_expr=None,
        stop_loss=None,
        take_profit=None,
        trailing_stop=None,
        slippage_bps=0.0,
        commission_bps=0.0,
        initial_capital=10_000.0,
        benchmark="SPY",
        tickers=("AAA",),
        min_price=40.0,
    )
    assert _passes_entry_filters(nan_raw, index[-1], cfg) == (True, None)


@pytest.mark.parametrize(("ticker", "expected"), [("AAA", 25.0), ("AAA.NS", 100.0)])
def test_yfinance_raw_close_is_identical_across_cold_and_warm_cache(
    monkeypatch, tmp_path, ticker, expected
):
    import yfinance as yf
    from screener.backtester import data as data_mod

    full_idx = pd.DatetimeIndex(
        ["2020-01-02", "2020-01-03", "2022-06-06", str(date.today())]
    )
    full_yahoo = pd.DataFrame(
        {
            "Open": [25.0, 25.0, 100.0, 110.0],
            "High": [25.0, 25.0, 100.0, 110.0],
            "Low": [25.0, 25.0, 100.0, 110.0],
            "Close": [25.0, 25.0, 100.0, 110.0],
            "Adj Close": [20.0, 20.0, 90.0, 110.0],
            "Volume": [1000.0, 1000.0, 1000.0, 1000.0],
            "Stock Splits": [0.0, 0.0, 4.0, 0.0],
        },
        index=full_idx,
    )

    def fake_download(_target, **kwargs):
        start = pd.Timestamp(kwargs["start"])
        end = pd.Timestamp(kwargs["end"])
        return full_yahoo.loc[(full_yahoo.index >= start) & (full_yahoo.index < end)]

    monkeypatch.setattr(yf, "download", fake_download)

    cold_fetcher = data_mod.YFinancePriceFetcher(
        cache_dir=tmp_path / "cold", auto_adjust=True
    )
    cold = cold_fetcher.fetch([ticker], date(2020, 1, 2), date(2020, 1, 3))[ticker]

    warm_fetcher = data_mod.YFinancePriceFetcher(
        cache_dir=tmp_path / "warm", auto_adjust=True
    )
    warm_fetcher.fetch([ticker], date(2020, 1, 2), date.today())
    warm = warm_fetcher.fetch([ticker], date(2020, 1, 2), date(2020, 1, 3))[ticker]

    assert cold["raw_close"].tolist() == [expected, expected]
    assert warm["raw_close"].tolist() == [expected, expected]
    assert warm.close.tolist() == [20.0, 20.0]
    pd.testing.assert_series_equal(cold["raw_close"], warm["raw_close"])
