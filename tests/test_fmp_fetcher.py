from __future__ import annotations

import os
import time
import urllib.parse
from datetime import date

import pandas as pd
import pytest

from screener import config as config_module
from screener import fmp as fmp_module
from screener.backtester import data as data_module
from screener.backtester.data import (
    ExchangeFallbackPriceFetcher,
    FallbackPriceFetcher,
    FMPPriceFetcher,
    _load_cached,
    _save_cache,
    build_price_fetcher,
)
from screener.backtester.sessions import US_SESSION
from screener.providers import StaleDataError


def _fmp_full_key(ticker: str) -> str:
    return data_module._fmp_cache_key(ticker, True)


class DummyResponse:
    def __init__(self, payload: object) -> None:
        self.payload = payload

    def raise_for_status(self) -> None:
        return None

    def json(self) -> object:
        return self.payload


class DummySession:
    def __init__(self, payload: object) -> None:
        self.payload = payload
        self.payloads: list[object] = []
        self.calls: list[tuple[str, dict]] = []

    def get(
        self, url: str, *, headers: dict[str, str], timeout: float
    ) -> DummyResponse:
        parsed = urllib.parse.urlparse(url)
        self.calls.append(
            (
                parsed.path,
                {
                    "params": dict(urllib.parse.parse_qsl(parsed.query)),
                    "timeout": timeout,
                    "headers": headers,
                },
            )
        )
        if self.payloads:
            self.payload = self.payloads.pop(0)
        return DummyResponse(self.payload)


def _payload() -> dict:
    return {
        "symbol": "AAA",
        "historical": [
            {
                "date": "2024-01-03",
                "open": 105,
                "high": 110,
                "low": 104,
                "close": 108,
                "adjClose": 54,
                "volume": 1200,
            },
            {
                "date": "2024-01-02",
                "open": 100,
                "high": 106,
                "low": 99,
                "close": 104,
                "adjClose": 52,
                "volume": 1000,
            },
        ],
    }


def test_fmp_fetcher_uses_api_key_and_normalizes_adjusted_prices(tmp_path):
    session = DummySession(_payload())
    fetcher = FMPPriceFetcher(
        api_key="test-key",
        cache_dir=tmp_path,
        session=session,
    )

    out = fetcher.fetch(["AAA"], date(2024, 1, 1), date(2024, 1, 5))

    assert session.calls[0][0].endswith("/historical-price-full/AAA")
    assert session.calls[0][1]["params"]["apikey"] == "test-key"
    assert session.calls[0][1]["headers"] == dict(fmp_module.DEFAULT_HEADERS)
    assert session.calls[0][1]["timeout"] == FMPPriceFetcher.PRICE_TIMEOUT_SECONDS
    frame = out["AAA"]
    assert list(frame.columns) == [
        "open",
        "high",
        "low",
        "close",
        "volume",
        "adj_close",
        "dollar_volume",
        "raw_close",
    ]
    assert frame.raw_close.tolist() == [104, 108]
    assert frame.index.tolist() == [
        pd.Timestamp("2024-01-02"),
        pd.Timestamp("2024-01-03"),
    ]
    assert frame.loc[pd.Timestamp("2024-01-02"), "close"] == 52
    assert frame.loc[pd.Timestamp("2024-01-03"), "open"] == 52.5
    assert frame.loc[pd.Timestamp("2024-01-02"), "dollar_volume"] == 104_000


def test_fmp_coverage_only_describes_persisted_prices(tmp_path, monkeypatch):
    from screener.backtester.price_cache import coverage_path

    session = DummySession(_payload())
    fetcher = FMPPriceFetcher(api_key="test-key", cache_dir=tmp_path, session=session)
    marker = coverage_path(_fmp_full_key("AAA"), tmp_path)

    def fail_write(*args, **kwargs):
        raise OSError("disk full")

    def fetch():
        frame = fetcher.fetch(["AAA"], date(2023, 12, 1), date(2024, 1, 5))["AAA"]
        assert frame.close.tolist() == [52, 54]

    with monkeypatch.context() as patch:
        patch.setattr(pd.DataFrame, "to_parquet", fail_write)
        fetch()
    assert not marker.exists()
    fetch()
    assert marker.exists()
    fetch()
    assert len(session.calls) == 2


def test_fmp_fetcher_uses_cache_on_second_call(tmp_path):
    session = DummySession(_payload())
    fetcher = FMPPriceFetcher(
        api_key="test-key",
        cache_dir=tmp_path,
        session=session,
    )

    first = fetcher.fetch(["AAA"], date(2024, 1, 1), date(2024, 1, 5))
    second = fetcher.fetch(["AAA"], date(2024, 1, 1), date(2024, 1, 5))

    assert len(session.calls) == 1
    assert first["AAA"].equals(second["AAA"])


def test_fmp_parallel_fetch_matches_serial_and_requests_each_ticker(tmp_path):
    tickers = ["AAA", "BBB", "CCC"]
    serial_session = DummySession(_payload())
    parallel_session = DummySession(_payload())
    serial = FMPPriceFetcher(
        api_key="test-key",
        cache_dir=tmp_path / "serial",
        session=serial_session,
        max_workers=1,
    ).fetch(tickers, date(2024, 1, 1), date(2024, 1, 5))
    parallel = FMPPriceFetcher(
        api_key="test-key",
        cache_dir=tmp_path / "parallel",
        session=parallel_session,
        max_workers=3,
    ).fetch(tickers, date(2024, 1, 1), date(2024, 1, 5))

    assert list(parallel) == tickers
    assert len(serial_session.calls) == len(tickers)
    assert len(parallel_session.calls) == len(tickers)
    assert {call[0].rsplit("/", 1)[-1] for call in parallel_session.calls} == set(
        tickers
    )
    for ticker in tickers:
        pd.testing.assert_frame_equal(parallel[ticker], serial[ticker])


def test_fmp_parallel_fetch_deduplicates_tickers_preserving_order(tmp_path):
    session = DummySession(_payload())
    fetcher = FMPPriceFetcher(
        api_key="test-key",
        cache_dir=tmp_path,
        session=session,
        max_workers=3,
    )

    out = fetcher.fetch(
        ["BBB", "AAA", "BBB", "", "CCC", "AAA"],
        date(2024, 1, 1),
        date(2024, 1, 5),
    )

    assert list(out) == ["BBB", "AAA", "CCC"]
    assert len(session.calls) == 3
    assert {call[0].rsplit("/", 1)[-1] for call in session.calls} == {
        "AAA",
        "BBB",
        "CCC",
    }


def test_fmp_stale_tail_without_scale_overlap_reloads_window(tmp_path, monkeypatch):
    today = US_SESSION.last_complete_date()
    initial_payload = {
        "historical": [
            {
                "date": day.date().isoformat(),
                "open": 100,
                "high": 102,
                "low": 99,
                "close": 101,
                "adjClose": 101,
                "volume": 1000,
            }
            for day in pd.date_range(today - pd.Timedelta(days=5), today)
        ]
    }
    session = DummySession(initial_payload)
    fetcher = FMPPriceFetcher(
        api_key="test-key",
        cache_dir=tmp_path,
        session=session,
    )
    fetcher.fetch(["AAA"], today - pd.Timedelta(days=5), today)
    cache_path = tmp_path / (_fmp_full_key("AAA") + ".parquet")
    old_mtime = time.time() - 7200
    os.utime(cache_path, (old_mtime, old_mtime))
    rescaled = [
        {
            "date": day.date().isoformat(),
            "open": 200,
            "high": 202,
            "low": 199,
            "close": 201,
            "adjClose": 201,
            "volume": 2000,
        }
        for day in pd.date_range(today - pd.Timedelta(days=5), today)
    ]
    session.payloads = [{"historical": rescaled[-1:]}, {"historical": rescaled}]
    monkeypatch.setenv("SCREENER_PRICE_TAIL_TTL_SECONDS", "3600")

    out = fetcher.fetch(["AAA"], today - pd.Timedelta(days=5), today)["AAA"]

    assert len(session.calls) == 3
    assert (
        session.calls[-2][1]["params"]["from"]
        == (pd.Timestamp(today) - pd.Timedelta(days=7)).date().isoformat()
    )
    assert (
        session.calls[-1][1]["params"]["from"]
        == (pd.Timestamp(today) - pd.Timedelta(days=5)).date().isoformat()
    )
    assert len(out) > 1
    assert (out["close"] == 201).all()


def test_fmp_refresh_merges_into_stored_history_instead_of_truncating_it(tmp_path):
    wide = pd.DataFrame(
        {
            "open": 100.0,
            "high": 101.0,
            "low": 99.0,
            "close": 100.5,
            "volume": 1000,
        },
        index=pd.bdate_range("2023-01-02", "2023-06-30"),
    )
    _save_cache(_fmp_full_key("AAA"), wide, tmp_path)

    narrow = {
        "historical": [
            {
                "date": day.date().isoformat(),
                "open": 100.0,
                "high": 101.0,
                "low": 99.0,
                "close": 100.5,
                "adjClose": 100.5,
                "volume": 2000,
            }
            for day in pd.bdate_range("2023-06-01", "2023-06-30")
        ]
    }
    session = DummySession(narrow)
    fetcher = FMPPriceFetcher(
        api_key="test-key",
        cache_dir=tmp_path,
        session=session,
        refresh=True,
    )

    out = fetcher.fetch(["AAA"], date(2023, 6, 1), date(2023, 6, 30))["AAA"]

    assert len(session.calls) == 1
    assert session.calls[0][0].endswith("/historical-price-full/AAA")

    stored = _load_cached(_fmp_full_key("AAA"), tmp_path)
    assert stored.index.min() == wide.index.min()
    assert stored.index.max() == wide.index.max()

    first_fresh = out.index[0]
    assert float(out.loc[first_fresh, "volume"]) == pytest.approx(2000)
    assert float(stored.loc[first_fresh, "volume"]) == pytest.approx(2000)

    sample = wide.index[20]
    assert float(stored.loc[sample, "close"]) == pytest.approx(
        float(wide.loc[sample, "close"])
    )


def test_fmp_refresh_without_strict_still_merges_failed_download_with_cache(tmp_path):
    cached = pd.DataFrame(
        {
            "open": 100.0,
            "high": 101.0,
            "low": 99.0,
            "close": 100.5,
            "volume": 1000,
        },
        index=pd.bdate_range("2024-01-02", "2024-01-19"),
    )
    _save_cache(_fmp_full_key("AAA"), cached, tmp_path)
    session = DummySession({})
    fetcher = FMPPriceFetcher(
        api_key="test-key",
        cache_dir=tmp_path,
        session=session,
        refresh=True,
    )

    out = fetcher.fetch(["AAA"], date(2024, 1, 2), date(2024, 1, 25))["AAA"]

    assert not out.empty
    assert out.index.max() == cached.index.max()


def test_fmp_strict_refresh_raises_instead_of_ranking_on_cache(tmp_path):
    cached = pd.DataFrame(
        {
            "open": 100.0,
            "high": 101.0,
            "low": 99.0,
            "close": 100.5,
            "volume": 1000,
        },
        index=pd.bdate_range("2024-01-02", "2024-01-19"),
    )
    _save_cache(_fmp_full_key("AAA"), cached, tmp_path)
    session = DummySession({})
    fetcher = FMPPriceFetcher(
        api_key="test-key",
        cache_dir=tmp_path,
        session=session,
        refresh=True,
        strict=True,
    )
    last_bar = cached.index.max().date()
    as_of = date(2024, 1, 25)
    age_days = (as_of - last_bar).days

    with pytest.raises(
        StaleDataError, match="strict refresh could not refresh bars for"
    ) as caught:
        fetcher.fetch(["AAA"], date(2024, 1, 2), as_of)

    message = str(caught.value)
    assert f"AAA (newest bar {last_bar}, {age_days} calendar days old)" in message


def test_fmp_strict_without_refresh_keeps_cache(tmp_path):
    cached = pd.DataFrame(
        {
            "open": 100.0,
            "high": 101.0,
            "low": 99.0,
            "close": 100.5,
            "volume": 1000,
        },
        index=pd.bdate_range("2024-01-02", "2024-01-19"),
    )
    _save_cache(_fmp_full_key("AAA"), cached, tmp_path)
    session = DummySession({})
    fetcher = FMPPriceFetcher(
        api_key="test-key",
        cache_dir=tmp_path,
        session=session,
        refresh=False,
        strict=True,
    )

    out = fetcher.fetch(["AAA"], date(2024, 1, 2), date(2024, 1, 19))["AAA"]

    assert not out.empty
    assert out.index.max() == cached.index.max()
    assert session.calls == []


def _intraday_payload() -> list[dict]:
    return [
        {
            "date": "2024-06-20 15:45:00",
            "open": 105,
            "low": 104,
            "high": 110,
            "close": 108,
            "volume": 1200,
        },
        {
            "date": "2024-06-20 15:30:00",
            "open": 100,
            "low": 99,
            "high": 106,
            "close": 104,
            "volume": 1000,
        },
    ]


@pytest.mark.parametrize("whole", [False, True])
def test_fmp_intraday_rescale_requests_and_protects_the_whole_cache(tmp_path, whole):
    recent = _intraday_payload()
    history = recent + [
        dict(row, date=row["date"].replace("2024-06-20", "2024-06-10"))
        for row in recent
    ]
    session = DummySession(history)
    fetcher = FMPPriceFetcher(
        api_key="test-key",
        cache_dir=tmp_path,
        session=session,
        interval="15m",
        refresh=True,
    )
    end = date(2024, 6, 20)
    fetcher.fetch(["AAA"], date(2024, 6, 10), end)
    key = data_module._fmp_cache_key("AAA", True, "15m")
    path = data_module._cache_path(key, tmp_path)
    before = path.read_bytes()
    for row in history:
        for col in ("open", "high", "low", "close"):
            row[col] *= 2
    session.payloads = [recent, history if whole else recent]

    fresh = fetcher.fetch(["AAA"], end, end)["AAA"]

    assert fresh["close"].tolist() == [208, 216]
    assert session.calls[-1][1]["params"]["from"] == "2024-06-10"
    if whole:
        stored = _load_cached(key, tmp_path, "15m")
        assert stored["close"].tolist() == [208, 216, 208, 216]
    else:
        assert path.read_bytes() == before


def test_fmp_intraday_uses_historical_chart_and_keeps_timestamps(tmp_path):
    session = DummySession(_intraday_payload())
    fetcher = FMPPriceFetcher(
        api_key="test-key",
        cache_dir=tmp_path,
        session=session,
        interval="15m",
    )

    out = fetcher.fetch(["AAA"], date(2024, 6, 18), date(2024, 6, 21))

    assert session.calls[0][0].endswith("/historical-chart/15min/AAA")
    frame = out["AAA"]
    assert frame.index.tolist() == [
        pd.Timestamp("2024-06-20 19:30:00"),
        pd.Timestamp("2024-06-20 19:45:00"),
    ]
    assert frame.loc[pd.Timestamp("2024-06-20 19:30:00"), "close"] == 104
    assert "adj_close" not in frame.columns


def test_fmp_intraday_cache_round_trip_preserves_timestamps(tmp_path):
    session = DummySession(_intraday_payload())
    fetcher = FMPPriceFetcher(
        api_key="test-key",
        cache_dir=tmp_path,
        session=session,
        interval="15m",
    )

    first = fetcher.fetch(["AAA"], date(2024, 6, 18), date(2024, 6, 21))
    second = fetcher.fetch(["AAA"], date(2024, 6, 18), date(2024, 6, 21))

    assert len(session.calls) == 1
    assert first["AAA"].equals(second["AAA"])
    assert second["AAA"].index.tolist() == [
        pd.Timestamp("2024-06-20 19:30:00"),
        pd.Timestamp("2024-06-20 19:45:00"),
    ]


def test_fmp_intraday_fetch_includes_whole_end_date(tmp_path):
    session = DummySession(_intraday_payload())
    fetcher = FMPPriceFetcher(
        api_key="test-key",
        cache_dir=tmp_path,
        session=session,
        interval="15m",
    )

    out = fetcher.fetch(["AAA"], date(2024, 6, 20), date(2024, 6, 20))

    assert out["AAA"].index.tolist() == [
        pd.Timestamp("2024-06-20 19:30:00"),
        pd.Timestamp("2024-06-20 19:45:00"),
    ]


def test_fmp_intraday_cache_key_is_namespaced_per_interval():
    assert data_module._fmp_cache_key("AAA", True) == "fmp_AAA__full_turnover_v4"
    assert data_module._fmp_cache_key("AAA", False) == "fmp_AAA__raw_v3"
    assert (
        data_module._fmp_cache_key("AAA", True, "15m")
        == "fmp_AAA__15m__full_turnover_v3"
    )
    assert data_module._fmp_cache_key("AAA", False, "15m") == "fmp_AAA__15m__raw_v3"


def test_fmp_fetcher_rejects_unsupported_interval():
    with pytest.raises(ValueError, match="interval"):
        FMPPriceFetcher(api_key="test-key", interval="45m")


def test_build_price_fetcher_intraday_includes_fmp_fallback(monkeypatch):
    monkeypatch.delenv("SCREENER_PRICE_PROVIDER", raising=False)
    monkeypatch.setenv("FMP_API_KEY", "env-key")

    fetcher = build_price_fetcher(interval="15m")

    assert isinstance(fetcher, ExchangeFallbackPriceFetcher)
    inner = fetcher.inner
    assert isinstance(inner, FallbackPriceFetcher)
    assert isinstance(inner.fallback, FMPPriceFetcher)
    assert inner.fallback.interval == "15m"


def test_build_price_fetcher_selects_fmp_from_env(monkeypatch):
    monkeypatch.setenv("SCREENER_PRICE_PROVIDER", "fmp")
    monkeypatch.setenv("FMP_API_KEY", "env-key")

    fetcher = build_price_fetcher()

    assert isinstance(fetcher, ExchangeFallbackPriceFetcher)
    assert isinstance(fetcher.inner, FMPPriceFetcher)


def test_build_price_fetcher_defaults_to_yfinance_with_fmp_fallback(monkeypatch):
    monkeypatch.delenv("SCREENER_PRICE_PROVIDER", raising=False)
    monkeypatch.setenv("FMP_API_KEY", "env-key")

    fetcher = build_price_fetcher()

    assert isinstance(fetcher, ExchangeFallbackPriceFetcher)
    assert isinstance(fetcher.inner, FallbackPriceFetcher)


def test_build_price_fetcher_loads_fmp_key_from_dotenv(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("SCREENER_PRICE_PROVIDER", raising=False)
    monkeypatch.delenv("FMP_API_KEY", raising=False)
    monkeypatch.setattr(config_module, "_DOTENV_LOADED", False)
    (tmp_path / ".env").write_text('FMP_API_KEY="dotenv-key"\n')

    fetcher = build_price_fetcher()

    assert isinstance(fetcher, ExchangeFallbackPriceFetcher)
    inner = fetcher.inner
    assert isinstance(inner, FallbackPriceFetcher)
    assert isinstance(inner.fallback, FMPPriceFetcher)
    assert inner.fallback.api_key == "dotenv-key"


def test_fallback_fetcher_fills_empty_primary_results():
    class StubFetcher:
        def __init__(self, frames: dict[str, pd.DataFrame]) -> None:
            self.frames = frames
            self.calls: list[list[str]] = []

        def fetch(self, tickers, start, end):
            ticker_list = list(tickers)
            self.calls.append(ticker_list)
            return {
                ticker: self.frames.get(ticker, pd.DataFrame())
                for ticker in ticker_list
            }

    fallback_frame = pd.DataFrame(
        {
            "open": [10.0],
            "high": [11.0],
            "low": [9.0],
            "close": [10.5],
            "volume": [1000],
        },
        index=pd.to_datetime(["2024-01-02"]),
    )
    primary = StubFetcher({"AAA": pd.DataFrame(), "BBB": fallback_frame})
    fallback = StubFetcher({"AAA": fallback_frame})
    fetcher = FallbackPriceFetcher(primary, fallback)

    out = fetcher.fetch(["AAA", "BBB"], date(2024, 1, 1), date(2024, 1, 5))

    assert fallback.calls == [["AAA"]]
    assert out["AAA"].equals(fallback_frame)
    assert out["BBB"].equals(fallback_frame)


class _ExchangeStubFetcher:
    def __init__(self, frames: dict[str, pd.DataFrame]) -> None:
        self.frames = frames
        self.calls: list[list[str]] = []

    def fetch(self, tickers, start, end):
        ticker_list = list(tickers)
        self.calls.append(ticker_list)
        return {
            ticker: self.frames.get(ticker, pd.DataFrame()) for ticker in ticker_list
        }


def _bse_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "open": [10.0],
            "high": [11.0],
            "low": [9.0],
            "close": [10.5],
            "volume": [1000],
        },
        index=pd.to_datetime(["2024-01-02"]),
    )


def test_exchange_fallback_retries_empty_nse_symbol_on_bse():
    frame = _bse_frame()
    inner = _ExchangeStubFetcher({"ADVPETR-B.BO": frame, "RELIANCE.NS": frame})
    fetcher = ExchangeFallbackPriceFetcher(inner)

    out = fetcher.fetch(
        ["RELIANCE.NS", "ADVPETR-B.NS"], date(2024, 1, 1), date(2024, 1, 5)
    )

    assert inner.calls == [["RELIANCE.NS", "ADVPETR-B.NS"], ["ADVPETR-B.BO"]]
    assert out["ADVPETR-B.NS"].equals(frame)
    assert out["RELIANCE.NS"].equals(frame)
    assert "ADVPETR-B.BO" not in out


def test_exchange_fallback_skips_retry_when_nse_has_data():
    inner = _ExchangeStubFetcher({"RELIANCE.NS": _bse_frame()})
    fetcher = ExchangeFallbackPriceFetcher(inner)

    fetcher.fetch(["RELIANCE.NS"], date(2024, 1, 1), date(2024, 1, 5))

    assert inner.calls == [["RELIANCE.NS"]]


def test_exchange_fallback_ignores_non_nse_symbols():
    inner = _ExchangeStubFetcher({})
    fetcher = ExchangeFallbackPriceFetcher(inner)

    fetcher.fetch(["AAPL", "TCS.BO"], date(2024, 1, 1), date(2024, 1, 5))

    assert inner.calls == [["AAPL", "TCS.BO"]]


def test_exchange_fallback_keeps_empty_frame_when_bse_also_empty():
    inner = _ExchangeStubFetcher({})
    fetcher = ExchangeFallbackPriceFetcher(inner)

    out = fetcher.fetch(["GONE.NS"], date(2024, 1, 1), date(2024, 1, 5))

    assert inner.calls == [["GONE.NS"], ["GONE.BO"]]
    assert out["GONE.NS"].empty


class _FailingSession:
    def __init__(self) -> None:
        self.calls = 0

    def get(self, url: str, *, headers: dict[str, str], timeout: float):
        self.calls += 1
        raise RuntimeError("429 Too Many Requests")


def test_a_failed_fmp_request_is_never_recorded_as_empty_history(tmp_path):
    from screener.backtester.price_cache import empty_history_path

    session = _FailingSession()
    fetcher = FMPPriceFetcher(
        api_key="test-key",
        cache_dir=tmp_path,
        session=session,
    )

    out = fetcher.fetch(["AAA"], date(2024, 1, 1), date(2024, 1, 5))

    assert out["AAA"].empty
    assert not empty_history_path(_fmp_full_key("AAA"), tmp_path).exists()

    before = session.calls
    fetcher.fetch(["AAA"], date(2024, 1, 1), date(2024, 1, 5))
    assert session.calls > before, "the second run must still ask the vendor"


def test_an_empty_fmp_payload_is_recorded_as_empty_history(tmp_path):
    from screener.backtester.price_cache import empty_history_path

    session = DummySession({"symbol": "AAA", "historical": []})
    fetcher = FMPPriceFetcher(
        api_key="test-key",
        cache_dir=tmp_path,
        session=session,
    )

    out = fetcher.fetch(["AAA"], date(2024, 1, 1), date(2024, 1, 5))

    assert out["AAA"].empty
    assert empty_history_path(_fmp_full_key("AAA"), tmp_path).exists()

    before = len(session.calls)
    fetcher.fetch(["AAA"], date(2024, 1, 1), date(2024, 1, 5))
    assert len(session.calls) == before, "the known-empty window is not re-asked"


@pytest.mark.parametrize("second_reply_is_whole", [True, False])
def test_fmp_refresh_replaces_a_rescaled_cache_only_with_whole_history(
    tmp_path, second_reply_is_whole
):
    wide = pd.DataFrame(
        {"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.5, "volume": 1000},
        index=pd.bdate_range("2023-01-02", "2023-06-30"),
    )
    _save_cache(_fmp_full_key("AAA"), wide, tmp_path)

    rescaled = [
        {
            "date": day.date().isoformat(),
            "open": 200,
            "high": 202,
            "low": 199,
            "close": 201,
            "adjClose": 201,
            "volume": 500,
        }
        for day in pd.bdate_range("2023-01-02", "2023-06-30")
    ]
    requested = {"historical": rescaled[-22:]}
    session = DummySession(requested)
    session.payloads = [
        requested,
        {"historical": rescaled} if second_reply_is_whole else requested,
    ]
    fetcher = FMPPriceFetcher(
        api_key="test-key",
        cache_dir=tmp_path,
        session=session,
        refresh=True,
    )

    out = fetcher.fetch(["AAA"], date(2023, 6, 1), date(2023, 6, 30))["AAA"]

    assert not out.empty
    assert float(out["close"].min()) == pytest.approx(201.0)
    assert len(out) == 22
    stored = _load_cached(_fmp_full_key("AAA"), tmp_path)
    assert len(stored) == len(wide)
    assert (stored["close"] == (201.0 if second_reply_is_whole else 100.5)).all()
    assert len(session.calls) == 2
    assert session.calls[1][1]["params"]["from"] == "2023-01-02"
