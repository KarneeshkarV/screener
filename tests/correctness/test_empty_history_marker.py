from __future__ import annotations

from datetime import date

import pandas as pd
import pytest

from screener.backtester.data import (
    FMPPriceFetcher,
    YFinancePriceFetcher,
    _load_cached,
    _save_cache,
)
from screener.backtester.price_cache import (
    empty_history_path,
    load_coverage,
    record_coverage,
    record_empty_history,
)
from tests.test_fmp_fetcher import DummySession, _fmp_full_key
from tests.test_yfinance_cache import _full_key, _plain_bars


def _empty_yfinance(monkeypatch) -> list[object]:
    import yfinance as yf

    calls: list[object] = []

    def empty_download(tickers, **kwargs):
        calls.append(tickers)
        return pd.DataFrame()

    monkeypatch.setattr(yf, "download", empty_download)
    return calls


def test_an_empty_yfinance_reply_over_cached_bars_writes_no_marker(
    tmp_path, monkeypatch
):
    calls = _empty_yfinance(monkeypatch)
    cached = _plain_bars(date(2024, 1, 2), date(2024, 1, 20)).rename(columns=str.lower)
    _save_cache(_full_key("AAA"), cached, tmp_path)

    refreshing = YFinancePriceFetcher(cache_dir=tmp_path, refresh=True)
    out = refreshing.fetch(["AAA"], date(2024, 1, 2), date(2024, 1, 25))

    assert out["AAA"].index.max() == cached.index.max()
    assert not empty_history_path(_full_key("AAA"), tmp_path).exists()

    before = len(calls)
    YFinancePriceFetcher(cache_dir=tmp_path).fetch(
        ["AAA"], date(2024, 1, 2), date(2024, 1, 25)
    )
    assert len(calls) > before, "the next run must still ask the vendor"


@pytest.mark.parametrize(
    ("cached_from", "cached_to"),
    [
        (date(2024, 1, 15), date(2024, 2, 1)),
        (date(2024, 1, 1), date(2024, 1, 13)),
    ],
    ids=["backfill", "extend"],
)
def test_an_empty_probe_that_overlaps_cached_bars_does_not_hide_the_gap(
    tmp_path, monkeypatch, cached_from, cached_to
):
    import yfinance as yf

    _empty_yfinance(monkeypatch)
    monkeypatch.setenv("SCREENER_PRICE_TAIL_TTL_SECONDS", "999999999")
    _save_cache(
        _full_key("AAA"),
        _plain_bars(cached_from, cached_to).rename(columns=str.lower),
        tmp_path,
    )

    fetcher = YFinancePriceFetcher(cache_dir=tmp_path)
    fetcher.fetch(["AAA"], date(2024, 1, 1), date(2024, 1, 31))

    assert not empty_history_path(_full_key("AAA"), tmp_path).exists()
    assert load_coverage(_full_key("AAA"), tmp_path) == (None, None)

    monkeypatch.setattr(
        yf, "download", lambda _t, **kw: _plain_bars(kw["start"], kw["end"])
    )
    out = fetcher.fetch(["AAA"], date(2024, 1, 1), date(2024, 1, 31))["AAA"]
    assert list(out.index) == list(pd.bdate_range("2024-01-01", "2024-01-31"))


def test_an_old_marker_that_contradicts_cached_bars_is_forgotten(tmp_path, monkeypatch):
    import yfinance as yf

    key = _full_key("AAA")
    _save_cache(
        key,
        _plain_bars(date(2024, 1, 2), date(2024, 1, 13)).rename(columns=str.lower),
        tmp_path,
    )
    window = pd.Timestamp("2024-01-08"), pd.Timestamp("2024-01-31")
    record_empty_history(key, *window, tmp_path)
    record_coverage(key, *window, window[0], pd.Timestamp("2024-01-12"), tmp_path)
    monkeypatch.setattr(
        yf, "download", lambda _t, **kw: _plain_bars(kw["start"], kw["end"])
    )

    out = YFinancePriceFetcher(cache_dir=tmp_path).fetch(
        ["AAA"], date(2024, 1, 2), date(2024, 1, 31)
    )["AAA"]

    assert out.index.max() == pd.Timestamp("2024-01-31")


@pytest.mark.parametrize("second_reply", ["empty", "short", "one-missing", "whole"])
def test_a_rescaled_yahoo_cache_is_replaced_only_by_a_whole_history(
    tmp_path, monkeypatch, second_reply
):
    import yfinance as yf

    key = _full_key("AAA")
    cached = _plain_bars(date(2023, 1, 2), date(2024, 1, 13))
    _save_cache(key, cached.rename(columns=str.lower), tmp_path)
    starts: list[pd.Timestamp] = []

    def split_after_the_cache(_tickers, **kwargs):
        starts.append(pd.Timestamp(kwargs["start"]))
        reply = _plain_bars(kwargs["start"], kwargs["end"]) / 2
        if len(starts) == 1 or second_reply == "whole":
            return reply
        return {
            "empty": reply.iloc[:0],
            "short": reply.iloc[-15:],
            "one-missing": reply.drop(reply.index[100]),
        }[second_reply]

    monkeypatch.setattr(yf, "download", split_after_the_cache)

    YFinancePriceFetcher(cache_dir=tmp_path).fetch(
        ["AAA"], date(2023, 6, 1), date(2024, 1, 31)
    )

    assert starts[1] == cached.index[0], "the replacement asks for all stored history"
    stored = _load_cached(key, tmp_path)
    assert stored.index.min() == cached.index.min()
    if second_reply == "whole":
        assert stored.index.max() == pd.Timestamp("2024-01-31")
        assert stored["close"].iloc[0] == cached["Close"].iloc[0] / 2
    else:
        assert stored["close"].tolist() == cached["Close"].tolist()


def test_an_empty_fmp_reply_over_cached_bars_writes_no_marker(tmp_path):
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
    session = DummySession({"symbol": "AAA", "historical": []})
    fetcher = FMPPriceFetcher(
        api_key="test-key",
        cache_dir=tmp_path,
        session=session,
    )

    out = fetcher.fetch(["AAA"], date(2024, 1, 2), date(2024, 1, 25))

    assert out["AAA"].index.max() == cached.index.max()
    assert not empty_history_path(_fmp_full_key("AAA"), tmp_path).exists()

    before = len(session.calls)
    fetcher.fetch(["AAA"], date(2024, 1, 2), date(2024, 1, 25))
    assert len(session.calls) > before, "the next run must still ask the vendor"
