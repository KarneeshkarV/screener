"""A split re-bases the vendor's history; a cache entry must not outlive it.

With ``auto_adjust=True`` yfinance back-propagates a split into every bar it
serves, so a cache entry written before one prices the same sessions on a
scale the vendor has abandoned. The date-keyed merge would stitch the two
together into a series with a fabricated jump at the seam, and every return
computed across that seam is wrong - a 1:125 reverse split turned a -96%
loser into a top-ranked momentum winner on a live screen.
"""

from __future__ import annotations

from datetime import date
from unittest.mock import patch

import pandas as pd
import pytest

from screener.backtester.data import YFinancePriceFetcher, _save_cache
from screener.backtester.price_cache import (
    cache_path,
    coverage_path,
    empty_history_path,
    has_scale_verified,
    scale_verified_path,
)
from screener.backtester.price_frames import has_price_seam, overlap_rescaled


def _full_key(ticker: str) -> str:
    return YFinancePriceFetcher()._cache_key(ticker)


def _frame(start: str | pd.Timestamp, periods: int, price: float) -> pd.DataFrame:
    idx = pd.bdate_range(pd.Timestamp(start), periods=periods)
    return pd.DataFrame(
        {
            "open": [price] * periods,
            "high": [price] * periods,
            "low": [price] * periods,
            "close": [price] * periods,
            "volume": [1_000] * periods,
        },
        index=idx,
    )


def _download_frame(price: float, start, end) -> pd.DataFrame:
    idx = pd.bdate_range(pd.Timestamp(start), pd.Timestamp(end) - pd.Timedelta(days=1))
    return pd.DataFrame(
        {
            "Open": [price] * len(idx),
            "High": [price] * len(idx),
            "Low": [price] * len(idx),
            "Close": [price] * len(idx),
            "Volume": [1_000] * len(idx),
        },
        index=idx,
    )


def test_overlap_rescaled_spots_a_reverse_split() -> None:
    cached = _frame("2026-01-05", 10, 2.0)
    fresh = _frame("2026-01-12", 10, 250.0)
    assert overlap_rescaled(cached, fresh)


def test_overlap_rescaled_spots_a_forward_split() -> None:
    cached = _frame("2026-01-05", 10, 250.0)
    fresh = _frame("2026-01-12", 10, 2.0)
    assert overlap_rescaled(cached, fresh)


def test_overlap_rescaled_accepts_an_unchanged_scale() -> None:
    cached = _frame("2026-01-05", 10, 10.0)
    fresh = _frame("2026-01-12", 10, 10.0)
    assert not overlap_rescaled(cached, fresh)


def test_overlap_rescaled_needs_an_overlap_to_judge() -> None:
    cached = _frame("2026-01-05", 5, 2.0)
    fresh = _frame("2026-02-02", 5, 250.0)
    assert not overlap_rescaled(cached, fresh)


def test_overlap_rescaled_tolerates_vendor_rounding() -> None:
    cached = _frame("2026-01-05", 10, 10.0)
    fresh = _frame("2026-01-12", 10, 10.001)
    assert not overlap_rescaled(cached, fresh)


@pytest.mark.parametrize("ratio", [10.0, 0.1])
def test_has_price_seam_finds_a_stitched_jump(ratio: float) -> None:
    before = _frame("2026-01-05", 5, 2.0)
    after = _frame("2026-01-12", 5, 2.0 * ratio)
    assert has_price_seam(pd.concat([before, after]))


def test_has_price_seam_ignores_an_ordinary_series() -> None:
    assert not has_price_seam(_frame("2026-01-05", 20, 10.0))


def test_rescaled_cache_is_discarded_not_merged(tmp_path, monkeypatch) -> None:
    import yfinance as yf

    ticker = "SPLITCO"
    _save_cache(_full_key(ticker), _frame("2026-01-05", 40, 2.0), tmp_path)
    scale_verified_path(_full_key(ticker), tmp_path).write_text("{}")

    windows: list[tuple] = []

    def fake_download(tickers, **kwargs):
        windows.append((kwargs["start"], kwargs["end"]))
        return _download_frame(250.0, kwargs["start"], kwargs["end"])

    monkeypatch.setattr(yf, "download", fake_download)
    monkeypatch.setattr(
        "screener.backtester.price_cache.needs_tail_refresh",
        lambda path, end: True,
    )
    monkeypatch.setattr(
        "screener.backtester.data._needs_tail_refresh", lambda path, end: True
    )

    fetcher = YFinancePriceFetcher(cache_dir=tmp_path)
    frames = fetcher.fetch([ticker], date(2026, 1, 5), date(2026, 3, 2))
    close = frames[ticker]["close"]

    assert not close.empty
    assert (close == 250.0).all()
    assert not has_price_seam(frames[ticker])
    assert len(windows) >= 2


def test_unchanged_scale_keeps_the_ordinary_merge(tmp_path, monkeypatch) -> None:
    import yfinance as yf

    ticker = "CALMCO"
    _save_cache(_full_key(ticker), _frame("2026-01-05", 40, 10.0), tmp_path)
    scale_verified_path(_full_key(ticker), tmp_path).write_text("{}")

    calls: list[tuple] = []

    def fake_download(tickers, **kwargs):
        calls.append((kwargs["start"], kwargs["end"]))
        return _download_frame(10.0, kwargs["start"], kwargs["end"])

    monkeypatch.setattr(yf, "download", fake_download)
    monkeypatch.setattr(
        "screener.backtester.data._needs_tail_refresh", lambda path, end: True
    )

    fetcher = YFinancePriceFetcher(cache_dir=tmp_path)
    frames = fetcher.fetch([ticker], date(2026, 1, 5), date(2026, 3, 2))
    assert (frames[ticker]["close"] == 10.0).all()
    assert len(calls) == 1


@pytest.mark.parametrize("fail_first", [False, True])
def test_legacy_seam_entry_is_repaired_once(tmp_path, monkeypatch, fail_first) -> None:
    import yfinance as yf

    ticker = "LEGACY"
    stitched = pd.concat(
        [_frame("2026-01-05", 20, 2.0), _frame("2026-02-02", 20, 250.0)]
    )
    _save_cache(_full_key(ticker), stitched, tmp_path)
    data_path = cache_path(_full_key(ticker), tmp_path)
    data_path.with_suffix(".scale.json").write_text("{}")
    assert not has_scale_verified(_full_key(ticker), tmp_path)

    calls: list[tuple] = []

    def fake_download(tickers, **kwargs):
        calls.append((kwargs["start"], kwargs["end"]))
        return _download_frame(250.0, "2026-01-05", kwargs["end"])

    monkeypatch.setattr(yf, "download", fake_download)
    fetcher = YFinancePriceFetcher(cache_dir=tmp_path)

    def fetch():
        frame = fetcher.fetch([ticker], date(2025, 12, 1), date(2026, 3, 2))[ticker]
        assert frame["close"].unique().tolist() == [250.0]
        return frame

    if fail_first:
        original = data_path.read_bytes()
        with patch.object(pd.DataFrame, "to_parquet", side_effect=OSError("disk full")):
            fetch()
        assert data_path.read_bytes() == original
        assert not has_scale_verified(_full_key(ticker), tmp_path)
        assert not coverage_path(_full_key(ticker), tmp_path).exists()
    repaired = fetch()
    assert has_scale_verified(_full_key(ticker), tmp_path)
    assert len(calls) == 1 + fail_first
    pd.testing.assert_frame_equal(fetch(), repaired, check_freq=False)
    assert len(calls) == 1 + fail_first


def test_dividend_rebase_under_the_split_tolerance_is_not_stitched(
    tmp_path, monkeypatch
) -> None:
    """A 0.5% dividend re-base re-downloads the entry instead of merging a seam.

    With full adjustment the vendor scales every bar before an ex-date by
    ``1 - dividend / close``. That is far under the split tolerance, so the
    tail merge kept the old-scale history and served a fake -0.5% return.
    """
    import yfinance as yf

    ticker = "DIVCO"
    _save_cache(_full_key(ticker), _frame("2026-01-05", 40, 100.0), tmp_path)
    scale_verified_path(_full_key(ticker), tmp_path).write_text("{}")

    calls: list[tuple] = []

    def fake_download(tickers, **kwargs):
        calls.append((kwargs["start"], kwargs["end"]))
        return _download_frame(99.5, kwargs["start"], kwargs["end"])

    monkeypatch.setattr(yf, "download", fake_download)
    monkeypatch.setattr(
        "screener.backtester.data._needs_tail_refresh", lambda path, end: True
    )

    fetcher = YFinancePriceFetcher(cache_dir=tmp_path)
    frames = fetcher.fetch([ticker], date(2026, 1, 5), date(2026, 3, 2))

    assert (frames[ticker]["close"] == 99.5).all()
    assert len(calls) == 2


def test_a_revised_newest_bar_is_not_a_rebase(tmp_path, monkeypatch) -> None:
    import yfinance as yf

    ticker = "REVCO"
    cached = _frame("2026-01-05", 40, 10.0)
    _save_cache(_full_key(ticker), cached, tmp_path)
    scale_verified_path(_full_key(ticker), tmp_path).write_text("{}")
    newest = cached.index[-1]

    calls: list[tuple] = []

    def fake_download(tickers, **kwargs):
        calls.append((kwargs["start"], kwargs["end"]))
        frame = _download_frame(10.0, kwargs["start"], kwargs["end"])
        frame.loc[frame.index == newest, "Close"] = 10.003
        return frame

    monkeypatch.setattr(yf, "download", fake_download)
    monkeypatch.setattr(
        "screener.backtester.data._needs_tail_refresh", lambda path, end: True
    )

    fetcher = YFinancePriceFetcher(cache_dir=tmp_path)
    frames = fetcher.fetch([ticker], date(2026, 1, 5), date(2026, 3, 2))

    assert frames[ticker].loc[newest, "close"] == 10.003
    assert len(calls) == 1


@pytest.mark.parametrize("mode", ["cached", "refresh", "force_full"])
def test_distrusted_cache_does_not_shorten_the_download(
    tmp_path, monkeypatch, mode: str
) -> None:
    import yfinance as yf

    ticker = "FULLCO"
    start, end = date(2026, 1, 5), date(2026, 4, 30)
    _save_cache(_full_key(ticker), _frame("2026-01-05", 40, 10.0), tmp_path)
    scale_verified_path(_full_key(ticker), tmp_path).write_text("{}")

    starts: list[pd.Timestamp] = []

    def fake_download(tickers, **kwargs):
        starts.append(pd.Timestamp(kwargs["start"]))
        return _download_frame(10.0, kwargs["start"], kwargs["end"])

    monkeypatch.setattr(yf, "download", fake_download)
    fetcher = YFinancePriceFetcher(cache_dir=tmp_path, refresh=mode == "refresh")
    first_replies = (
        {ticker: _frame("2026-01-05", 5, 10.0)} if mode == "force_full" else {}
    )
    fetcher._fetch_pass([ticker], start, end, first_replies)

    assert len(starts) == 1
    if mode == "cached":
        assert starts[0] > pd.Timestamp(start)
    else:
        assert starts[0] == pd.Timestamp(start)


@pytest.mark.parametrize("failure", ["empty", "offline", "partial", "missing_day"])
def test_incomplete_legacy_scale_check_preserves_history_and_retries(
    tmp_path, monkeypatch, failure
):
    import yfinance as yf
    from screener.providers import StaleDataError

    ticker = "LEGACY"
    key = _full_key(ticker)
    cached = pd.concat([_frame("2026-01-05", 20, 2.0), _frame("2026-02-02", 20, 250.0)])
    _save_cache(key, cached, tmp_path)
    path = cache_path(key, tmp_path)
    before = path.read_bytes()
    path.with_suffix(".scale.json").write_text("{}")
    start, end = cached.index[0].date(), cached.index[-1].date()

    def download(tickers, **kwargs):
        if failure == "offline":
            raise OSError("offline")
        if failure == "empty":
            return pd.DataFrame()
        full = _download_frame(250.0, kwargs["start"], kwargs["end"])
        if failure == "partial":
            return full.tail(5)
        if failure == "missing_day":
            return full.drop(full.index[20])
        return full

    monkeypatch.setattr(yf, "download", download)
    fetcher = YFinancePriceFetcher(cache_dir=tmp_path)
    with patch("screener.logging_config.get_logger") as logger:
        result = fetcher.fetch([ticker], start, end)[ticker]
        warning = logger.return_value.warning.call_args
        assert warning.args == ("price_scale_unverified",)
        assert warning.kwargs["ticker"] == ticker
        assert "unverified" in warning.kwargs["reason"]
    pd.testing.assert_frame_equal(result, cached, check_freq=False)
    with pytest.raises(StaleDataError, match="LEGACY"):
        YFinancePriceFetcher(cache_dir=tmp_path, strict=True).fetch(
            [ticker], start, end
        )
    assert path.read_bytes() == before
    assert not has_scale_verified(key, tmp_path)
    assert not coverage_path(key, tmp_path).exists()
    failure = None
    repaired = fetcher.fetch([ticker], start, end)[ticker]
    assert repaired.index.equals(cached.index)
    assert repaired.close.tolist() == [250.0] * len(cached)
    assert has_scale_verified(key, tmp_path)


def test_intraday_scale_recheck_preserves_bars_beyond_yahoo_limit(
    tmp_path, monkeypatch
):
    import yfinance as yf

    today = pd.Timestamp.now().normalize()
    cached = pd.concat(
        [
            _frame(today - pd.Timedelta(days=95), 2, 2.0),
            _frame(today - pd.Timedelta(days=10), 2, 250.0),
        ]
    )
    cached.index += pd.Timedelta(hours=15)
    fetcher = YFinancePriceFetcher(cache_dir=tmp_path, interval="5m")
    key = fetcher._cache_key("JUMP")
    _save_cache(key, cached, tmp_path)
    path = cache_path(key, tmp_path)
    before = path.read_bytes()
    path.with_suffix(".scale.json").write_text("{}")

    def limited_download(tickers, **kwargs):
        return cached.loc[kwargs["start"] :].rename(columns=str.title)

    monkeypatch.setattr(yf, "download", limited_download)
    result = fetcher.fetch(["JUMP"], cached.index[0].date(), cached.index[-1].date())
    pd.testing.assert_frame_equal(result["JUMP"], cached, check_freq=False)
    assert path.read_bytes() == before
    assert not has_scale_verified(key, tmp_path)
    assert not coverage_path(key, tmp_path).exists()


@pytest.mark.parametrize("refresh", [False, True])
@pytest.mark.parametrize("strict", [False, True])
def test_yahoo_rescale_keeps_requested_bars_older_than_the_limit(
    tmp_path, monkeypatch, refresh, strict
):
    import yfinance as yf
    from screener.providers import StaleDataError

    today = pd.Timestamp.now().normalize()
    cached = _frame(today - pd.Timedelta(days=80), 44, 100.0)
    fresh = _frame(today - pd.Timedelta(days=60), 41, 50.0)
    cached.index += pd.Timedelta(hours=15)
    fresh.index += pd.Timedelta(hours=15)
    fetcher = YFinancePriceFetcher(
        cache_dir=tmp_path, interval="5m", refresh=refresh, strict=strict
    )
    key = fetcher._cache_key("EXT")
    _save_cache(key, cached, tmp_path)
    path = cache_path(key, tmp_path)
    before = path.read_bytes()

    def download(tickers, **kwargs):
        return fresh.loc[kwargs["start"] : kwargs["end"]].rename(columns=str.title)

    monkeypatch.setattr(yf, "download", download)
    start, end = cached.index[0].date(), fresh.index[-1].date()
    if strict:
        with pytest.raises(StaleDataError, match="EXT"):
            fetcher.fetch(["EXT"], start, end)
    else:
        result = fetcher.fetch(["EXT"], start, end)["EXT"]
        pd.testing.assert_frame_equal(result, cached, check_freq=False)
    assert path.read_bytes() == before
    assert not coverage_path(key, tmp_path).exists()


def test_strict_scale_recheck_reports_all_failures_after_caching_successes(
    tmp_path, monkeypatch
):
    import yfinance as yf
    from screener.backtester.price_cache import load_cached_frame
    from screener.providers import StaleDataError

    fetcher = YFinancePriceFetcher(cache_dir=tmp_path, strict=True, max_workers=1)
    cached = pd.concat([_frame("2026-01-05", 5, 2.0), _frame("2026-01-12", 5, 250.0)])
    for ticker in ("BAD", "SHORT"):
        key = fetcher._cache_key(ticker)
        _save_cache(key, cached, tmp_path)
        cache_path(key, tmp_path).with_suffix(".scale.json").write_text("{}")
    rebased_key = fetcher._cache_key("REBASED")
    _save_cache(rebased_key, _frame("2025-12-08", 25, 25.0), tmp_path)

    def download(tickers, **kwargs):
        if tickers == "GOOD":
            return _download_frame(10.0, kwargs["start"], kwargs["end"])
        if tickers == "REBASED":
            return _download_frame(50.0, kwargs["start"], kwargs["end"])
        return pd.DataFrame()

    monkeypatch.setattr(yf, "download", download)
    with pytest.raises(StaleDataError, match="BAD, SHORT"):
        fetcher.fetch(
            ["BAD", "SHORT", "GOOD", "REBASED"], date(2026, 1, 5), date(2026, 1, 16)
        )
    saved = load_cached_frame(fetcher._cache_key("GOOD"), tmp_path)
    assert saved["close"].tolist() == [10.0] * 10
    assert load_cached_frame(rebased_key, tmp_path)["close"].tolist() == [50.0] * 30


def test_yahoo_history_only_retry_cannot_hide_newer_bars(tmp_path, monkeypatch):
    import yfinance as yf
    from screener.providers import StaleDataError

    fetcher = YFinancePriceFetcher(cache_dir=tmp_path, strict=True)
    key = fetcher._cache_key("EXT")
    cached = _frame("2026-01-05", 35, 100.0)
    _save_cache(key, cached, tmp_path)
    before = cache_path(key, tmp_path).read_bytes()
    newer = _frame("2026-02-16", 11, 50.0)
    replies = iter([newer, cached])
    monkeypatch.setattr(
        yf, "download", lambda *a, **kw: next(replies).rename(columns=str.title)
    )

    with pytest.raises(StaleDataError, match="EXT"):
        fetcher.fetch(["EXT"], date(2026, 1, 5), date(2026, 3, 2))
    assert cache_path(key, tmp_path).read_bytes() == before
    assert not coverage_path(key, tmp_path).exists()


@pytest.mark.parametrize("provider", ["yahoo", "fmp"])
@pytest.mark.parametrize("refresh", [False, True])
@pytest.mark.parametrize(
    "split, strict, retry",
    [
        (False, False, "capped"),
        (True, False, "capped"),
        (True, True, "empty"),
        (False, True, "history_only"),
        (True, True, "missing_bar"),
        (True, True, "missing_then_history"),
        (True, True, "different_gaps"),
        (True, False, "only_retry_complete"),
        (True, True, "uncached_gap"),
        (False, False, "full_retry"),
    ],
)
def test_intraday_repair_separates_requested_bars_from_cache_replacement(
    tmp_path, monkeypatch, provider, refresh, split, strict, retry
):
    from screener.backtester.data import FMPPriceFetcher, _fmp_cache_key
    from screener.providers import StaleDataError
    from tests.test_fmp_fetcher import DummySession

    today = pd.Timestamp.now().normalize()
    history_age = 45 if retry == "full_retry" else 95
    cached = _frame(today - pd.Timedelta(days=history_age), 2, 100.0)
    spans_limit = provider == "yahoo" and retry == "capped"
    age = 60 if spans_limit else 20
    fresh = _frame(today - pd.Timedelta(days=age), 8, 50.0 if split else 100.0)
    if split:
        cached = pd.concat([cached, _frame(fresh.index[0], 4, 100.0)])
    cached.index += pd.Timedelta(hours=15)
    fresh.index += pd.Timedelta(hours=15)
    first = second = fresh
    if retry == "empty":
        second = fresh.iloc[:0]
    elif retry == "history_only":
        second = cached
    elif retry in {"missing_bar", "missing_then_history", "only_retry_complete"}:
        first = fresh.drop(fresh.index[2])
        if retry == "missing_bar":
            second = first
        elif retry == "missing_then_history":
            second = cached
    elif retry in {"uncached_gap", "different_gaps"}:
        first = fresh.drop(fresh.index[6])
        if retry == "different_gaps":
            second = fresh.drop(fresh.index[5])
    elif retry == "full_retry":
        first = fresh.iloc[:-1]
        second = pd.concat([cached, fresh])
    if provider == "yahoo":
        import yfinance as yf

        fetcher = YFinancePriceFetcher(
            cache_dir=tmp_path, interval="5m", strict=strict, refresh=refresh
        )
        key = fetcher._cache_key("AAA")
        replies = iter([first, second])
        monkeypatch.setattr(
            "screener.backtester.data._retry_sleep", lambda seconds: None
        )
        monkeypatch.setattr(
            yf,
            "download",
            lambda *a, **kw: next(replies, second).rename(columns=str.title),
        )
    else:
        session = DummySession([])
        for frame in (first, second):
            bars = frame.reset_index(names="date")
            bars["date"] = bars["date"].dt.tz_localize("UTC").astype(str)
            session.payloads.append(bars.to_dict("records"))
        fetcher = FMPPriceFetcher(
            api_key="test-key",
            session=session,
            cache_dir=tmp_path,
            interval="5m",
            strict=strict,
            refresh=refresh,
        )
        key = _fmp_cache_key("AAA", True, "5m")
    _save_cache(key, cached, tmp_path)
    path = cache_path(key, tmp_path)
    before = path.read_bytes()
    start, end = fresh.index[0].date(), fresh.index[-1].date()
    if spans_limit:
        start = (today - pd.Timedelta(days=80)).date()
    if retry in {"missing_bar", "missing_then_history", "different_gaps"}:
        with pytest.raises(StaleDataError, match="AAA"):
            fetcher.fetch(["AAA"], start, end)
    else:
        result = fetcher.fetch(["AAA"], start, end)["AAA"]
        assert result.index.equals(fresh.index)
        assert result["close"].tolist() == fresh["close"].tolist()
    if retry == "full_retry":
        assert pd.read_parquet(path).index.equals(second.index)
        fetcher.refresh = False
        reread = fetcher.fetch(["AAA"], start, end)["AAA"]
        pd.testing.assert_frame_equal(reread, result, check_freq=False)
    else:
        assert path.read_bytes() == before
    assert not empty_history_path(key, tmp_path).exists()
    assert not coverage_path(key, tmp_path).exists()
