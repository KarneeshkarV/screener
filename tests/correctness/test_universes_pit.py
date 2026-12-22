from __future__ import annotations

from datetime import date
from types import SimpleNamespace

import pandas as pd
import pytest

from screener import universes

_HISTORY: dict[date, tuple[str, ...]] = {
    date(2010, 1, 4): ("STAYC", "OLDCO", "EARLY"),
    date(2019, 3, 5): ("STAYC", "OLDCO"),
    date(2020, 7, 1): ("STAYC", "NEWCO"),
}
_CURRENT = ("STAYC", "NEWCO")
_FILLER_PREFIX = "FILL"


def _revid(when: date) -> int:
    return int(when.strftime("%Y%m%d"))


def _table(symbols: tuple[str, ...], *, column: str = "Symbol", dated: bool = False):
    padded = list(symbols) + [
        f"{_FILLER_PREFIX}{index:04d}"
        for index in range(universes._SP500_MIN_CONSTITUENT_ROWS)
    ]
    frame = {column: padded}
    if dated:
        frame["Date added"] = ["2005-01-03"] * len(padded)
    return pd.DataFrame(frame)


def _meaningful(symbols) -> set[str]:
    return {s for s in symbols if not s.startswith(_FILLER_PREFIX)}


def _patch(monkeypatch, tmp_path, *, history=None, column="Symbol") -> dict[str, int]:
    history = _HISTORY if history is None else history
    counter = {"revision_lookups": 0, "revision_parses": 0}
    monkeypatch.setattr(universes, "CACHE_DIR", tmp_path)

    def fake_get(url, *, params=None, **kwargs):
        params = params or {}
        if params.get("action") == "query":
            counter["revision_lookups"] += 1
            as_of = date.fromisoformat(str(params["rvstart"])[:10])
            candidates = [when for when in sorted(history) if when <= as_of]
            revisions = [{"revid": _revid(candidates[-1])}] if candidates else []
            return SimpleNamespace(
                raise_for_status=lambda: None,
                json=lambda: {"query": {"pages": [{"revisions": revisions}]}},
            )
        if params.get("action") == "parse":
            counter["revision_parses"] += 1
            return SimpleNamespace(
                raise_for_status=lambda: None,
                json=lambda: {"parse": {"text": f"REVISION:{params['oldid']}"}},
            )
        return SimpleNamespace(text="CURRENT", raise_for_status=lambda: None)

    def fake_read_html(buf, *args, **kwargs):
        raw = buf.getvalue() if hasattr(buf, "getvalue") else str(buf)
        if raw.startswith("REVISION:"):
            when = next(w for w in history if _revid(w) == int(raw.split(":", 1)[1]))
            return [_table(history[when], column=column)]
        return [_table(_CURRENT, dated=True)]

    monkeypatch.setattr(universes, "requests", SimpleNamespace(get=fake_get))
    monkeypatch.setattr(universes.pd, "read_html", fake_read_html)
    return counter


def test_post_as_of_addition_excluded_for_past_date(monkeypatch, tmp_path):
    _patch(monkeypatch, tmp_path)
    univ = universes.load_current_universe("sp500", as_of=date(2018, 1, 1))
    assert "NEWCO" not in univ.symbols
    assert "STAYC" in univ.symbols


def test_removed_ticker_included_for_past_date(monkeypatch, tmp_path):
    _patch(monkeypatch, tmp_path)
    univ = universes.load_current_universe("sp500", as_of=date(2018, 1, 1))
    assert "OLDCO" in univ.symbols
    assert "EARLY" in univ.symbols


def test_reconstruction_reads_the_revision_current_at_as_of(monkeypatch, tmp_path):
    _patch(monkeypatch, tmp_path)
    univ = universes.load_current_universe("sp500", as_of=date(2019, 6, 1))
    assert _meaningful(univ.symbols) == {"STAYC", "OLDCO"}
    assert univ.source.endswith(str(_revid(date(2019, 3, 5))))


def test_current_as_of_returns_current_members(monkeypatch, tmp_path):
    counter = _patch(monkeypatch, tmp_path)
    univ = universes.load_current_universe("sp500", as_of=date.today(), use_cache=False)
    assert _meaningful(univ.symbols) == set(_CURRENT)
    assert counter["revision_lookups"] == 0


def test_old_revisions_ticker_symbol_column_is_read(monkeypatch, tmp_path):
    _patch(monkeypatch, tmp_path, column="Ticker symbol")
    univ = universes.load_current_universe("sp500", as_of=date(2018, 1, 1))
    assert "OLDCO" in univ.symbols


def test_revision_table_below_minimum_rows_is_not_a_constituent_table(
    monkeypatch, tmp_path
):
    _patch(monkeypatch, tmp_path)
    monkeypatch.setattr(
        universes.pd,
        "read_html",
        lambda *a, **k: [pd.DataFrame({"Symbol": ["STAYC", "OLDCO"]})],
    )
    assert universes._sp500_symbols_from_revision_html("REVISION:20100104") is None


def test_parsed_revision_is_cached_and_reused(monkeypatch, tmp_path):
    counter = _patch(monkeypatch, tmp_path)
    first = universes._sp500_revision_members(_revid(date(2010, 1, 4)))
    second = universes._sp500_revision_members(_revid(date(2010, 1, 4)))
    assert first == second
    assert counter["revision_parses"] == 1


def test_past_universe_cache_records_its_source_revision(monkeypatch, tmp_path):
    counter = _patch(monkeypatch, tmp_path)
    universes.load_current_universe("sp500", as_of=date(2018, 1, 1))
    cached = universes._read_cache("sp500", date(2018, 1, 1))
    assert cached is not None
    _, point_in_time, metadata = cached
    assert point_in_time
    assert metadata["sp500_pit_revid"] == str(_revid(date(2010, 1, 4)))

    lookups_before = counter["revision_lookups"]
    universes.load_current_universe("sp500", as_of=date(2018, 1, 1))
    assert counter["revision_lookups"] == lookups_before


def test_biased_fallback_cache_is_not_reused(monkeypatch, tmp_path):
    _patch(monkeypatch, tmp_path, history={})
    with pytest.warns(UserWarning, match="NOT point-in-time"):
        universes.load_current_universe("sp500", as_of=date(2018, 1, 1))
    cached = universes._read_cache("sp500", date(2018, 1, 1))
    assert cached is not None
    assert "sp500_pit_revid" not in cached[2]
    assert not universes._sp500_pit_cache_is_reusable(cached[2])


def test_membership_windows_span_the_backtest_range(monkeypatch, tmp_path):
    _patch(monkeypatch, tmp_path)
    windows = universes.load_sp500_membership_windows(
        start=date(2018, 1, 1), end=date(2021, 1, 1)
    )
    by_symbol = {
        symbol: (start, until)
        for symbol, start, until in windows
        if not symbol.startswith(_FILLER_PREFIX)
    }
    assert by_symbol["EARLY"][0] == date(2018, 1, 1)
    assert by_symbol["EARLY"][1] is not None
    assert by_symbol["NEWCO"][0] >= date(2020, 7, 1)
    assert by_symbol["STAYC"][1] is None


def test_membership_windows_empty_without_revision_history(monkeypatch, tmp_path):
    _patch(monkeypatch, tmp_path, history={})
    windows = universes.load_sp500_membership_windows(
        start=date(2018, 1, 1), end=date(2021, 1, 1)
    )
    assert windows == ()


def test_revision_id_for_a_past_date_is_cached_and_reused(monkeypatch, tmp_path):
    counter = _patch(monkeypatch, tmp_path)
    first = universes._sp500_revision_id_at(date(2018, 1, 1))
    second = universes._sp500_revision_id_at(date(2018, 1, 1))
    assert first == second == _revid(date(2010, 1, 4))
    assert counter["revision_lookups"] == 1

    universes._sp500_revision_id_at(date(2018, 1, 1), use_cache=False)
    assert counter["revision_lookups"] == 2


def test_revision_id_for_today_is_not_cached(monkeypatch, tmp_path):
    counter = _patch(monkeypatch, tmp_path, history={date.today(): _CURRENT})
    universes._sp500_revision_id_at(date.today())
    universes._sp500_revision_id_at(date.today())
    assert counter["revision_lookups"] == 2


def test_membership_windows_do_not_scrape_the_live_table_per_sample(
    monkeypatch, tmp_path
):
    counter = _patch(monkeypatch, tmp_path, history={})
    scrapes = {"count": 0}
    original = universes._fetch_sp500

    def counted(**kwargs):
        scrapes["count"] += 1
        return original(**kwargs)

    monkeypatch.setattr(universes, "_fetch_sp500", counted)
    assert (
        universes.load_sp500_membership_windows(
            start=date(2018, 1, 1), end=date(2021, 1, 1)
        )
        == ()
    )
    assert counter["revision_lookups"] == 1
    assert scrapes["count"] == 0


def test_point_in_time_selection_carries_windows(monkeypatch, tmp_path):
    _patch(monkeypatch, tmp_path)
    selection = universes.load_universe_selection(
        "sp500",
        market="us",
        as_of=date(2021, 1, 1),
        point_in_time=True,
        start=date(2018, 1, 1),
    )
    assert selection.membership_windows
    assert "EARLY" in selection.symbols


def test_selection_without_point_in_time_has_no_windows(monkeypatch, tmp_path):
    _patch(monkeypatch, tmp_path)
    selection = universes.load_universe_selection(
        "sp500", market="us", as_of=date.today()
    )
    assert selection.membership_windows == ()


def test_nifty_past_as_of_warns_not_point_in_time(monkeypatch, tmp_path):
    counter = {"fetches": 0}
    monkeypatch.setattr(universes, "CACHE_DIR", tmp_path)

    nifty_csv = "Symbol\nRELIANCE\nTCS\n"

    def fake_get(url, **kwargs):
        counter["fetches"] += 1
        return SimpleNamespace(text=nifty_csv, raise_for_status=lambda: None)

    monkeypatch.setattr(universes, "requests", SimpleNamespace(get=fake_get))

    with pytest.warns(UserWarning, match="NOT point-in-time"):
        univ = universes.load_current_universe(
            "nifty50", as_of=date(2018, 1, 1), use_cache=False
        )
    assert set(univ.symbols) == {"RELIANCE", "TCS"}


def test_nifty_current_as_of_does_not_warn(monkeypatch, tmp_path):
    monkeypatch.setattr(universes, "CACHE_DIR", tmp_path)
    nifty_csv = "Symbol\nRELIANCE\nTCS\n"

    def fake_get(url, **kwargs):
        return SimpleNamespace(text=nifty_csv, raise_for_status=lambda: None)

    monkeypatch.setattr(universes, "requests", SimpleNamespace(get=fake_get))

    with warnings_as_errors():
        univ = universes.load_current_universe(
            "nifty50", as_of=date.today(), use_cache=False
        )
    assert set(univ.symbols) == {"RELIANCE", "TCS"}


def test_sp500_unreadable_revision_warns_not_point_in_time(monkeypatch, tmp_path):
    _patch(monkeypatch, tmp_path, history={})

    with pytest.warns(UserWarning, match="NOT point-in-time"):
        univ = universes.load_current_universe(
            "sp500", as_of=date(2018, 1, 1), use_cache=False
        )
    assert "NEWCO" in univ.symbols


def test_sp500_as_of_before_the_oldest_revision_warns(monkeypatch, tmp_path):
    _patch(monkeypatch, tmp_path)
    with pytest.warns(UserWarning, match="NOT point-in-time"):
        universes.load_current_universe(
            "sp500", as_of=date(2009, 1, 1), use_cache=False
        )


def test_warning_fires_on_cache_hit(monkeypatch, tmp_path):
    monkeypatch.setattr(universes, "CACHE_DIR", tmp_path)
    nifty_csv = "Symbol\nRELIANCE\nTCS\n"
    monkeypatch.setattr(
        universes,
        "requests",
        SimpleNamespace(
            get=lambda *a, **k: SimpleNamespace(
                text=nifty_csv, raise_for_status=lambda: None
            )
        ),
    )
    with pytest.warns(UserWarning, match="NOT point-in-time"):
        universes.load_current_universe("nifty50", as_of=date(2018, 1, 1))
    with pytest.warns(UserWarning, match="NOT point-in-time"):
        universes.load_current_universe("nifty50", as_of=date(2018, 1, 1))


class warnings_as_errors:
    def __enter__(self):
        import warnings

        self._ctx = warnings.catch_warnings()
        self._ctx.__enter__()
        warnings.simplefilter("error")
        return self

    def __exit__(self, *exc):
        return self._ctx.__exit__(*exc)


def _unreadable(monkeypatch, *missing: date) -> None:
    original = universes._fetch_sp500_revision_snapshot
    monkeypatch.setattr(
        universes,
        "_fetch_sp500_revision_snapshot",
        lambda as_of, **kwargs: None if as_of in missing else original(as_of, **kwargs),
    )


def _select_sp500(start: date, end: date):
    return universes.load_universe_selection(
        "sp500", market="us", as_of=end, point_in_time=True, start=start
    )


def test_one_unreadable_sample_carries_the_previous_membership(monkeypatch, tmp_path):
    _patch(monkeypatch, tmp_path)
    _unreadable(monkeypatch, date(2020, 7, 1))
    selection = _select_sp500(date(2018, 1, 1), date(2021, 1, 1))
    windows = {
        symbol: (start, end) for symbol, start, end in selection.membership_windows
    }
    assert windows["OLDCO"][1] == date(2020, 10, 1)
    assert windows["NEWCO"] == (date(2020, 10, 1), None)
    assert "2020-07-01 from 2020-04-01" in selection.warnings[0]
    assert selection.warnings[0] in selection.source


def test_two_unreadable_samples_make_membership_unavailable(monkeypatch, tmp_path):
    _patch(monkeypatch, tmp_path)
    _unreadable(monkeypatch, date(2020, 4, 1), date(2020, 7, 1))
    assert (
        universes.load_sp500_membership_windows(
            start=date(2018, 1, 1), end=date(2021, 1, 1)
        )
        == ()
    )


@pytest.mark.parametrize(
    ("cached", "served"), [("2021-10-01", True), ("2021-07-01", False)]
)
def test_an_unreadable_first_sample_uses_a_recent_cached_revision(
    monkeypatch, tmp_path, cached, served
):
    _patch(monkeypatch, tmp_path)
    universes._sp500_revision_id_at(date.fromisoformat(cached))
    _unreadable(monkeypatch, date(2021, 12, 20))
    selection = _select_sp500(date(2021, 12, 20), date(2022, 6, 1))
    assert bool(selection.membership_windows) is served
    if served:
        assert min(start for _, start, _ in selection.membership_windows) == date(
            2021, 12, 20
        )


def test_wikipedia_rate_limits_are_not_waited_for(monkeypatch, tmp_path):
    from screener import resilience

    _patch(monkeypatch, tmp_path)
    monkeypatch.delitem(resilience._BREAKERS, "wikipedia", raising=False)
    calls = {"count": 0}

    def rate_limited(url, **kwargs):
        calls["count"] += 1
        return _http_error_response(429)

    monkeypatch.setattr(universes, "requests", SimpleNamespace(get=rate_limited))
    monkeypatch.setattr(universes, "call_with_resilience", _no_sleep_resilience())
    for month in range(1, 11):
        assert universes._sp500_revision_id_at(date(2018, month, 1)) is None
    assert calls["count"] == 5
    resilience._BREAKERS.pop("wikipedia", None)


def _no_sleep_resilience():
    from screener import resilience

    def call(*args, **kwargs):
        kwargs.setdefault("sleep", lambda _seconds: pytest.fail("slept"))
        kwargs.setdefault("rate_limiter", None)
        return resilience.call_with_resilience(*args, **kwargs)

    return call


def _http_error_response(status: int):
    import requests

    def raise_for_status():
        response = requests.Response()
        response.status_code = status
        raise requests.HTTPError(f"{status} error", response=response)

    return SimpleNamespace(raise_for_status=raise_for_status)
