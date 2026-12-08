from __future__ import annotations

import sys
import types

import pandas as pd
import pytest

from screener.earnings_backtest import earnings_dates
from screener.earnings_backtest.earnings_dates import (
    INDIA_EARNINGS_FILING_LAG_DAYS,
    collect_earnings_events,
    fetch_earnings_dates_openscreener,
)


@pytest.fixture(autouse=True)
def _no_disk_cache(monkeypatch):
    monkeypatch.setattr(
        earnings_dates, "cached_json_call", lambda *a, **kw: kw["fetch"]()
    )


class _FakeStock:
    _PAYLOAD = {
        "quarterly_results": [
            {"date": "Dec 2023", "eps": 10.0},
            {"date": "Mar 2024", "eps": 12.0},
        ]
    }

    def __init__(self, symbol, scraper=None):
        self.symbol = symbol

    def fetch(self, section):
        return self._PAYLOAD

    def shareholding_quarterly(self):
        return []


@pytest.fixture(autouse=True)
def _stub_openscreener(monkeypatch):
    module = types.ModuleType("openscreener")
    module.Stock = _FakeStock
    monkeypatch.setitem(sys.modules, "openscreener", module)


def test_openscreener_floor_is_conservative_upper_bound_no_leak():
    NO_LEAK_FLOOR_DAYS = 60
    assert INDIA_EARNINGS_FILING_LAG_DAYS >= NO_LEAK_FLOOR_DAYS

    ed = fetch_earnings_dates_openscreener("RELIANCE.NS", years=5)
    assert ed is not None and not ed.empty

    mar_end = pd.Timestamp("2024-03-31")
    floor = mar_end + pd.Timedelta(days=NO_LEAK_FLOOR_DAYS)
    mar_events = [ts for ts in ed.index if (ts + pd.offsets.QuarterEnd(-1)) == mar_end]
    assert mar_events, "expected a Mar-2024 quarter event"
    for ts in mar_events:
        assert ts >= floor
    for delay in range(45, 61):
        real_announcement = mar_end + pd.Timedelta(days=delay)
        assert all(ts >= real_announcement for ts in mar_events)


def test_openscreener_event_date_is_after_period_end():
    ed = fetch_earnings_dates_openscreener("RELIANCE.NS", years=5)
    assert ed is not None and not ed.empty

    mar_end = pd.Timestamp("2024-03-31")
    expected = mar_end + pd.Timedelta(days=INDIA_EARNINGS_FILING_LAG_DAYS)
    assert expected in ed.index
    assert mar_end not in ed.index

    dec_end = pd.Timestamp("2023-12-31")
    assert dec_end + pd.Timedelta(days=INDIA_EARNINGS_FILING_LAG_DAYS) in ed.index

    period_ends = {mar_end, dec_end}
    for ts in ed.index:
        matched = ts - pd.Timedelta(days=INDIA_EARNINGS_FILING_LAG_DAYS)
        assert matched in period_ends
        assert ts > matched


def test_collect_prefers_nse_announcement_and_dedups(monkeypatch):
    nse_date = pd.Timestamp("2024-05-25")
    nse_df = pd.DataFrame(
        {
            "ticker": ["RELIANCE.NS"],
            "earnings_date": [nse_date],
            "desc": ["Financial Results"],
        }
    )
    monkeypatch.setattr(earnings_dates, "fetch_earnings_dates_nse", lambda: nse_df)

    events = collect_earnings_events(["RELIANCE.NS"], years=5, market="india")
    rel = events[events["ticker"] == "RELIANCE.NS"].copy()
    rel["earnings_date"] = pd.to_datetime(rel["earnings_date"])
    dates = set(rel["earnings_date"])

    assert nse_date in dates
    osc_estimate = pd.Timestamp("2024-03-31") + pd.Timedelta(
        days=INDIA_EARNINGS_FILING_LAG_DAYS
    )
    assert osc_estimate not in dates

    mar_q = pd.Period("2024Q1", freq="Q")
    mar_rows = rel[rel["earnings_date"].dt.to_period("Q") == mar_q]
    assert len(mar_rows) == 1

    dec_estimate = pd.Timestamp("2023-12-31") + pd.Timedelta(
        days=INDIA_EARNINGS_FILING_LAG_DAYS
    )
    assert dec_estimate in dates


def test_nse_board_meeting_notice_is_not_an_earnings_event(monkeypatch):
    anns = [
        {
            "desc": "Board Meeting Intimation",
            "symbol": "RELIANCE",
            "sort_date": "2026-04-10 18:00:00",
            "attchmntText": "Board Meeting to be held on 24-Apr-2026 to consider"
            " and approve the Audited Financial Results.",
        },
        {
            "desc": "Outcome of Board Meeting",
            "symbol": "RELIANCE",
            "sort_date": "2026-04-24 19:30:00",
            "attchmntText": "Audited Financial Results for the quarter ended"
            " March 31, 2026",
        },
        {
            "desc": "Financial Results",
            "symbol": "RELIANCE",
            "sort_date": "2026-04-25 09:00:00",
            "attchmntText": "Audited Financial Results (revised filing)",
        },
    ]
    module = types.ModuleType("jugaad_data.nse")
    module.NSELive = lambda: types.SimpleNamespace(corporate_announcements=lambda: anns)
    monkeypatch.setitem(sys.modules, "jugaad_data", types.ModuleType("jugaad_data"))
    monkeypatch.setitem(sys.modules, "jugaad_data.nse", module)
    fmp_row = {
        "ticker": "RELIANCE.NS",
        "earnings_date": pd.Timestamp("2026-04-24").date(),
        "eps_estimate": 10.0,
        "reported_eps": 12.0,
        "surprise_pct": 20.0,
    }
    monkeypatch.setattr(
        earnings_dates, "_fetch_fmp_earnings_rows", lambda *a: [fmp_row]
    )

    events = collect_earnings_events(
        ["RELIANCE.NS"], years=3, market="india", surprise_source="fmp"
    )

    assert list(pd.to_datetime(events["earnings_date"])) == [pd.Timestamp("2026-04-24")]
    assert events["surprise_pct"].tolist() == [20.0]


@pytest.mark.parametrize("delay_days", [20, 40, 55, 70, 89])
def test_announcement_maps_to_reporting_quarter_independent_oracle(delay_days):
    period_end = pd.Timestamp("2024-03-31")
    announcement = period_end + pd.Timedelta(days=delay_days)
    reported_quarter = (announcement + pd.offsets.QuarterEnd(-1)).to_period("Q")
    assert reported_quarter == pd.Period("2024Q1", freq="Q")
    assert reported_quarter == period_end.to_period("Q")
