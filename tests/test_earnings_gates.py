from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from threading import Barrier, get_ident

import pandas as pd
import pytest
from click.testing import CliRunner

from screener.backtester.models import BacktestConfig
from screener.backtester.rolling_candidates import (
    _build_rolling_candidate_matrices,
    _candidate_rows_for_day,
)
from screener.backtester.rolling_simulation import run_rolling_backtest
from screener.cli import cli
from screener.earnings_backtest.earnings_dates import (
    events_to_dates_map,
    fetch_next_earnings_dates,
    load_earnings_dates_map,
    next_earnings_date,
)
from screener.enrich import enrich_days_to_earnings, filter_earnings_buffer
from tests.conftest import StubPriceFetcher, make_bars

_AS_OF = datetime(2026, 8, 1, 12, 0, tzinfo=UTC)


def _rolling_cfg(**overrides) -> BacktestConfig:
    values = {
        "market": "us",
        "as_of": date(2024, 3, 1),
        "hold": 3,
        "top": 1,
        "entry_expr": "entry_signal > 0",
        "exit_expr": None,
        "stop_loss": None,
        "take_profit": None,
        "trailing_stop": None,
        "slippage_bps": 0.0,
        "commission_bps": 0.0,
        "initial_capital": 100_000.0,
        "benchmark": "SPY",
        "tickers": ("AAA",),
        "min_price": None,
        "min_avg_dollar_volume": None,
    }
    values.update(overrides)
    return BacktestConfig(**values)


def test_build_rolling_candidate_matrices_earnings_blackout():
    idx = pd.date_range("2024-01-01", periods=20, freq="D")
    bars = make_bars(n=20, open_base=100.0)
    bars.index = idx
    bars_by = {"AAA": bars, "BBB": bars.copy()}
    entry_sig = {
        "AAA": pd.Series(True, index=idx),
        "BBB": pd.Series(True, index=idx),
    }
    master = list(idx)
    earn_day = idx[10].date()
    warnings: list[str] = []
    mats = _build_rolling_candidate_matrices(
        bars_by,
        entry_sig,
        {},
        master,
        lookback_required=3,
        earnings_blackout={"AAA": [earn_day]},
        earnings_blackout_days=2,
        warnings=warnings,
    )
    assert bool(mats.signal_mat.iloc[5]["AAA"])
    assert bool(mats.signal_mat.iloc[12]["AAA"])
    assert not bool(mats.signal_mat.iloc[8]["AAA"])
    assert not bool(mats.signal_mat.iloc[9]["AAA"])
    assert not bool(mats.signal_mat.iloc[10]["AAA"])
    assert bool(mats.signal_mat.iloc[8]["BBB"])
    assert bool(mats.signal_mat.iloc[10]["BBB"])
    assert any("lack earnings dates" in w and "BBB" in w for w in warnings)


def test_build_rolling_candidate_matrices_earnings_blackout_includes_day_zero():
    idx = pd.date_range("2024-01-01", periods=10, freq="D")
    bars = make_bars(n=10, open_base=100.0)
    bars.index = idx
    mats = _build_rolling_candidate_matrices(
        {"AAA": bars},
        {"AAA": pd.Series(True, index=idx)},
        {},
        list(idx),
        lookback_required=1,
        earnings_blackout={"AAA": [idx[5].date()]},
        earnings_blackout_days=0,
    )
    assert bool(mats.signal_mat.iloc[4]["AAA"])
    assert not bool(mats.signal_mat.iloc[5]["AAA"])
    assert bool(mats.signal_mat.iloc[6]["AAA"])


def test_candidate_rows_empty_when_factor_scores_are_unknown():
    idx = pd.date_range("2024-01-01", periods=4, freq="D")
    bars = make_bars(n=4)
    bars.index = idx
    bars["rank_score"] = float("nan")
    mats = _build_rolling_candidate_matrices(
        {"AAA": bars},
        {"AAA": pd.Series(True, index=idx)},
        {},
        list(idx),
        lookback_required=1,
    )

    rows, warnings = _candidate_rows_for_day(idx[2], mats, exclude=set())

    assert rows == []
    assert warnings == []


def test_events_to_dates_map_and_load_stub():
    events = pd.DataFrame(
        {
            "ticker": ["AAPL", "AAPL", "MSFT"],
            "earnings_date": ["2024-01-15", "2024-04-20", "2024-02-01"],
        }
    )
    mapping = events_to_dates_map(events)
    assert mapping["AAPL"] == [date(2024, 1, 15), date(2024, 4, 20)]
    assert mapping["MSFT"] == [date(2024, 2, 1)]

    loaded = load_earnings_dates_map(
        ["AAPL", "MSFT"],
        "us",
        collect_fn=lambda tickers, years=5, market="us": events,
    )
    assert loaded == mapping

    empty = load_earnings_dates_map([], "us", collect_fn=lambda *a, **k: events)
    assert empty == {}


def test_earnings_date_mapping_handles_invalid_rows_and_provider_failure():
    assert events_to_dates_map(pd.DataFrame()) == {}
    assert events_to_dates_map(pd.DataFrame({"ticker": ["AAA"]})) == {}
    assert (
        events_to_dates_map(
            pd.DataFrame({"ticker": ["AAA"], "earnings_date": [pd.NaT]})
        )
        == {}
    )

    def boom(*args, **kwargs):
        raise RuntimeError("offline")

    assert load_earnings_dates_map(["AAA"], "us", collect_fn=boom) == {}


def test_next_earnings_date():
    as_of = date(2024, 3, 1)
    assert next_earnings_date([date(2024, 1, 1), date(2024, 4, 15)], as_of) == date(
        2024, 4, 15
    )
    assert next_earnings_date([date(2024, 1, 1)], as_of) is None
    assert next_earnings_date(None, as_of) is None
    assert next_earnings_date([date(2024, 3, 1)], as_of) == date(2024, 3, 1)
    assert next_earnings_date([pd.NaT, date(2024, 4, 1)], as_of) == date(2024, 4, 1)


def test_fetch_next_earnings_dates_us_stub():
    ed = pd.DataFrame(
        {"EPS Estimate": [1.0]},
        index=pd.DatetimeIndex(["2024-06-01"]),
    )

    out = fetch_next_earnings_dates(
        ["AAPL", "ZZZ"],
        "us",
        as_of=date(2024, 5, 1),
        yf_fetcher=lambda t: ed if t == "AAPL" else None,
    )
    assert out["AAPL"] == date(2024, 6, 1)
    assert out["ZZZ"] is None


def test_fetch_next_earnings_dates_us_fetches_tickers_concurrently():
    barrier = Barrier(2, timeout=2)
    thread_ids: set[int] = set()

    def yf_fetcher(ticker):
        thread_ids.add(get_ident())
        barrier.wait()
        return pd.DataFrame(
            {"EPS Estimate": [1.0]}, index=pd.to_datetime(["2024-05-10"])
        )

    out = fetch_next_earnings_dates(
        ["AAA", "BBB"],
        "us",
        as_of=date(2024, 5, 1),
        yf_fetcher=yf_fetcher,
    )

    assert out == {
        "AAA": date(2024, 5, 10),
        "BBB": date(2024, 5, 10),
    }
    assert len(thread_ids) == 2


def test_fetch_next_earnings_dates_india_stub():
    nse = pd.DataFrame(
        {
            "ticker": ["RELIANCE.NS", "TCS.NS"],
            "earnings_date": [pd.Timestamp("2024-07-10"), pd.Timestamp("2024-01-01")],
        }
    )
    out = fetch_next_earnings_dates(
        ["RELIANCE", "NSE:TCS", "INFY"],
        "india",
        as_of=date(2024, 6, 1),
        yf_fetcher=lambda _ticker: None,
        nse_fetcher=lambda: nse,
    )
    assert out["RELIANCE"] == date(2024, 7, 10)
    assert out["NSE:TCS"] is None
    assert out["INFY"] is None


def test_fetch_next_earnings_dates_provider_failure():
    def boom():
        raise RuntimeError("offline")

    out = fetch_next_earnings_dates(
        ["AAA"],
        "india",
        as_of=date(2024, 1, 1),
        yf_fetcher=lambda _ticker: None,
        nse_fetcher=boom,
    )
    assert out == {"AAA": None}


def test_fetch_next_earnings_dates_empty_and_provider_edge_cases():
    assert fetch_next_earnings_dates([], "us") == {}
    assert fetch_next_earnings_dates(
        ["AAA"],
        "india",
        yf_fetcher=lambda _ticker: None,
        nse_fetcher=lambda: pd.DataFrame(),
    ) == {"AAA": None}

    def yf_boom(_ticker):
        raise RuntimeError("offline")

    assert fetch_next_earnings_dates(["AAA"], "us", yf_fetcher=yf_boom) == {"AAA": None}
    assert fetch_next_earnings_dates(
        ["AAA"],
        "us",
        as_of=date(2024, 1, 1),
        yf_fetcher=lambda _ticker: [date(2024, 2, 1)],
    ) == {"AAA": date(2024, 2, 1)}


def test_rolling_backtest_loads_earnings_blackout_map(monkeypatch):
    bars = make_bars(n=20, seed=1)
    bars["entry_signal"] = 0.0
    bars.iloc[8, bars.columns.get_loc("entry_signal")] = 1.0
    benchmark = make_bars(n=20, seed=2, open_base=400.0)
    earnings_day = bars.index[8].date()
    calls: list[tuple[list[str], str, int]] = []

    def load_map(tickers, market, *, years):
        calls.append((tickers, market, years))
        return {"AAA": [earnings_day]}

    monkeypatch.setattr(
        "screener.earnings_backtest.earnings_dates.load_earnings_dates_map", load_map
    )
    result = run_rolling_backtest(
        _rolling_cfg(earnings_blackout_days=0),
        StubPriceFetcher({"AAA": bars, "SPY": benchmark}),
        start_date=bars.index[0].date(),
        end_date=bars.index[-1].date(),
    )

    assert [(tickers, market) for tickers, market, _years in calls] == [(["AAA"], "us")]
    years = calls[0][2]
    assert date.today() - timedelta(days=years * 365) <= bars.index[0].date()
    assert result.trades == []


def test_earnings_blackout_span_reaches_an_old_window(monkeypatch):
    from screener.backtester.price_panel import PricePanel
    from screener.backtester.signal_panel import (
        SignalPanelInputs,
        _resolve_earnings_blackout,
    )

    calls: list[int] = []

    def load_map(tickers, market, *, years):
        calls.append(years)
        return {}

    monkeypatch.setattr(
        "screener.earnings_backtest.earnings_dates.load_earnings_dates_map", load_map
    )
    inputs = SignalPanelInputs(
        market="us",
        entry_expr="close > 0",
        exit_expr=None,
        regime_filter=(),
        earnings_blackout_days=5,
        sector_neutral=False,
        min_price=None,
        min_avg_dollar_volume=None,
        avg_dollar_volume_window=20,
        membership_added=(),
        membership_windows=(),
        dynamic_universe_size=None,
        dynamic_universe_lookback=60,
        dynamic_universe_rebalance="monthly",
    )
    panel = PricePanel(
        tv_symbols=["NASDAQ:AAA"],
        yf_by_tv={"NASDAQ:AAA": "AAA"},
        bars_by_tv={},
        benchmark=pd.Series(dtype=float),
        lookback=1,
        master_dates=[],
    )
    start = pd.Timestamp("2015-01-02")
    _resolve_earnings_blackout(
        inputs,
        panel,
        start_ts=start,
        end_ts=pd.Timestamp("2016-12-30"),
        injected=None,
    )

    assert date.today() - timedelta(days=calls[0] * 365) <= start.date()


def test_enrich_days_to_earnings_and_buffer_filter():
    df = pd.DataFrame(
        {
            "name": ["AAA", "BBB", "CCC"],
            "close": [10.0, 20.0, 30.0],
        }
    )
    as_of = date(2024, 5, 1)

    def provider(symbols, market, *, as_of):
        return {
            "AAA": date(2024, 5, 6),
            "BBB": date(2024, 6, 1),
            "CCC": None,
        }

    enriched = enrich_days_to_earnings(df, "us", as_of=as_of, provider=provider)
    assert enriched["days_to_earnings"].tolist() == [5, 31, None]

    filtered = filter_earnings_buffer(enriched, 5)
    assert filtered["name"].tolist() == ["BBB", "CCC"]
    assert filtered["days_to_earnings"].tolist() == [31, None]


def test_enrich_days_to_earnings_provider_failure_leaves_column():
    df = pd.DataFrame({"name": ["AAA"]})

    def boom(*args, **kwargs):
        raise RuntimeError("offline")

    out = enrich_days_to_earnings(df, "us", provider=boom)
    assert "days_to_earnings" in out.columns
    assert out["days_to_earnings"].tolist() == [None]


def test_enrich_days_to_earnings_symbol_fallbacks_and_provider_protocol():
    assert enrich_days_to_earnings(pd.DataFrame(), "us").empty
    assert enrich_days_to_earnings(pd.DataFrame({"close": [1.0]}), "us")[
        "days_to_earnings"
    ].tolist() == [None]

    def provider(symbols, market, *, as_of):
        assert symbols == ["AAA"]
        assert market == "us"
        assert as_of == date(2024, 5, 1)
        return {"AAA": date(2024, 5, 1)}

    out = enrich_days_to_earnings(
        pd.DataFrame({"ticker": ["AAA"]}),
        "us",
        as_of=date(2024, 5, 1),
        provider=provider,
    )
    assert out["days_to_earnings"].tolist() == [0]


def test_filter_earnings_buffer_rejects_negative():
    with pytest.raises(ValueError):
        filter_earnings_buffer(pd.DataFrame({"days_to_earnings": [1]}), -1)


def test_filter_earnings_buffer_leaves_unenriched_frames_unchanged():
    empty = pd.DataFrame()
    plain = pd.DataFrame({"name": ["AAA"]})
    assert filter_earnings_buffer(empty, 1) is empty
    assert filter_earnings_buffer(plain, 1) is plain


def test_earnings_blackout_validation_errors():
    result = CliRunner().invoke(cli, ["backtest-rolling", "--earnings-blackout", "-1"])
    assert result.exit_code == 2
    assert "--earnings-blackout must be >= 0" in result.output

    with pytest.raises(ValueError, match="unsupported interval"):
        _rolling_cfg(interval="2h")


def test_screen_workflow_earnings_buffer(monkeypatch, tmp_path):
    import screener.screen_workflow as sw
    from screener.criteria import FilterCriteriaSelection
    from screener.screen_workflow import (
        ScreenMode,
        ScreenRequest,
        run_screen_workflow,
    )

    frame = pd.DataFrame(
        {"name": ["AAA", "BBB", "CCC"], "description": ["a", "b", "c"]}
    )

    def fake_enrich(df, market):
        out = df.copy()
        out["days_to_earnings"] = [3, 20, None]
        return out

    monkeypatch.setattr(
        sw,
        "resolve_criteria",
        lambda names: FilterCriteriaSelection(tuple(names), "value", ["FILTER"]),
    )
    monkeypatch.setattr(sw, "scan", lambda **kwargs: (3, frame, _AS_OF))
    monkeypatch.setattr(sw, "enrich_days_to_earnings", fake_enrich)
    request = ScreenRequest(
        market="us",
        criteria_names=("value",),
        limit=5,
        order_by="volume",
        output_csv=True,
        detail=False,
        refresh=False,
        cache_ttl="15m",
        report_path=None,
        earnings_buffer=5,
    )
    outcome = run_screen_workflow(request)
    assert outcome.mode is ScreenMode.CSV
    assert outcome.df is not None
    assert outcome.df["name"].tolist() == ["BBB", "CCC"]


def test_enrich_days_to_earnings_default_provider(monkeypatch):
    from screener.earnings_backtest import earnings_dates

    as_of = date(2024, 3, 1)
    seen: list[tuple] = []

    def fake_fetch(symbols, market, *, as_of):
        seen.append((tuple(symbols), market, as_of))
        return {sym: as_of + timedelta(days=3) for sym in symbols}

    monkeypatch.setattr(earnings_dates, "fetch_next_earnings_dates", fake_fetch)
    df = pd.DataFrame([{"name": "AAA"}])
    enriched = enrich_days_to_earnings(df, "us", as_of=as_of)
    assert seen and seen[0][1] == "us"
    assert enriched["days_to_earnings"].tolist() == [3]


def test_events_to_dates_map_excludes_estimated_by_default(caplog):
    import logging

    events = pd.DataFrame(
        {
            "ticker": ["REAL.NS", "EST.NS"],
            "earnings_date": ["2024-05-25", "2024-05-30"],
            "date_source": ["nse", "openscreener_estimated"],
            "is_estimated": [False, True],
        }
    )

    with caplog.at_level(logging.WARNING):
        default_map = events_to_dates_map(events)
    assert default_map == {"REAL.NS": [date(2024, 5, 25)]}
    assert "dropped_estimated_earnings_dates" in caplog.text

    opt_in_map = events_to_dates_map(events, include_estimated=True)
    assert opt_in_map == {
        "REAL.NS": [date(2024, 5, 25)],
        "EST.NS": [date(2024, 5, 30)],
    }

    loaded = load_earnings_dates_map(
        ["REAL.NS", "EST.NS"],
        "india",
        collect_fn=lambda *a, **k: events,
    )
    assert loaded == {"REAL.NS": [date(2024, 5, 25)]}

    loaded_opt_in = load_earnings_dates_map(
        ["REAL.NS", "EST.NS"],
        "india",
        collect_fn=lambda *a, **k: events,
        include_estimated=True,
    )
    assert loaded_opt_in == opt_in_map


def test_earnings_blackout_emits_schedule_timestamp_caveat_warning(caplog):
    import logging

    idx = pd.date_range("2024-01-01", periods=10, freq="D")
    bars = make_bars(n=10, open_base=100.0)
    bars.index = idx

    warnings: list[str] = []
    with caplog.at_level(logging.WARNING):
        _build_rolling_candidate_matrices(
            {"AAA": bars},
            {"AAA": pd.Series(True, index=idx)},
            {},
            list(idx),
            lookback_required=1,
            earnings_blackout={"AAA": [idx[5].date()]},
            earnings_blackout_days=2,
            warnings=warnings,
        )
    assert any("schedule publication timestamps" in w for w in warnings)
    assert "earnings_blackout_without_schedule_timestamps" in caplog.text

    warnings_known: list[str] = []
    _build_rolling_candidate_matrices(
        {"AAA": bars},
        {"AAA": pd.Series(True, index=idx)},
        {},
        list(idx),
        lookback_required=1,
        earnings_blackout={"AAA": [idx[5].date()]},
        earnings_blackout_days=2,
        warnings=warnings_known,
        earnings_schedule_known=True,
    )
    assert not any("schedule publication timestamps" in w for w in warnings_known)
