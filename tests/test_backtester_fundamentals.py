from __future__ import annotations

import copy
import pickle
import threading
from collections.abc import Iterable
from datetime import date

import pandas as pd
import pytest
import requests
from click.testing import CliRunner

from screener.backtester import fundamentals
from screener.backtester.models import BacktestConfig
from screener.backtester.rolling_simulation import run_rolling_backtest
from screener.cli import cli
from tests.conftest import StubPriceFetcher, make_bars


def _cfg(**overrides) -> BacktestConfig:
    defaults = dict(
        market="us",
        as_of=date(2024, 3, 1),
        hold=3,
        top=1,
        entry_expr="roe_ttm > 15 and close > 0",
        exit_expr=None,
        stop_loss=None,
        take_profit=None,
        trailing_stop=None,
        slippage_bps=0.0,
        commission_bps=0.0,
        initial_capital=10_000.0,
        benchmark="SPY",
        tickers=("AAA",),
        min_price=None,
        min_avg_dollar_volume=None,
    )
    defaults.update(overrides)
    return BacktestConfig(**defaults)


def _sample_payload() -> dict[str, object]:
    return {
        "income": [
            {
                "date": "2024-01-31",
                "acceptedDate": "2024-02-05 16:30:00",
                "revenue": 120.0,
                "eps": 1.2,
            },
            {
                "date": "2023-01-31",
                "acceptedDate": "2023-02-04 16:30:00",
                "revenue": 100.0,
                "eps": 1.0,
            },
            {
                "date": "2022-10-31",
                "acceptedDate": "2022-11-04 16:30:00",
                "revenue": 90.0,
                "eps": 0.9,
            },
        ],
        "ratios": [
            {
                "date": "2024-01-31",
                "acceptedDate": "2024-02-05 16:30:00",
                "priceEarningsRatio": 20.0,
                "priceToBookRatio": 3.0,
                "returnOnEquityTTM": 0.18,
                "debtEquityRatio": 0.4,
            }
        ],
        "key_metrics": [
            {"date": "2024-01-31", "acceptedDate": "2024-02-05", "peRatioTTM": 19.0}
        ],
        "balance": [{"date": "2024-01-31", "totalDebt": 40.0}],
        "enterprise_values": [
            {
                "date": "2024-01-31",
                "acceptedDate": "2024-02-05",
                "marketCapitalization": 5_000_000_000.0,
            }
        ],
    }


def test_fmp_payload_normalizes_effective_dates_and_fields():
    frame = fundamentals._normalize_fmp_payload(
        _sample_payload(),
        fields=fundamentals.DEFAULT_FUNDAMENTAL_FIELDS,
        lag_days=1,
    )

    assert pd.Timestamp("2024-02-06") in frame.index
    row = frame.loc[pd.Timestamp("2024-02-06")]
    assert row["pe_ttm"] == 19.0
    assert row["pb_ttm"] == 3.0
    assert row["roe_ttm"] == 18.0
    assert row["revenue_growth_yoy"] == pytest.approx(20.0)
    assert row["eps_growth_yoy"] == pytest.approx(20.0)
    assert row["revenue_up_3q"] == 1.0
    assert row["market_cap"] == 5_000_000_000.0


def test_openscreener_payload_normalizes_revenue_up_3q_with_india_lag():
    frame = fundamentals._normalize_openscreener_payload(
        {
            "quarterly_results": [
                {"date": "Dec 2024", "sales": 130.0},
                {"date": "Sep 2024", "sales": 120.0},
                {"date": "Jun 2024", "sales": 100.0},
                {"date": "Mar 2024", "sales": 110.0},
            ]
        },
        fields=("revenue_up_3q",),
        lag_days=60,
    )

    assert pd.Timestamp("2025-03-01") in frame.index
    assert frame.loc[pd.Timestamp("2025-03-01"), "revenue_up_3q"] == 1.0
    assert frame.loc[pd.Timestamp("2024-11-29"), "revenue_up_3q"] == 0.0


def test_yfinance_fetcher_fetches_quarterly_revenue(monkeypatch, fake_provider):
    monkeypatch.setattr(
        fundamentals, "_YFINANCE_FUNDAMENTALS_PROVIDER", fake_provider()
    )
    monkeypatch.setattr(
        fundamentals,
        "_fetch_yfinance_quarterly_revenue",
        lambda ticker: {
            "quarterly_results": [
                {"date": "Dec 2024", "sales": 130.0},
                {"date": "Sep 2024", "sales": 120.0},
                {"date": "Jun 2024", "sales": 100.0},
            ]
        },
    )

    fetcher = fundamentals.YFinanceFundamentalFetcher(
        fields=("revenue_up_3q",), lag_days=60
    )
    out = fetcher.fetch(
        ["RELIANCE.NS"],
        date(2024, 1, 1),
        date(2025, 12, 31),
    )

    assert out["RELIANCE.NS"].loc[pd.Timestamp("2025-03-01"), "revenue_up_3q"] == 1.0


def test_merge_fundamentals_forward_fills_only_after_effective_date():
    bars = make_bars(start="2024-02-01", n=8)
    fundamentals_frame = pd.DataFrame(
        {"roe_ttm": [18.0]},
        index=pd.DatetimeIndex([pd.Timestamp("2024-02-06")]),
    )

    merged = fundamentals.merge_fundamentals_into_bars(
        {"AAA": bars},
        {"AAA": fundamentals_frame},
        {"AAA": "AAA"},
        filing_lag_days=fundamentals.INDIA_FUNDAMENTAL_FILING_LAG_DAYS,
        effective_date_kind=fundamentals.EFFECTIVE_DATE_KIND_FILING_TIMESTAMP,
    )["AAA"]

    assert pd.isna(merged.loc[pd.Timestamp("2024-02-05"), "roe_ttm"])
    assert merged.loc[pd.Timestamp("2024-02-06"), "roe_ttm"] == 18.0
    assert merged.loc[pd.Timestamp("2024-02-08"), "roe_ttm"] == 18.0


class _StubFundamentalFetcher:
    lag_days = 0
    effective_date_kind = fundamentals.EFFECTIVE_DATE_KIND_FILING_TIMESTAMP

    def __init__(self, frame: pd.DataFrame | None = None) -> None:
        self.frame = frame

    def fetch(
        self,
        tickers: Iterable[str],
        start: date,
        end: date,
    ) -> dict[str, pd.DataFrame]:
        return {
            ticker: self.frame.copy() if self.frame is not None else pd.DataFrame()
            for ticker in tickers
        }


def test_rolling_backtest_uses_fundamental_columns_in_entry():
    idx = pd.bdate_range("2024-01-01", periods=50)
    aaa = make_bars(n=50, start="2024-01-01", open_base=100.0)
    aaa.index = idx
    aaa["volume"] = 100_000.0
    spy = make_bars(n=50, start="2024-01-01", open_base=400.0)
    spy.index = idx
    fundamental_frame = pd.DataFrame(
        {"roe_ttm": [20.0]},
        index=pd.DatetimeIndex([pd.Timestamp("2024-01-22")]),
    )

    result = run_rolling_backtest(
        _cfg(fundamentals_provider="fmp", fundamental_fields=("roe_ttm",)),
        StubPriceFetcher({"AAA": aaa, "SPY": spy}),
        start_date=date(2024, 1, 2),
        end_date=date(2024, 2, 29),
        fundamental_fetcher=_StubFundamentalFetcher(fundamental_frame),
    )

    assert not result.selection.empty
    assert result.selection["signal_date"].min() >= date(2024, 1, 22)


def test_rolling_backtest_missing_fundamentals_does_not_break_price_only_entry():
    fetcher = StubPriceFetcher(
        {
            "AAA": make_bars(n=40, start="2024-01-01", open_base=100.0),
            "SPY": make_bars(n=40, start="2024-01-01", open_base=400.0),
        }
    )
    result = run_rolling_backtest(
        _cfg(entry_expr="close > 0", fundamentals_provider="fmp"),
        fetcher,
        start_date=date(2024, 1, 2),
        end_date=date(2024, 2, 20),
        fundamental_fetcher=_StubFundamentalFetcher(),
    )

    assert isinstance(result.trades, list)


def test_fmp_provider_accepts_india_market(monkeypatch):
    from screener.backtester.workflow import resolve_backtest_run

    monkeypatch.setattr(fundamentals, "load_env_file", lambda: None)
    monkeypatch.setenv("FMP_API_KEY", "x")
    run = resolve_backtest_run(
        _rolling_request(market="india", fundamentals_provider="fmp")
    )

    assert run.config.fundamentals_provider == "fmp"
    assert isinstance(run.fundamental_fetcher, fundamentals.FMPFundamentalFetcher)
    assert run.fundamental_fetcher.market == "india"


def _record_fetch_sessions(monkeypatch, fetcher, tickers):
    seen: list[requests.Session] = []
    lock = threading.Lock()

    def fake_sections(symbol, *, api_key, session, limit, fields):
        with lock:
            seen.append(session)
        return {"income": []}

    monkeypatch.setattr(fundamentals, "_fetch_fmp_sections", fake_sections)
    monkeypatch.setattr(
        fundamentals._FMP_PROVIDER,
        "fetch",
        lambda key, loader, **kwargs: loader(),
    )
    fetcher.fetch(tickers, date(2024, 1, 1), date(2024, 12, 31))
    return seen


def test_fetch_reuses_one_session_per_worker_thread(monkeypatch):
    monkeypatch.setattr(fundamentals, "load_env_file", lambda: None)
    fetcher = fundamentals.FMPFundamentalFetcher(api_key="x", max_workers=2)
    tickers = [f"T{i}" for i in range(12)]

    seen = _record_fetch_sessions(monkeypatch, fetcher, tickers)

    assert len(seen) == len(tickers)
    assert 0 < len({id(session) for session in seen}) <= fetcher.max_workers


def test_fetch_routes_every_call_through_an_injected_session(monkeypatch):
    monkeypatch.setattr(fundamentals, "load_env_file", lambda: None)
    injected = requests.Session()
    fetcher = fundamentals.FMPFundamentalFetcher(api_key="x", session=injected)

    seen = _record_fetch_sessions(monkeypatch, fetcher, ["AAA", "BBB", "CCC"])

    assert seen and all(session is injected for session in seen)


def test_fetch_closes_the_sessions_it_pooled(monkeypatch):
    monkeypatch.setattr(fundamentals, "load_env_file", lambda: None)
    fetcher = fundamentals.FMPFundamentalFetcher(api_key="x", max_workers=2)
    closed: list[object] = []
    real_close = requests.Session.close
    monkeypatch.setattr(
        requests.Session,
        "close",
        lambda self: (closed.append(self), real_close(self))[1],
    )

    seen = _record_fetch_sessions(monkeypatch, fetcher, ["AAA", "BBB", "CCC", "DDD"])

    assert {id(session) for session in seen} <= {id(session) for session in closed}


def test_fetcher_survives_a_process_boundary(monkeypatch):
    monkeypatch.setattr(fundamentals, "load_env_file", lambda: None)
    fetcher = fundamentals.FMPFundamentalFetcher(api_key="x", max_workers=4)

    revived = pickle.loads(pickle.dumps(fetcher))

    assert revived.market == fetcher.market
    assert revived.max_workers == fetcher.max_workers
    assert copy.deepcopy(fetcher).fields == fetcher.fields


def test_normalize_survives_a_row_whose_date_pandas_rejects(monkeypatch):
    payload = {
        "income": [
            {"date": "0000-00-00", "acceptedDate": "2024-05-15", "revenue": 100.0},
            {"date": "2024-03-31", "acceptedDate": "2024-05-15", "revenue": 100.0},
        ]
    }

    frame = fundamentals._normalize_fmp_payload(
        payload, fields=("revenue_growth_yoy",), lag_days=0
    )

    assert len(frame) == 1
    assert frame.index[0] == pd.Timestamp("2024-05-15")


def test_session_assigned_after_construction_is_routed_through(monkeypatch):
    monkeypatch.setattr(fundamentals, "load_env_file", lambda: None)
    fetcher = fundamentals.FMPFundamentalFetcher(api_key="x", max_workers=4)
    double = requests.Session()
    fetcher.session = double

    seen = _record_fetch_sessions(monkeypatch, fetcher, ["AAA", "BBB", "CCC"])

    assert seen and all(session is double for session in seen)


def test_injected_session_pool_is_sized_for_the_fan_out(monkeypatch):
    monkeypatch.setattr(fundamentals, "load_env_file", lambda: None)
    injected = requests.Session()

    fundamentals.FMPFundamentalFetcher(api_key="x", session=injected, max_workers=16)

    adapter = injected.get_adapter("https://financialmodelingprep.com")
    assert adapter._pool_connections == 16
    assert adapter._pool_maxsize == 16


def test_no_session_is_allocated_when_the_pool_serves_the_fan_out(monkeypatch):
    monkeypatch.setattr(fundamentals, "load_env_file", lambda: None)
    fetcher = fundamentals.FMPFundamentalFetcher(api_key="x", max_workers=4)

    assert fetcher._session is None

    _record_fetch_sessions(monkeypatch, fetcher, ["AAA", "BBB", "CCC"])

    assert fetcher._session is None


def test_a_failed_ticker_is_logged_and_returns_a_dated_empty_frame(monkeypatch, caplog):
    monkeypatch.setattr(fundamentals, "load_env_file", lambda: None)
    fetcher = fundamentals.FMPFundamentalFetcher(api_key="x", max_workers=2)

    def boom(symbol, *, api_key, session, limit, fields):
        raise RuntimeError("upstream is down")

    monkeypatch.setattr(fundamentals, "_fetch_fmp_sections", boom)
    monkeypatch.setattr(
        fundamentals._FMP_PROVIDER,
        "fetch",
        lambda key, loader, **kwargs: loader(),
    )

    with caplog.at_level("WARNING", logger=fundamentals.LOG.name):
        out = fetcher.fetch(["AAA", "BBB"], date(2024, 1, 1), date(2024, 12, 31))

    assert set(out) == {"AAA", "BBB"}
    for frame in out.values():
        assert frame.empty
        assert isinstance(frame.index, pd.DatetimeIndex)
    assert "AAA" in caplog.text and "BBB" in caplog.text


def test_openscreener_provider_rejects_non_india_market():
    res = CliRunner().invoke(
        cli,
        [
            "backtest-rolling",
            "-m",
            "us",
            "--tickers",
            "AAPL",
            "--entry",
            "close > 0",
            "--fundamentals-provider",
            "openscreener",
        ],
        obj=StubPriceFetcher({}),
    )

    assert res.exit_code != 0
    assert "supports only -m india" in res.output


def test_referenced_fundamental_fields_detects_known_fields():
    from screener.backtester.fundamentals import referenced_fundamental_fields

    assert referenced_fundamental_fields("revenue_up_3q > 0 and close > 0", None) == {
        "revenue_up_3q"
    }
    assert referenced_fundamental_fields("ema(close, 150) > ema(close, 200)", None) == (
        set()
    )
    assert referenced_fundamental_fields("close > 0", "pe_ttm > 30") == {"pe_ttm"}


def _rolling_request(**overrides):
    from screener.backtester.workflow import BacktestRequest

    values = dict(
        mode="rolling",
        context_obj=StubPriceFetcher({}),
        market="us",
        hold=20,
        top=10,
        entry_expr="close > 0",
        exit_expr=None,
        strategy_name=None,
        stop_loss=None,
        take_profit=None,
        trailing_stop=None,
        slippage_bps=0.0,
        commission_bps=0.0,
        cost_model="flat",
        initial_capital=100_000.0,
        benchmark=None,
        tickers="AAPL",
        universe_file=None,
        max_universe=0,
        min_price=None,
        min_avg_dollar_volume=None,
        adv_window=20,
        slippage_model="fixed",
        half_spread_bps=0.0,
        vol_impact_k=0.1,
        no_gap_fills=False,
        entry_order="moo",
        entry_limit_bps=None,
        partial_exit_args=(),
        price_adjustment="full",
        interval="1d",
        output_csv=False,
        report_path=None,
        open_report=False,
        sizing_rule="equal_slot",
        compounding=True,
        sizing_risk_pct=0.01,
        sizing_position_pct=0.1,
        sizing_atr_window=14,
        sizing_atr_multiple=2.0,
        sizing_vol_window=20,
        intraday_only=False,
    )
    values.update(overrides)
    return BacktestRequest(**values)


def test_rolling_auto_enables_fundamentals_for_fundamental_expr(monkeypatch):
    from screener.backtester.workflow import resolve_backtest_run

    monkeypatch.setattr(fundamentals, "load_env_file", lambda: None)
    monkeypatch.setenv("FMP_API_KEY", "x")
    run = resolve_backtest_run(
        _rolling_request(strategy_name="ema150_200_revenue_up_3q", entry_expr=None)
    )

    assert run.config.fundamentals_provider == "fmp"
    assert isinstance(run.fundamental_fetcher, fundamentals.FMPFundamentalFetcher)


def test_rolling_does_not_enable_fundamentals_for_price_only_expr():
    from screener.backtester.workflow import resolve_backtest_run

    run = resolve_backtest_run(
        _rolling_request(entry_expr="ema(close, 150) > ema(close, 200)")
    )

    assert run.config.fundamentals_provider is None
    assert run.fundamental_fetcher is None


def test_rolling_unions_referenced_field_into_explicit_field_list(monkeypatch):
    from screener.backtester.workflow import resolve_backtest_run

    monkeypatch.setattr(fundamentals, "load_env_file", lambda: None)
    monkeypatch.setenv("FMP_API_KEY", "x")
    run = resolve_backtest_run(
        _rolling_request(
            entry_expr="revenue_up_3q > 0",
            fundamental_field_args=("roe_ttm",),
        )
    )

    assert run.config.fundamentals_provider == "fmp"
    assert set(run.config.fundamental_fields) == {"roe_ttm", "revenue_up_3q"}


class _RaisingProvider:
    def fetch(self, *args, **kwargs):
        raise RuntimeError("provider boom")


class _FakeResponse:
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self._payload


class _FakeSession:
    def __init__(self, payload):
        self._payload = payload

    def get(self, url, *, headers, timeout):
        return _FakeResponse(self._payload)


def test_num_handles_unparseable_and_nan():
    from screener.financials import to_number as _num

    assert _num("not-a-number") is None
    assert _num(float("nan")) is None
    assert _num("N/A") is None
    assert _num(None) is None
    assert _num("1,234.5%") == 1234.5


def test_increased_last_n_quarters_none_when_value_missing():
    rows = [{"revenue": 100.0}, {"revenue": None}, {"revenue": 90.0}]
    assert fundamentals._increased_last_n_quarters(rows, 0, "revenue", 3) is None


def test_increased_last_n_revenues_none_when_value_missing():
    rows = [{"sales": 100.0}, {"sales": None}, {"sales": 90.0}]
    assert fundamentals._increased_last_n_revenues(rows, 0, 3) is None


def test_effective_date_none_when_unparseable():
    assert fundamentals._effective_date({"date": "not-a-date"}, 1) is None
    assert fundamentals._effective_date({}, 1) is None


def test_effective_date_ignores_period_end_without_filing_timestamp():
    assert fundamentals._effective_date({"date": "2024-03-31"}, lag_days=1) is None


def test_effective_date_accepts_filing_date_spelling():
    assert fundamentals._effective_date(
        {"filingDate": "2024-05-10"}, lag_days=1
    ) == pd.Timestamp("2024-05-11")
    assert fundamentals._effective_date(
        {"fillingDate": "2024-05-10"}, lag_days=1
    ) == pd.Timestamp("2024-05-11")
    assert fundamentals._effective_date(
        {"acceptedDate": "2024-05-10 16:30:00"}, lag_days=0
    ) == pd.Timestamp("2024-05-11")


def test_intraday_filing_is_not_visible_on_its_own_close_at_zero_lag():
    assert fundamentals._effective_date(
        {"acceptedDate": "2024-05-10 16:30:00"}, lag_days=0
    ) == pd.Timestamp("2024-05-11")
    assert fundamentals._effective_date(
        {"acceptedDate": "2024-05-10T20:30:00+00:00"}, lag_days=0
    ) == pd.Timestamp("2024-05-11")
    assert fundamentals._effective_date(
        {"filingDate": "2024-05-10"}, lag_days=0
    ) == pd.Timestamp("2024-05-10")
    assert fundamentals._effective_date(
        {"acceptedDate": "2024-05-10 16:30:00"}, lag_days=1
    ) == pd.Timestamp("2024-05-11")


def test_normalize_fmp_excludes_period_end_only_rows_and_warns(caplog):
    payload = {
        "income": [
            {"date": "2024-03-31", "revenue": 100.0},
            {
                "date": "2024-06-30",
                "acceptedDate": "2024-08-01",
                "revenue": 110.0,
            },
            {
                "date": "2024-09-30",
                "filingDate": "2024-11-02",
                "revenue": 120.0,
            },
        ]
    }
    with caplog.at_level("WARNING", logger=fundamentals.LOG.name):
        frame = fundamentals._normalize_fmp_payload(
            payload, fields=("revenue_growth_yoy",), lag_days=0
        )
    assert list(frame.index) == [
        pd.Timestamp("2024-08-01"),
        pd.Timestamp("2024-11-02"),
    ]
    assert "Excluded 1 FMP fundamental row" in caplog.text
    assert "period-end date alone" in caplog.text


def test_openscreener_fetcher_warns_estimated_publication_provenance(
    monkeypatch, fake_provider, caplog
):
    monkeypatch.setattr(fundamentals, "_OPENSCREENER_PROVIDER", fake_provider())
    monkeypatch.setattr(
        fundamentals,
        "_fetch_openscreener_quarterly",
        lambda symbol: {
            "quarterly_results": [
                {"date": "Dec 2024", "sales": 130.0},
                {"date": "Sep 2024", "sales": 120.0},
                {"date": "Jun 2024", "sales": 100.0},
            ]
        },
    )
    fetcher = fundamentals.OpenScreenerFundamentalFetcher(
        fields=("revenue_up_3q",), lag_days=60
    )
    with caplog.at_level("WARNING", logger=fundamentals.LOG.name):
        out = fetcher.fetch(["RELIANCE.NS"], date(2024, 1, 1), date(2025, 12, 31))
    assert not out["RELIANCE.NS"].empty
    assert "estimated as period-end" in caplog.text
    assert fundamentals.EFFECTIVE_DATE_KIND_ESTIMATED_PERIOD_END_LAG in caplog.text


def test_merge_fundamentals_records_estimated_effective_date_kind():
    from screener.factors.fundamentals import (
        EFFECTIVE_DATE_KIND_ESTIMATED_PERIOD_END_LAG,
        fundamental_provenance,
    )

    bars = make_bars(start="2024-02-01", n=8)
    fundamentals_frame = pd.DataFrame(
        {"revenue_up_3q": [1.0]},
        index=pd.DatetimeIndex([pd.Timestamp("2024-02-06")]),
    )
    merged = fundamentals.merge_fundamentals_into_bars(
        {"AAA": bars},
        {"AAA": fundamentals_frame},
        {"AAA": "AAA"},
        filing_lag_days=60,
        effective_date_kind=EFFECTIVE_DATE_KIND_ESTIMATED_PERIOD_END_LAG,
    )["AAA"]
    stamp = fundamental_provenance(merged)
    assert stamp is not None
    assert stamp.effective_date_kind == EFFECTIVE_DATE_KIND_ESTIMATED_PERIOD_END_LAG
    assert stamp.filing_lag_days == 60


@pytest.mark.parametrize(
    "raw",
    [
        "2026-06-30",
        "2026-06-30 00:00:00",
        "2026-06-30 17:30:12",
        "2026-06-30T17:30:12",
        "2026-06-30T17:30:12+05:30",
        "2026-01-01",
        "1999-12-31 23:59:59",
        "not-a-date",
        "Q2 2026",
        "2026-W27",
        "2026-W27-1",
        "2026-181",
    ],
)
def test_filing_timestamp_matches_the_pandas_parse_it_replaced(raw):
    parsed = pd.to_datetime(raw, errors="coerce")
    expected = None if pd.isna(parsed) else parsed.tz_localize(None).normalize()
    assert fundamentals._filing_timestamp(raw) == expected


def test_filing_timestamp_falls_back_for_non_string_input():
    stamp = pd.Timestamp("2026-06-30 08:15:00")
    assert fundamentals._filing_timestamp(stamp) == pd.Timestamp("2026-06-30")
    assert fundamentals._filing_timestamp(None) is None


def test_parse_india_period_end_handles_empty_iso_and_garbage():
    assert fundamentals._parse_india_period_end("") is None
    assert fundamentals._parse_india_period_end(None) is None

    iso = fundamentals._parse_india_period_end("2024-03-31")
    assert iso == pd.Timestamp("2024-03-31")

    assert fundamentals._parse_india_period_end("nonsense-label") is None


def test_fmp_get_returns_parsed_json():
    out = fundamentals._fmp_get(
        _FakeSession({"symbol": "AAPL", "revenue": 1}),
        "income-statement/AAPL",
        {"period": "quarter", "limit": 120},
        "test-key",
    )
    assert out == {"symbol": "AAPL", "revenue": 1}


def test_fmp_fetcher_requires_api_key(monkeypatch):
    monkeypatch.setattr(fundamentals, "load_env_file", lambda: None)
    monkeypatch.delenv("FMP_API_KEY", raising=False)
    with pytest.raises(ValueError):
        fundamentals.FMPFundamentalFetcher()


def test_fmp_fetcher_init_normalizes_config():
    fetcher = fundamentals.FMPFundamentalFetcher(
        api_key="x",
        fields=["roe_ttm", "roe_ttm", "pe_ttm"],
        lag_days=-1,
        limit=0,
        max_workers=0,
    )
    assert fetcher.api_key == "x"
    assert fetcher.fields == ("roe_ttm", "pe_ttm")
    assert fetcher.lag_days == 0
    assert fetcher.limit == 1
    assert fetcher.max_workers == 1
    assert fetcher.refresh is False


def test_fundamental_fetchers_declare_supported_markets():
    assert fundamentals.FMPFundamentalFetcher.markets == frozenset({"us", "india"})
    assert fundamentals.OpenScreenerFundamentalFetcher.markets == frozenset({"india"})
    assert fundamentals.YFinanceFundamentalFetcher.markets == frozenset({"india"})


def test_fmp_fetcher_keeps_india_suffix_but_strips_us(monkeypatch):
    captured_keys: list[tuple] = []

    def fake_provider_fetch(key, _fetch_payload, **_kwargs):
        captured_keys.append(key)
        return {}

    monkeypatch.setattr(fundamentals._FMP_PROVIDER, "fetch", fake_provider_fetch)
    india_fetcher = fundamentals.FMPFundamentalFetcher(
        api_key="test", market="india", max_workers=1
    )
    india_fetcher.fetch(["RELIANCE.NS"], date(2020, 1, 1), date(2024, 1, 1))
    assert captured_keys[-1][:2] == ("india", "RELIANCE.NS")

    us_fetcher = fundamentals.FMPFundamentalFetcher(api_key="test", max_workers=1)
    us_fetcher.fetch(["AAPL.NASDAQ"], date(2020, 1, 1), date(2024, 1, 1))
    assert captured_keys[-1][:2] == ("us", "AAPL")

    with pytest.raises(ValueError, match="US and India"):
        fundamentals.FMPFundamentalFetcher(api_key="test", market="japan")


def test_fmp_fetcher_fetch_single_ticker(monkeypatch, fake_provider):
    monkeypatch.setattr(fundamentals, "_FMP_PROVIDER", fake_provider())
    monkeypatch.setattr(
        fundamentals, "_fetch_fmp_sections", lambda symbol, **k: _sample_payload()
    )
    fetcher = fundamentals.FMPFundamentalFetcher(api_key="x", max_workers=1)

    out = fetcher.fetch(["AAA"], date(2024, 1, 1), date(2024, 12, 31))

    assert "AAA" in out
    assert pd.Timestamp("2024-02-06") in out["AAA"].index


def test_fmp_fetcher_fetch_threaded(monkeypatch, fake_provider):
    monkeypatch.setattr(fundamentals, "_FMP_PROVIDER", fake_provider())
    monkeypatch.setattr(
        fundamentals, "_fetch_fmp_sections", lambda symbol, **k: _sample_payload()
    )
    fetcher = fundamentals.FMPFundamentalFetcher(api_key="x", max_workers=4)

    out = fetcher.fetch(["AAA", "BBB"], date(2024, 1, 1), date(2024, 12, 31))

    assert set(out) == {"AAA", "BBB"}
    assert not out["AAA"].empty


def test_fmp_fetcher_fetch_threaded_handles_provider_failures(monkeypatch):
    monkeypatch.setattr(fundamentals, "_FMP_PROVIDER", _RaisingProvider())
    fetcher = fundamentals.FMPFundamentalFetcher(api_key="x", max_workers=4)

    out = fetcher.fetch(["AAA", "BBB"], date(2024, 1, 1), date(2024, 12, 31))

    assert set(out) == {"AAA", "BBB"}
    assert out["AAA"].empty
    assert out["BBB"].empty


def test_fundamental_fetcher_protocol_has_no_market_argument():
    assert "market" not in fundamentals.FundamentalFetcher.fetch.__annotations__


def test_openscreener_fetcher_fetch_threaded(monkeypatch, fake_provider):
    monkeypatch.setattr(fundamentals, "_OPENSCREENER_PROVIDER", fake_provider())
    monkeypatch.setattr(
        fundamentals, "_YFINANCE_FUNDAMENTALS_PROVIDER", fake_provider()
    )
    monkeypatch.setattr(
        fundamentals,
        "_fetch_openscreener_quarterly",
        lambda symbol: {
            "quarterly_results": [
                {"date": "Dec 2024", "sales": 130.0},
                {"date": "Sep 2024", "sales": 120.0},
                {"date": "Jun 2024", "sales": 100.0},
            ]
        },
    )
    fetcher = fundamentals.OpenScreenerFundamentalFetcher(max_workers=4)

    out = fetcher.fetch(["RELIANCE.NS", "TCS.NS"], date(2024, 1, 1), date(2025, 12, 31))

    assert set(out) == {"RELIANCE.NS", "TCS.NS"}
    assert pd.Timestamp("2025-03-01") in out["RELIANCE.NS"].index


def test_openscreener_fetcher_fetch_threaded_handles_failures(monkeypatch):
    monkeypatch.setattr(fundamentals, "_OPENSCREENER_PROVIDER", _RaisingProvider())
    monkeypatch.setattr(
        fundamentals, "_YFINANCE_FUNDAMENTALS_PROVIDER", _RaisingProvider()
    )
    fetcher = fundamentals.OpenScreenerFundamentalFetcher(max_workers=4)

    out = fetcher.fetch(["RELIANCE.NS", "TCS.NS"], date(2024, 1, 1), date(2025, 12, 31))

    assert set(out) == {"RELIANCE.NS", "TCS.NS"}
    assert out["RELIANCE.NS"].empty
    assert out["TCS.NS"].empty


def test_build_fundamental_fetcher_resolves_providers(monkeypatch):
    monkeypatch.setattr(fundamentals, "load_env_file", lambda: None)
    monkeypatch.setenv("FMP_API_KEY", "x")

    assert fundamentals.build_fundamental_fetcher(None, market="us") is None
    assert fundamentals.build_fundamental_fetcher("   ", market="us") is None

    assert isinstance(
        fundamentals.build_fundamental_fetcher("fmp", market="us"),
        fundamentals.FMPFundamentalFetcher,
    )
    assert isinstance(
        fundamentals.build_fundamental_fetcher("FMP", market="us"),
        fundamentals.FMPFundamentalFetcher,
    )
    india_fmp = fundamentals.build_fundamental_fetcher("fmp", market="india")
    assert isinstance(india_fmp, fundamentals.FMPFundamentalFetcher)
    assert india_fmp.market == "india"
    assert isinstance(
        fundamentals.build_fundamental_fetcher("openscreener", market="india"),
        fundamentals.OpenScreenerFundamentalFetcher,
    )
    assert isinstance(
        fundamentals.build_fundamental_fetcher("open-screener", market="india"),
        fundamentals.OpenScreenerFundamentalFetcher,
    )

    assert isinstance(
        fundamentals.build_fundamental_fetcher("yfinance", market="india"),
        fundamentals.YFinanceFundamentalFetcher,
    )
    with pytest.raises(ValueError):
        fundamentals.build_fundamental_fetcher("garbage", market="us")


def test_merge_fundamentals_skips_empty_or_none_bars():
    out = fundamentals.merge_fundamentals_into_bars(
        {"AAA": pd.DataFrame(), "BBB": None},
        {},
        {},
        filing_lag_days=0,
        effective_date_kind=fundamentals.EFFECTIVE_DATE_KIND_FILING_TIMESTAMP,
    )
    assert out["AAA"].empty
    assert out["BBB"] is None


def test_invalid_accepted_date_uses_valid_filing_date_without_period_fallback():
    row = {"acceptedDate": "invalid", "filingDate": "2024-05-10", "date": "2024-03-31"}
    assert fundamentals._effective_date(row, 1) == pd.Timestamp("2024-05-11")


def test_fmp_prefers_ttm_ratios_over_single_quarter_fields():
    payload = {
        "ratios": [
            {
                "date": "2024-03-31",
                "acceptedDate": "2024-05-05",
                "priceEarningsRatio": 30.0,
                "priceEarningsRatioTTM": 12.0,
                "returnOnEquity": 0.05,
                "returnOnEquityTTM": 0.22,
                "priceToBookRatio": 5.0,
                "priceToBookRatioTTM": 2.5,
            }
        ],
        "key_metrics": [
            {
                "date": "2024-03-31",
                "acceptedDate": "2024-05-05",
                "peRatio": 30.0,
                "pbRatio": 5.0,
            }
        ],
    }
    frame = fundamentals._normalize_fmp_payload(
        payload,
        fields=("pe_ttm", "pb_ttm", "roe_ttm"),
        lag_days=1,
    )
    row = frame.loc[pd.Timestamp("2024-05-06")]
    assert row["pe_ttm"] == pytest.approx(12.0)
    assert row["pb_ttm"] == pytest.approx(2.5)
    assert row["roe_ttm"] == pytest.approx(22.0)


def test_fmp_reconstructs_ttm_statements_and_recomputes_daily_valuations():
    payload = {
        "income": [
            {
                "date": "2024-03-31",
                "acceptedDate": "2024-05-02",
                "revenue": 400.0,
                "netIncome": 40.0,
                "epsdiluted": 2.0,
                "weightedAverageShsOutDil": 20.0,
            },
            {
                "date": "2023-12-31",
                "acceptedDate": "2024-05-06",
                "revenue": 350.0,
                "netIncome": 30.0,
                "epsdiluted": 1.5,
                "weightedAverageShsOutDil": 20.0,
            },
            {
                "date": "2023-09-30",
                "acceptedDate": "2023-11-02",
                "revenue": 300.0,
                "netIncome": 20.0,
                "epsdiluted": 1.0,
                "weightedAverageShsOutDil": 20.0,
            },
            {
                "date": "2023-06-30",
                "acceptedDate": "2023-08-02",
                "revenue": 250.0,
                "netIncome": 10.0,
                "epsdiluted": 0.5,
                "weightedAverageShsOutDil": 20.0,
            },
        ],
        "balance": [
            {
                "date": "2024-03-31",
                "acceptedDate": "2024-05-04",
                "totalStockholdersEquity": 500.0,
            }
        ],
        "ratios": [
            {
                "date": "2024-03-31",
                "acceptedDate": "2024-05-02",
                "priceEarningsRatio": 99.0,
                "priceToBookRatio": 99.0,
                "returnOnEquity": 0.08,
            }
        ],
        "enterprise_values": [
            {
                "date": "2024-03-31",
                "acceptedDate": "2024-05-02",
                "marketCapitalization": 999.0,
            }
        ],
    }

    frame = fundamentals._normalize_fmp_payload(
        payload,
        fields=("pe_ttm", "pb_ttm", "roe_ttm", "market_cap"),
        lag_days=1,
    )

    assert pd.isna(frame.loc[pd.Timestamp("2024-05-03"), "eps_ttm"])
    assert frame.loc[pd.Timestamp("2024-05-07"), "eps_ttm"] == pytest.approx(5.0)
    assert frame.loc[pd.Timestamp("2024-05-07"), "net_income_ttm"] == pytest.approx(
        100.0
    )
    assert frame.loc[pd.Timestamp("2024-05-07"), "roe_ttm"] == pytest.approx(20.0)
    assert frame.loc[
        pd.Timestamp("2024-05-05"), "book_value_per_share"
    ] == pytest.approx(25.0)
    assert frame.loc[pd.Timestamp("2024-05-03"), "diluted_shares"] == pytest.approx(
        20.0
    )

    idx = pd.bdate_range("2024-05-01", "2024-05-10")
    closes = [100.0 + 10.0 * i for i in range(len(idx))]
    bars = pd.DataFrame(
        {
            "open": closes,
            "high": closes,
            "low": closes,
            "close": closes,
            "volume": [1000.0] * len(idx),
        },
        index=idx,
    )
    merged = fundamentals.merge_fundamentals_into_bars(
        {"AAA": bars},
        {"AAA": frame},
        {"AAA": "AAA"},
        filing_lag_days=1,
        effective_date_kind=fundamentals.EFFECTIVE_DATE_KIND_FILING_TIMESTAMP,
    )["AAA"]

    assert pd.isna(merged.loc[pd.Timestamp("2024-05-02"), "pe_ttm"])
    assert pd.isna(merged.loc[pd.Timestamp("2024-05-03"), "pe_ttm"])
    day_a = pd.Timestamp("2024-05-07")
    day_b = pd.Timestamp("2024-05-09")
    assert merged.loc[day_a, "pe_ttm"] == pytest.approx(bars.loc[day_a, "close"] / 5.0)
    assert merged.loc[day_b, "pe_ttm"] == pytest.approx(bars.loc[day_b, "close"] / 5.0)
    assert merged.loc[day_a, "pb_ttm"] == pytest.approx(bars.loc[day_a, "close"] / 25.0)
    assert merged.loc[day_b, "pb_ttm"] == pytest.approx(bars.loc[day_b, "close"] / 25.0)
    assert merged.loc[day_a, "market_cap"] == pytest.approx(
        bars.loc[day_a, "close"] * 20.0
    )
    assert merged.loc[day_b, "market_cap"] == pytest.approx(
        bars.loc[day_b, "close"] * 20.0
    )


@pytest.mark.parametrize(
    ("current_date", "prior_year_date"),
    [
        ("2024-09-28", "2023-09-30"),
        ("2024-10-05", "2023-09-30"),
    ],
)
def test_fmp_yoy_growth_matches_52_and_53_week_fiscal_calendars(
    current_date: str, prior_year_date: str
):
    payload = {
        "income": [
            {
                "date": current_date,
                "acceptedDate": "2024-11-01",
                "revenue": 125.0,
                "eps": 1.5,
            },
            {
                "date": "2024-06-29",
                "acceptedDate": "2024-08-01",
                "revenue": 115.0,
                "eps": 1.3,
            },
            {
                "date": "2024-03-30",
                "acceptedDate": "2024-05-01",
                "revenue": 110.0,
                "eps": 1.2,
            },
            {
                "date": "2023-12-30",
                "acceptedDate": "2024-02-01",
                "revenue": 105.0,
                "eps": 1.1,
            },
            {
                "date": prior_year_date,
                "acceptedDate": "2023-11-01",
                "revenue": 100.0,
                "eps": 1.0,
            },
        ]
    }
    frame = fundamentals._normalize_fmp_payload(
        payload,
        fields=("revenue_growth_yoy", "eps_growth_yoy"),
        lag_days=1,
    )
    row = frame.loc[pd.Timestamp("2024-11-02")]
    assert row["revenue_growth_yoy"] == pytest.approx(25.0)
    assert row["eps_growth_yoy"] == pytest.approx(50.0)


def test_merge_fundamentals_daily_valuation_uses_raw_close_and_masks_nonpositive_eps():
    idx = pd.bdate_range("2024-05-01", periods=5)
    bars = pd.DataFrame(
        {
            "open": [90.0, 90.0, 99.0, 99.0, 99.0],
            "high": [90.0, 90.0, 99.0, 99.0, 99.0],
            "low": [90.0, 90.0, 99.0, 99.0, 99.0],
            "close": [90.0, 90.0, 99.0, 99.0, 99.0],
            "raw_close": [100.0, 100.0, 110.0, 110.0, 110.0],
            "volume": [1000.0] * 5,
        },
        index=idx,
    )
    f_frame = pd.DataFrame(
        {
            "pe_ttm": [99.0, 88.0],
            "eps_ttm": [5.0, -2.0],
            "book_value_per_share": [25.0, 25.0],
            "diluted_shares": [10.0, 10.0],
        },
        index=pd.DatetimeIndex([idx[1], idx[3]]),
    )
    merged = fundamentals.merge_fundamentals_into_bars(
        {"AAA": bars},
        {"AAA": f_frame},
        {"AAA": "AAA"},
        filing_lag_days=1,
        effective_date_kind=fundamentals.EFFECTIVE_DATE_KIND_FILING_TIMESTAMP,
    )["AAA"]

    assert pd.isna(merged.loc[idx[0], "pe_ttm"])
    assert merged.loc[idx[1], "pe_ttm"] == pytest.approx(20.0)
    assert merged.loc[idx[2], "pe_ttm"] == pytest.approx(22.0)
    assert pd.isna(merged.loc[idx[3], "pe_ttm"])
    assert merged.loc[idx[2], "pb_ttm"] == pytest.approx(110.0 / 25.0)
    assert merged.loc[idx[2], "market_cap"] == pytest.approx(1100.0)


def test_merge_fundamentals_daily_valuation_uses_dollar_volume_over_volume_without_splits():
    idx = pd.bdate_range("2024-05-01", periods=3)
    bars = pd.DataFrame(
        {
            "open": [80.0, 80.0, 80.0],
            "high": [80.0, 80.0, 80.0],
            "low": [80.0, 80.0, 80.0],
            "close": [80.0, 80.0, 80.0],
            "volume": [1000.0, 1000.0, 1000.0],
            "dollar_volume": [100_000.0, 100_000.0, 100_000.0],
        },
        index=idx,
    )
    f_frame = pd.DataFrame(
        {"eps_ttm": [5.0], "book_value_per_share": [20.0], "diluted_shares": [10.0]},
        index=pd.DatetimeIndex([idx[0]]),
    )
    merged = fundamentals.merge_fundamentals_into_bars(
        {"AAA": bars},
        {"AAA": f_frame},
        {"AAA": "AAA"},
        filing_lag_days=1,
        effective_date_kind=fundamentals.EFFECTIVE_DATE_KIND_FILING_TIMESTAMP,
    )["AAA"]
    assert merged.loc[idx[1], "pe_ttm"] == pytest.approx(20.0)
    assert merged.loc[idx[1], "pb_ttm"] == pytest.approx(5.0)
    assert merged.loc[idx[1], "market_cap"] == pytest.approx(1000.0)


def test_fundamental_valuation_price_does_not_double_split_or_drop_zero_volume_raw_close():
    from screener.backtester.price_frames import (
        apply_full_price_adjustment,
        normalize_price_frame,
    )

    idx = pd.bdate_range("2024-05-01", periods=3)
    yahoo = pd.DataFrame(
        {
            "Open": [50.0, 50.0, 50.0],
            "High": [50.0, 50.0, 50.0],
            "Low": [50.0, 50.0, 50.0],
            "Close": [50.0, 50.0, 50.0],
            "Adj Close": [40.0, 40.0, 40.0],
            "Volume": [1000.0, 0.0, 1000.0],
            "Stock Splits": [0.0, 2.0, 0.0],
        },
        index=idx,
    )
    bars = apply_full_price_adjustment(normalize_price_frame(yahoo))
    no_dv = bars.drop(columns=["dollar_volume"])
    f_frame = pd.DataFrame({"eps_ttm": [5.0]}, index=pd.DatetimeIndex([idx[0]]))

    merged_no_dv = fundamentals.merge_fundamentals_into_bars(
        {"AAA": no_dv},
        {"AAA": f_frame},
        {"AAA": "AAA"},
        filing_lag_days=1,
        effective_date_kind=fundamentals.EFFECTIVE_DATE_KIND_FILING_TIMESTAMP,
    )["AAA"]
    assert merged_no_dv.loc[idx[0], "pe_ttm"] == pytest.approx(10.0)
    assert merged_no_dv.loc[idx[2], "pe_ttm"] == pytest.approx(10.0)

    merged_zero_vol = fundamentals.merge_fundamentals_into_bars(
        {"AAA": bars},
        {"AAA": f_frame},
        {"AAA": "AAA"},
        filing_lag_days=1,
        effective_date_kind=fundamentals.EFFECTIVE_DATE_KIND_FILING_TIMESTAMP,
    )["AAA"]
    assert merged_zero_vol.loc[idx[1], "pe_ttm"] == pytest.approx(10.0)


def test_fmp_early_quarters_before_eps_ttm_do_not_fall_back_to_single_quarter_pe():
    payload = {
        "income": [
            {
                "date": "2024-09-30",
                "acceptedDate": "2024-11-01",
                "epsdiluted": 2.0,
                "netIncome": 200.0,
            },
            {
                "date": "2024-06-30",
                "acceptedDate": "2024-08-01",
                "epsdiluted": 2.0,
                "netIncome": 200.0,
            },
            {
                "date": "2024-03-31",
                "acceptedDate": "2024-05-01",
                "epsdiluted": 2.0,
                "netIncome": 200.0,
            },
            {
                "date": "2023-12-31",
                "acceptedDate": "2024-02-01",
                "epsdiluted": 2.0,
                "netIncome": 200.0,
            },
        ],
        "ratios": [
            {
                "date": "2023-12-31",
                "acceptedDate": "2024-02-01",
                "priceEarningsRatio": 80.0,
            },
            {
                "date": "2024-09-30",
                "acceptedDate": "2024-11-01",
                "priceEarningsRatio": 80.0,
            },
        ],
        "balance": [],
    }
    frame = fundamentals._normalize_fmp_payload(payload, fields=("pe_ttm",), lag_days=1)
    assert pd.isna(frame.loc[pd.Timestamp("2024-02-02"), "pe_ttm"])
    assert frame.loc[pd.Timestamp("2024-11-02"), "eps_ttm"] == pytest.approx(8.0)


def test_merge_fundamentals_after_apply_splits_only_adjustment_uses_split_adjusted_price():
    from screener.backtester.price_frames import (
        apply_splits_only_adjustment,
        normalize_price_frame,
    )

    idx = pd.to_datetime(["2024-05-06", "2024-05-07"])
    raw_df = pd.DataFrame(
        {
            "Open": [100.0, 50.0],
            "High": [102.0, 51.0],
            "Low": [98.0, 49.0],
            "Close": [100.0, 50.0],
            "Volume": [1000.0, 2000.0],
            "Stock Splits": [0.0, 2.0],
        },
        index=idx,
    )
    norm = normalize_price_frame(raw_df, source_adjustment="unadjusted")
    adjusted = apply_splits_only_adjustment({"AAA": norm})["AAA"]
    adjusted_no_dv = adjusted.drop(columns=["dollar_volume"], errors="ignore")

    events = pd.DataFrame(
        {"eps_ttm": [5.0], "pe_ttm": [float("nan")]},
        index=pd.to_datetime(["2024-05-06"]),
    )
    merged = fundamentals.merge_fundamentals_into_bars(
        {"AAA": adjusted_no_dv},
        {"AAA": events},
        {"AAA": "AAA"},
        filing_lag_days=1,
        effective_date_kind=fundamentals.EFFECTIVE_DATE_KIND_FILING_TIMESTAMP,
    )["AAA"]
    assert merged.loc[idx[0], "pe_ttm"] == pytest.approx(10.0)
    assert merged.loc[idx[1], "pe_ttm"] == pytest.approx(10.0)
