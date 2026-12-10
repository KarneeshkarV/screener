from __future__ import annotations

from datetime import date

import pandas as pd
import pytest

import screener.earnings_backtest.engine as engine_module
from screener.backtester.costs import net_round_trip_return
from screener.earnings_backtest.engine import run_earnings_backtest
from screener.earnings_backtest.metrics import compute_backtest_summary

IDX = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=60)


def _bars(idx: pd.DatetimeIndex) -> pd.DataFrame:
    close = [100.0 + i for i in range(len(idx))]
    return pd.DataFrame(
        {
            "open": close,
            "high": [c + 1.0 for c in close],
            "low": [c - 1.0 for c in close],
            "close": close,
            "volume": [10_000.0] * len(idx),
        },
        index=idx,
    )


def _events(event_date: date) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "ticker": "AAA",
                "earnings_date": event_date,
                "eps_estimate": 1.0,
                "reported_eps": 1.1,
                "surprise_pct": 10.0,
            }
        ]
    )


def _patch_single_event(monkeypatch, event_date: date | None = None) -> date:
    ed = event_date or IDX[30].date()
    data = {"AAA": _bars(IDX)}
    monkeypatch.setattr(
        engine_module, "collect_earnings_events", lambda *a, **kw: _events(ed)
    )
    monkeypatch.setattr(engine_module, "fetch_price_data", lambda *a, **kw: data)

    def fail_live_snapshot_fetch(*args, **kwargs):
        raise AssertionError("historical backtest must not fetch live snapshot signals")

    monkeypatch.setattr(
        engine_module, "fetch_analyst_sentiment", fail_live_snapshot_fetch
    )
    monkeypatch.setattr(engine_module, "fetch_iv_sentiment", fail_live_snapshot_fetch)
    return ed


def test_earnings_backtest_skips_current_snapshot_signals_for_historical_entries(
    monkeypatch,
) -> None:
    _patch_single_event(monkeypatch)

    trades = run_earnings_backtest(
        market="us",
        years=3,
        strategy="combined_score",
        days_before=1,
        min_score=0.0,
        tickers=["AAA"],
    )

    assert len(trades) == 1
    trade = trades[0]
    assert set(trade.details["scores"]) == {"price_momentum", "volume_surge"}
    assert trade.details["signals"]["analyst_sentiment"]["reason"] == (
        "current_snapshot_unavailable_for_historical_entry"
    )
    assert trade.details["signals"]["iv_sentiment"]["reason"] == (
        "current_snapshot_unavailable_for_historical_entry"
    )


def test_earnings_flat_cost_model_uses_per_fill_commission(monkeypatch) -> None:
    _patch_single_event(monkeypatch)

    trades = run_earnings_backtest(
        market="us",
        years=3,
        strategy="price_momentum",
        days_before=1,
        min_score=0.0,
        commission_bps=10.0,
        cost_model="flat",
        slippage_bps=0.0,
        tickers=["AAA"],
    )
    assert len(trades) == 1
    trade = trades[0]
    entry = trade.entry_price
    exit_ = trade.exit_price
    raw, net = net_round_trip_return(entry, exit_, 10.0)
    assert trade.details["raw_return_pct"] == pytest.approx(raw * 100, abs=1e-4)
    assert trade.return_pct == pytest.approx(net * 100, abs=1e-4)
    assert "commission" in trade.details["fees"]
    shares = engine_module.DEFAULT_POSITION_NOTIONAL / entry
    assert trade.details["fees"]["commission"] == pytest.approx(
        (entry * shares + exit_ * shares) * 0.001, abs=1e-6
    )


def test_earnings_india_cost_model_applies_more_cost_than_flat_zero(
    monkeypatch,
) -> None:
    _patch_single_event(monkeypatch)
    kwargs = dict(
        market="us",
        years=3,
        strategy="price_momentum",
        days_before=1,
        min_score=0.0,
        commission_bps=0.0,
        slippage_bps=0.0,
        tickers=["AAA"],
    )
    flat = run_earnings_backtest(**kwargs, cost_model="flat")
    india = run_earnings_backtest(**kwargs, cost_model="india")
    assert len(flat) == 1 and len(india) == 1
    assert india[0].return_pct < flat[0].return_pct
    assert india[0].details["raw_return_pct"] == pytest.approx(
        flat[0].details["raw_return_pct"]
    )
    assert "stt" in india[0].details["fees"]
    summary = compute_backtest_summary(india, strategy="price_momentum")
    assert float(summary["total_fees"]) > 0.0
    assert float(summary["fee_stt"]) > 0.0


def test_earnings_total_fees_count_only_taken_trades(monkeypatch) -> None:
    falling = _bars(IDX)
    falling["close"] = [200.0 - i for i in range(len(IDX))]
    data = {"UP": _bars(IDX), "DOWN": falling}
    events = pd.concat(
        [_events(IDX[30].date()).assign(ticker=ticker) for ticker in data],
        ignore_index=True,
    )
    monkeypatch.setattr(
        engine_module, "collect_earnings_events", lambda *a, **kw: events
    )
    monkeypatch.setattr(engine_module, "fetch_price_data", lambda *a, **kw: data)

    trades = run_earnings_backtest(
        market="us",
        strategy="price_momentum",
        min_score=0.55,
        commission_bps=10.0,
        slippage_bps=0.0,
        tickers=list(data),
    )

    assert [t.passed_filter for t in trades] == [True, False]
    summary = compute_backtest_summary(trades, strategy="price_momentum")
    assert float(summary["total_fees"]) == pytest.approx(
        sum(trades[0].details["fees"].values()), abs=1e-6
    )


def test_earnings_window_holds_signal_history_for_the_first_event(
    monkeypatch,
) -> None:
    full = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=400)
    first, second = full[200], full[300]
    holidays = full[full.get_loc(first) - 15 : full.get_loc(first) - 12]
    bars = _bars(full.drop(holidays))

    def fetch(tickers, start, end, **kwargs):
        return {t: bars.loc[str(start) : str(end)] for t in tickers}

    events = pd.concat(
        [_events(first.date()), _events(second.date())], ignore_index=True
    )
    monkeypatch.setattr(
        engine_module, "collect_earnings_events", lambda *a, **kw: events
    )
    monkeypatch.setattr(engine_module, "fetch_price_data", fetch)

    trades = run_earnings_backtest(
        market="us",
        strategy="price_momentum",
        min_score=0.55,
        tickers=["AAA"],
    )

    assert [t.passed_filter for t in trades] == [True, True]


def test_report_before_the_close_exits_at_the_prior_close(monkeypatch) -> None:
    # yfinance stamps a pre-market report at 06:00 New York. That day's close
    # already prices the result, so the pre-earnings trade must exit one bar
    # earlier; exiting at it booked the report-day jump as drift.
    from screener.earnings_backtest import earnings_dates

    report_day = IDX[30]
    bars = _bars(IDX)
    bars.loc[report_day, ["open", "high", "low", "close"]] = [
        150.0,
        151.0,
        149.0,
        150.0,
    ]
    stamps = pd.DatetimeIndex(
        [report_day + pd.Timedelta(hours=6)], tz="America/New_York"
    )
    reports = pd.DataFrame(
        {"EPS Estimate": [1.0], "Reported EPS": [1.1], "Surprise(%)": [10.0]},
        index=stamps,
    )
    monkeypatch.setattr(earnings_dates, "_configure_yfinance", lambda: None)
    monkeypatch.setattr(
        earnings_dates, "cached_json_call", lambda *a, **kw: kw["fetch"]()
    )
    monkeypatch.setattr(
        earnings_dates.yf,
        "Ticker",
        lambda ticker: type("T", (), {"earnings_dates": reports})(),
    )
    monkeypatch.setattr(
        engine_module, "fetch_price_data", lambda *a, **kw: {"AAA": bars}
    )

    trades = run_earnings_backtest(
        market="us",
        strategy="price_momentum",
        days_before=1,
        min_score=0.0,
        tickers=["AAA"],
    )

    assert len(trades) == 1
    assert trades[0].earnings_date == report_day.date()
    assert trades[0].entry_date == IDX[28].date()
    assert trades[0].exit_date == IDX[29].date()
    assert trades[0].exit_price < 150.0


def test_report_after_the_close_still_exits_at_its_own_close(monkeypatch) -> None:
    from screener.earnings_backtest import earnings_dates

    report_day = IDX[30]
    stamps = pd.DatetimeIndex(
        [report_day + pd.Timedelta(hours=16)], tz="America/New_York"
    )
    reports = pd.DataFrame(
        {"EPS Estimate": [1.0], "Reported EPS": [1.1], "Surprise(%)": [10.0]},
        index=stamps,
    )
    monkeypatch.setattr(earnings_dates, "_configure_yfinance", lambda: None)
    monkeypatch.setattr(
        earnings_dates, "cached_json_call", lambda *a, **kw: kw["fetch"]()
    )
    monkeypatch.setattr(
        earnings_dates.yf,
        "Ticker",
        lambda ticker: type("T", (), {"earnings_dates": reports})(),
    )
    monkeypatch.setattr(
        engine_module, "fetch_price_data", lambda *a, **kw: {"AAA": _bars(IDX)}
    )

    trades = run_earnings_backtest(
        market="us",
        strategy="price_momentum",
        days_before=1,
        min_score=0.0,
        tickers=["AAA"],
    )

    assert [(t.entry_date, t.exit_date) for t in trades] == [
        (IDX[29].date(), report_day.date())
    ]


def test_pre_earnings_signals_cannot_see_entry_date_close_or_volume(
    monkeypatch,
) -> None:
    report_day = IDX[30]
    entry_day = IDX[29]

    def _flat_bars() -> pd.DataFrame:
        return pd.DataFrame(
            {
                "open": [100.0] * len(IDX),
                "high": [101.0] * len(IDX),
                "low": [99.0] * len(IDX),
                "close": [100.0] * len(IDX),
                "volume": [10_000.0] * len(IDX),
            },
            index=IDX,
        )

    baseline = _flat_bars()
    mutated = _flat_bars()
    mutated.loc[entry_day, "close"] = 110.0
    mutated.loc[entry_day, "high"] = 111.0
    mutated.loc[entry_day, "volume"] = 500_000.0

    amc_event = _events(report_day.date()).assign(released_before_close=False)
    monkeypatch.setattr(
        engine_module, "collect_earnings_events", lambda *a, **kw: amc_event
    )

    for strat in ("price_momentum", "volume_surge"):
        monkeypatch.setattr(
            engine_module, "fetch_price_data", lambda *a, **kw: {"AAA": baseline}
        )
        base_trades = run_earnings_backtest(
            market="us",
            strategy=strat,
            days_before=1,
            min_score=0.5,
            slippage_bps=0.0,
            tickers=["AAA"],
        )
        monkeypatch.setattr(
            engine_module, "fetch_price_data", lambda *a, **kw: {"AAA": mutated}
        )
        mut_trades = run_earnings_backtest(
            market="us",
            strategy=strat,
            days_before=1,
            min_score=0.5,
            slippage_bps=0.0,
            tickers=["AAA"],
        )

        assert len(base_trades) == 1 and len(mut_trades) == 1
        assert base_trades[0].entry_date == entry_day.date()
        assert mut_trades[0].score == base_trades[0].score
        assert mut_trades[0].passed_filter == base_trades[0].passed_filter
        assert mut_trades[0].entry_price == base_trades[0].entry_price == 100.0
        sig_date = mut_trades[0].details["signals"][strat]["signal_date"]
        assert sig_date == IDX[28].date().isoformat()


def test_unknown_release_time_exits_prior_bar_while_confirmed_amc_exits_event_bar(
    monkeypatch,
) -> None:
    report_day = IDX[30]
    bars = _bars(IDX)
    bars.loc[report_day, ["open", "high", "low", "close"]] = [
        180.0,
        181.0,
        179.0,
        180.0,
    ]
    monkeypatch.setattr(
        engine_module, "fetch_price_data", lambda *a, **kw: {"AAA": bars}
    )

    unknown_events = _events(report_day.date()).assign(released_before_close=None)
    monkeypatch.setattr(
        engine_module, "collect_earnings_events", lambda *a, **kw: unknown_events
    )
    unknown_trades = run_earnings_backtest(
        market="us",
        strategy="price_momentum",
        days_before=1,
        min_score=0.0,
        slippage_bps=0.0,
        tickers=["AAA"],
    )
    assert len(unknown_trades) == 1
    assert unknown_trades[0].entry_date == IDX[28].date()
    assert unknown_trades[0].exit_date == IDX[29].date()
    assert unknown_trades[0].exit_price < 180.0

    amc_events = _events(report_day.date()).assign(released_before_close=False)
    monkeypatch.setattr(
        engine_module, "collect_earnings_events", lambda *a, **kw: amc_events
    )
    amc_trades = run_earnings_backtest(
        market="us",
        strategy="price_momentum",
        days_before=1,
        min_score=0.0,
        slippage_bps=0.0,
        tickers=["AAA"],
    )
    assert len(amc_trades) == 1
    assert amc_trades[0].entry_date == IDX[29].date()
    assert amc_trades[0].exit_date == report_day.date()
    assert amc_trades[0].exit_price == pytest.approx(180.0)


def test_earnings_backtest_passes_realistic_shares_to_cost_model(monkeypatch) -> None:
    _patch_single_event(monkeypatch)

    large = run_earnings_backtest(
        market="us",
        strategy="price_momentum",
        min_score=0.0,
        cost_model="us_vested",
        slippage_bps=0.0,
        tickers=["AAA"],
        position_size=20_000.0,
    )
    one_share_like = run_earnings_backtest(
        market="us",
        strategy="price_momentum",
        min_score=0.0,
        cost_model="us_vested",
        slippage_bps=0.0,
        tickers=["AAA"],
        position_size=128.0,
    )

    assert len(large) == 1 and len(one_share_like) == 1
    assert large[0].details["fees"]["brokerage"] == pytest.approx(70.0)
    expected_shares = 20_000.0 / large[0].entry_price
    assert large[0].details["fees"]["taf"] == pytest.approx(
        expected_shares * 0.000195, rel=1e-4
    )
    assert large[0].return_pct > one_share_like[0].return_pct

    with pytest.raises(ValueError, match="position_size"):
        run_earnings_backtest("us", tickers=["AAA"], position_size=0.0)


def test_earnings_backtest_excludes_estimated_dates_by_default(
    monkeypatch, caplog
) -> None:
    import logging

    events = pd.DataFrame(
        [
            {
                "ticker": "REAL",
                "earnings_date": IDX[30].date(),
                "date_source": "nse",
                "is_estimated": False,
                "eps_estimate": 1.0,
                "reported_eps": 1.1,
                "surprise_pct": 10.0,
            },
            {
                "ticker": "EST",
                "earnings_date": IDX[30].date(),
                "date_source": "openscreener_estimated",
                "is_estimated": True,
                "eps_estimate": float("nan"),
                "reported_eps": 1.1,
                "surprise_pct": float("nan"),
            },
        ]
    )
    monkeypatch.setattr(
        engine_module, "collect_earnings_events", lambda *a, **kw: events
    )
    monkeypatch.setattr(
        engine_module,
        "fetch_price_data",
        lambda *a, **kw: {"REAL": _bars(IDX), "EST": _bars(IDX)},
    )

    with caplog.at_level(logging.WARNING):
        default_trades = run_earnings_backtest(
            market="india",
            strategy="price_momentum",
            min_score=0.0,
            tickers=["REAL", "EST"],
        )
    assert [t.ticker for t in default_trades] == ["REAL"]
    assert "dropped_estimated_earnings_dates" in caplog.text

    opt_in_trades = run_earnings_backtest(
        market="india",
        strategy="price_momentum",
        min_score=0.0,
        tickers=["REAL", "EST"],
        include_estimated=True,
    )
    assert [t.ticker for t in opt_in_trades] == ["REAL", "EST"]


def test_prepare_earnings_run_survivorship_warning_and_sp500_membership_filter(
    caplog,
) -> None:
    import logging

    from screener.earnings_backtest.prepare import prepare_earnings_run

    events = pd.DataFrame(
        [
            {"ticker": "OLD", "earnings_date": IDX[20].date()},
            {"ticker": "NEW", "earnings_date": IDX[20].date()},
            {"ticker": "NEW", "earnings_date": IDX[30].date()},
        ]
    )
    bars = {"OLD": _bars(IDX), "NEW": _bars(IDX)}

    with caplog.at_level(logging.WARNING):
        prepare_earnings_run(
            market="india",
            years=3,
            batch_size=50,
            tickers=None,
            load_universe=lambda _m: ["OLD", "NEW"],
            collect_events=lambda *a, **kw: events,
            fetch_prices=lambda *a, **kw: bars,
            price_window=lambda _e, _c: (IDX[0].date(), IDX[-1].date()),
        )
    assert caplog.text.count("survivorship bias") == 1
    assert "Nifty 500" in caplog.text

    caplog.clear()
    with caplog.at_level(logging.WARNING):
        prepared_us = prepare_earnings_run(
            market="us",
            years=3,
            batch_size=50,
            tickers=None,
            load_universe=lambda _m: ["OLD", "NEW"],
            collect_events=lambda *a, **kw: events,
            fetch_prices=lambda *a, **kw: bars,
            price_window=lambda _e, _c: (IDX[0].date(), IDX[-1].date()),
            load_membership=lambda: {"OLD": IDX[0].date(), "NEW": IDX[25].date()},
        )
    kept = [
        (row["ticker"], pd.Timestamp(row["earnings_date"]).date())
        for _, row in prepared_us.events.iterrows()
    ]
    assert kept == [("OLD", IDX[20].date()), ("NEW", IDX[30].date())]
    assert "survivorship bias" in caplog.text
    assert "1 pre-inclusion" in caplog.text

    caplog.clear()
    with caplog.at_level(logging.WARNING):
        prepare_earnings_run(
            market="us",
            years=3,
            batch_size=50,
            tickers=None,
            load_universe=lambda _m: ["OLD"],
            collect_events=lambda *a, **kw: events.iloc[:1],
            fetch_prices=lambda *a, **kw: bars,
            price_window=lambda _e, _c: (IDX[0].date(), IDX[-1].date()),
            load_membership=lambda: None,
        )
    assert "survivorship bias" in caplog.text
    assert "S&P 500" in caplog.text


def test_earnings_and_pead_cli_forward_flags_and_expose_portfolio_labels(
    monkeypatch,
) -> None:
    from click.testing import CliRunner

    from screener.earnings_backtest import cli as ecli

    for key in (
        "portfolio_total_return_pct",
        "portfolio_sharpe",
        "portfolio_max_drawdown_pct",
    ):
        assert key in ecli._EARNINGS_SUMMARY_LABELS
        assert key in ecli._PEAD_SUMMARY_LABELS

    seen_earnings: dict[str, object] = {}
    seen_pead: dict[str, object] = {}

    def fake_earnings(**kwargs):
        seen_earnings.update(kwargs)
        return []

    def fake_pead(**kwargs):
        seen_pead.update(kwargs)
        return []

    monkeypatch.setattr(ecli, "run_earnings_backtest", fake_earnings)
    monkeypatch.setattr(ecli, "run_pead_backtest", fake_pead)

    runner = CliRunner()
    res1 = runner.invoke(
        ecli.earnings_backtest,
        ["-m", "us", "--include-estimated", "--position-size", "25000"],
    )
    assert res1.exit_code == 0, res1.output
    assert seen_earnings["include_estimated"] is True
    assert seen_earnings["position_size"] == 25000.0

    res2 = runner.invoke(
        ecli.earnings_pead,
        ["-m", "india", "--include-estimated", "--position-size", "50000"],
    )
    assert res2.exit_code == 0, res2.output
    assert seen_pead["include_estimated"] is True
    assert seen_pead["position_size"] == 50000.0
