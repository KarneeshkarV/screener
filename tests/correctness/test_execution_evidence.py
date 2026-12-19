"""Offline checks of dated settlements, sell restrictions and shared capacity."""

from datetime import date

import pandas as pd
import pytest
from click.testing import CliRunner

from screener.backtester.execution_evidence import (
    ExecutionEvidence,
    load_execution_evidence,
)
from screener.backtester.tearsheet import render_tearsheet
from screener.cli import cli
from tests.conftest import StubPriceFetcher
from tests.correctness.test_equity_execution_sizing_pr2 import _bars, _run_engine


@pytest.fixture(params=["historical", "rolling"])
def engine(request):
    return request.param


def _evidence(
    *,
    ticker="AAA",
    listed_on="2020-01-01",
    notice=None,
    cash=None,
    paid_at="2024-01-09T19:00:00Z",
    published="2024-01-04T19:00:00Z",
    locks=(),
):
    listing = dict(
        security_id="ID1",
        ticker=ticker,
        listed_on=listed_on,
        available_at="2023-01-01T00:00:00Z",
    )
    if notice:
        listing.update(delisted_on="2024-01-03", delisting_available_at=notice)
    return ExecutionEvidence.model_validate(
        dict(
            listings=[listing],
            settlements=[]
            if cash is None
            else [
                dict(
                    security_id="ID1",
                    cash_per_share=cash,
                    available_at=published,
                    paid_at=paid_at,
                )
            ],
            sell_locks=[
                dict(security_id="ID1", session=day, locked=locked, available_at=stamp)
                for day, locked, stamp in locks
            ],
        )
    )


def _settle(engine, evidence, n=9, **kwargs):
    return _run_engine(
        engine,
        {"AAA": _bars(3), "BBB": _bars(n, price=30)},
        execution_evidence=evidence,
        entry_expr="close > 50",
        **kwargs,
    )


@pytest.mark.parametrize("late", ["notice", "paid_at", "published"])
@pytest.mark.parametrize("cash", [0.0, 37.0])
def test_cash_is_unavailable_until_every_timestamp_has_passed(engine, late, cash):
    times = dict(
        notice="2024-01-04T14:30:00Z",
        paid_at="2024-01-04T14:30:00Z",
        published="2024-01-04T14:30:00Z",
    )
    times[late] = "2024-01-09T14:30:01Z"
    evidence = _evidence(cash=cash, **times)
    prior = _settle(engine, evidence, n=7)
    assert not prior.trades
    (lot,) = prior.unresolved_holdings
    assert ("awaiting settlement" in lot.reason) == (late != "notice")
    assert prior.metrics["zero_recovery_equity"] == 0
    result = _settle(engine, evidence)
    pd.testing.assert_series_equal(prior.equity_curve, result.equity_curve.iloc[:7])
    (sale,) = result.trades
    assert sale.exit_reason == "settlement" and sale.exit_date == date(2024, 1, 10)
    assert sale.shares == 100 and sale.exit_price == cash
    assert result.metrics["final_equity"] == cash * 100
    assert result.metrics["confirmed_settlements"] == 1
    assert result.metrics["delisted_exits"] == 0
    assert not result.unresolved_holdings


def test_no_recovery_terms_never_release_cash_and_report_is_explicit(engine, tmp_path):
    result = _settle(engine, _evidence(notice="2024-01-03T00:00:00Z"))
    assert not result.trades
    assert (
        result.unresolved_holdings[0].reason
        == "confirmed delisting awaiting settlement"
    )
    assert (
        not result.comparison_eligible and result.metrics["zero_recovery_equity"] == 0
    )
    assert any("No security ID mapping" in w for w in result.warnings)
    report = tmp_path / "pending.html"
    render_tearsheet(result, report)
    html = report.read_text()
    assert "Listings 1, settlements 0" in html and "awaiting settlement" in html


def test_settlement_is_cash_without_sell_costs(engine):
    evidence = _evidence(notice="2024-01-04T00:00:00Z", cash=37)
    result = _settle(engine, evidence, commission_bps=50, slippage_bps=50)
    (trade,) = result.trades
    assert trade.exit_value == pytest.approx(37 * trade.shares)
    assert trade.exit_price == 37
    assert result.metrics["total_fees"] == pytest.approx(
        trade.entry_price * trade.shares * 0.005
    )
    assert result.metrics["final_equity"] == pytest.approx(10000 + trade.pnl)


def test_listing_bounds_prevent_invalid_fills_and_quotes(engine):
    before = _run_engine(
        engine, {"AAA": _bars(4)}, execution_evidence=_evidence(listed_on="2024-01-08")
    )
    assert not before.trades and any(
        "outside the listing" in w for w in before.warnings
    )
    evidence = _evidence(notice="2024-01-03T00:00:00Z")
    after = _run_engine(engine, {"AAA": _bars(5)}, execution_evidence=evidence)
    assert not after.trades and after.unresolved_holdings[0].mark_date == date(
        2024, 1, 3
    )
    assert any("excluded 2 bars" in w for w in after.warnings)
    assert (
        evidence.entry_restriction("AAA", pd.Timestamp("2024-01-03"), "us", "1d")
        is None
    )
    assert "after confirmed" in evidence.entry_restriction(
        "AAA", pd.Timestamp("2024-01-04"), "us", "1d"
    )


def _locked(n=6):
    a = _bars(n, volume=100)
    a.iloc[2, :4] = 90
    a.iloc[3, :4] = 81
    a.iloc[4:, :4] = [76, 79, 74, 78]
    return a


def _india(engine, bars, **kwargs):
    return _run_engine(
        engine, {"NSE:AAA": bars}, market="india", entry_expr="close == 100", **kwargs
    )


@pytest.mark.parametrize(
    "params, reason",
    [
        ({"stop_loss": 0.05}, "stop"),
        ({"hold": 1}, "time"),
        ({"exit_expr": "close == 100"}, "exit_expr"),
        ({"trailing_stop": 0.06}, "trail"),
    ],
)
def test_market_exit_crosses_at_first_unlocked_open(engine, params, reason):
    a = _locked()
    original = _india(engine, a, **params)
    assert original.trades[0].exit_price == 90
    result = _india(engine, a, block_circuit_lock_sells=True, **params)
    (trade,) = result.trades
    assert (trade.exit_date, trade.exit_price, trade.exit_reason) == (
        date(2024, 1, 5),
        76,
        reason,
    )
    assert result.metrics["final_equity"] == 7600
    assert any("stress proxy" in w for w in result.warnings)
    locked = _india(engine, _locked(4), block_circuit_lock_sells=True, **params)
    assert not locked.trades
    assert locked.unresolved_holdings[0].reason == "lower-circuit stress proxy"


def test_zero_volume_stop_stays_triggered_despite_recovery(engine):
    a = _locked()
    a.iloc[2, 4] = 0
    a.iloc[3:, :4] = [103, 105, 101, 104]
    result = _india(engine, a, stop_loss=0.05, block_circuit_lock_sells=True)
    (trade,) = result.trades
    assert (trade.exit_date, trade.exit_price, trade.exit_reason) == (
        date(2024, 1, 4),
        103,
        "stop",
    )


def test_full_session_observation_overrides_stress_proxy_even_if_reported_later(engine):
    def run(when):
        evidence = _evidence(ticker="NSE:AAA", locks=[("2024-01-03", False, when)])
        return _india(
            engine,
            _locked(),
            stop_loss=0.05,
            block_circuit_lock_sells=True,
            execution_evidence=evidence,
        )

    assert run("2024-01-03T09:15:00+05:30").trades[0].exit_price == 90
    assert run("2024-01-04T09:15:01+05:30").trades[0].exit_price == 90


def test_dated_restrictions_block_partial_and_forced_sales(engine):
    restrictions = [
        (d, True, "2024-01-02T00:00:00Z") for d in ("2024-01-03", "2024-01-05")
    ]
    stock = _bars(5)
    stock.iloc[2:, :4] = [110, 111, 108, 109]
    result = _run_engine(
        engine,
        {"AAA": stock},
        execution_evidence=_evidence(locks=restrictions),
        partial_exits=((0.05, 0.5),),
    )
    (sale,) = result.trades
    assert sale.exit_date == date(2024, 1, 4)
    assert sale.shares == 50 and sale.exit_reason == "target"
    (lot,) = result.unresolved_holdings
    assert lot.reason == "exchange sell restriction" and lot.shares == 50


def test_market_sales_share_one_prior_volume_limit_per_bar(engine):
    a = _locked()
    a.iloc[4:, :4] = [76, 77, 75, 76]
    result = _india(engine, a, stop_loss=0.05, max_exit_volume_participation=0.25)
    assert [(t.shares, t.exit_price) for t in result.trades] == [
        (25, 90),
        (25, 81),
        (25, 76),
        (25, 76),
    ]
    assert all(t.exit_reason == "stop" for t in result.trades)
    assert result.metrics["trade_count"] == 1 and result.metrics["final_equity"] == 8075
    a.iloc[2, 4] = 1000000
    changed = _india(engine, a, stop_loss=0.05, max_exit_volume_participation=0.25)
    assert changed.trades[0] == result.trades[0]


def test_partial_target_must_retouch_and_only_sells_remaining_tier(engine):
    a = _bars(6, volume=100)
    a.iloc[2:, :4] = [105, 106, 104, 105]
    a.iloc[[2, 4], :4] = [111, 112, 109, 111]
    result = _india(
        engine, a, partial_exits=((0.1, 0.45),), max_exit_volume_participation=0.25
    )
    assert [(t.exit_date.day, t.shares, t.exit_reason) for t in result.trades] == [
        (3, 25, "target"),
        (5, 20, "target"),
        (8, 25, "eod"),
    ]
    (lot,) = result.unresolved_holdings
    assert lot.shares == 30 and lot.reason == "exit participation limit"
    assert result.metrics["trade_count"] == 0
    assert result.metrics["final_equity"] == pytest.approx(10000 + 45 * 11 + 55 * 5)


def test_one_capacity_shared_by_target_time_and_final_close(engine):
    stock = _bars(3, volume=100)
    stock.iloc[2, :4] = [111, 112, 109, 111]
    result = _india(
        engine,
        stock,
        hold=1,
        partial_exits=((0.1, 0.1),),
        max_exit_volume_participation=0.25,
    )
    assert [(t.exit_reason, t.shares) for t in result.trades] == [
        ("target", 10),
        ("time", 15),
    ]
    assert result.unresolved_holdings[0].shares == 75
    assert result.metrics["zero_recovery_equity"] == 25 * 111


def test_intraday_timestamps_are_utc_and_policy_rejects_invalid_evidence():
    e = _evidence(locks=[("2024-01-02", True, "2024-01-02T14:45:00Z")])
    assert e.observed_sell_lock("AAA", date(2024, 1, 2)) is True
    dated = _evidence(notice="2024-01-04T14:45:00Z")
    assert (
        dated.delisting_at("AAA", pd.Timestamp("2024-01-04 14:44"), "us", "5m") is None
    )
    assert (
        dated.delisting_at("AAA", pd.Timestamp("2024-01-04 14:45"), "us", "5m")
        is not None
    )
    with pytest.raises(ValueError, match="duplicate"):
        ExecutionEvidence(listings=e.listings, sell_locks=e.sell_locks * 2)
    with pytest.raises(ValueError, match="unique"):
        ExecutionEvidence(listings=e.listings * 2)
    with pytest.raises(ValueError, match="matching delisting"):
        _evidence(cash=25)
    with pytest.raises(ValueError, match="timezone"):
        _evidence(notice="2024-01-08T09:15:00")


def test_evidence_files_and_cli_errors(tmp_path):
    security = tmp_path / "securities.csv"
    security.write_text(
        "security_id,available_at,listed_on,delisted_on,ticker,delisting_available_at\n"
        "ID1,2022-01-01T00:00:00Z,2018-01-01,2024-01-03,AAA,2024-01-04T01:00:00Z\n"
    )
    (tmp_path / "settlements.csv").write_text(
        "security_id,available_at,paid_at,cash_per_share\n"
        "ID1,2024-01-04T03:00:00Z,2024-01-05T10:00:00Z,40\n"
    )
    (tmp_path / "sell_locks.csv").write_text(
        "security_id,session,available_at,locked\n"
        "ID1,2024-01-03,2024-01-02T19:00:00Z,true\n"
    )
    e = load_execution_evidence(tmp_path)
    assert e.payments["ID1"].cash_per_share == 40
    assert e.locks[("ID1", date(2024, 1, 3))].locked
    assert e.by_ticker["AAA"].security_id == "ID1"
    for command, dates in (
        ("backtest-historical", ["--as-of", "2024-01-01"]),
        ("backtest-rolling", ["--start", "2024-01-01", "--end", "2024-01-11"]),
    ):
        fetcher = StubPriceFetcher({"AAA": _bars(3, volume=500000), "SPY": _bars(9)})
        run = CliRunner().invoke(
            cli,
            [
                command,
                "-m",
                "us",
                "--tickers",
                "AAA",
                "--entry",
                "close > 0",
                *dates,
                "--execution-evidence",
                str(tmp_path),
                "--benchmark",
                "SPY",
                "--max-exit-volume-participation",
                "0.25",
                "--csv",
            ],
            obj=fetcher,
        )
        assert run.exit_code == 0, run.output
        assert "2024-01-05,40.0,settlement" in run.output
    security.write_text(
        "security_id,available_at,listed_on,delisted_on\n"
        "ID1,2022-01-01T00:00:00Z,2018-01-01,2024-01-03\n"
    )
    failed = CliRunner().invoke(
        cli, ["backtest-historical", "--execution-evidence", str(tmp_path)]
    )
    assert failed.exit_code == 2 and "delisting_available_at" in failed.output
    security.write_text("security_id,listed_on\n")
    with pytest.raises(ValueError, match="unique columns"):
        load_execution_evidence(tmp_path)


def test_whole_share_limit_respects_adjusted_prices_and_missing_raw_marks(engine):
    a = _bars(4, volume=10)
    a["raw_close"] = [200, 200, float("nan"), 100]
    a["dollar_volume"] = a.close * a.volume
    a["stock_splits"] = [0, 0, 0, 2]
    result = _india(
        engine, a, hold=1, initial_capital=1000, max_exit_volume_participation=0.35
    )
    assert [(t.shares, t.exit_reason) for t in result.trades] == [
        (2, "time"),
        (3, "time"),
    ]
    assert result.unresolved_holdings[0].shares == 5
    assert result.metrics["final_equity"] == 1000


def test_settlement_converts_exchange_cash_to_adjusted_ledger_units(engine):
    a = _bars(3)
    a["raw_close"] = 200.0
    result = _run_engine(
        engine,
        {"AAA": a, "BBB": _bars(9, price=30)},
        price_adjustment="full",
        entry_expr="close > 50",
        execution_evidence=_evidence(notice="2024-01-04T00:00:00Z", cash=40),
    )
    (sale,) = result.trades
    assert sale.shares == 100 and sale.exit_price == 20
    assert result.metrics["final_equity"] == 2000


@pytest.mark.parametrize("volume,allowed", [(1, 0), (12, 3), (1000000, 25)])
def test_thin_bar_cannot_sell_more_than_actual_participation(engine, volume, allowed):
    bars = _locked()
    bars.iloc[2, 4] = volume
    result = _india(engine, bars, stop_loss=0.05, max_exit_volume_participation=0.25)
    assert (
        sum(t.shares for t in result.trades if t.exit_date == date(2024, 1, 3))
        == allowed
    )
    assert (
        sum(t.shares for t in result.trades)
        + sum(lot.shares for lot in result.unresolved_holdings)
        == 100
    )


def test_late_exchange_record_blocks_a_full_session_without_changing_selection(engine):
    bars = _bars(5)
    evidence = _evidence(locks=[("2024-01-03", True, "2024-01-04T00:00:00Z")])
    result = _run_engine(engine, {"AAA": bars}, hold=1, execution_evidence=evidence)
    trade = result.trades[0]
    assert trade.entry_date == date(2024, 1, 2)
    assert trade.exit_date == date(2024, 1, 4) and trade.exit_reason == "time"


def test_zero_volume_price_without_lock_cannot_trigger_or_raise_a_stop(engine):
    bars = _bars(5)
    bars.iloc[2] = [100, 200, 75, 90, 0]
    r = _run_engine(
        engine,
        {"AAA": bars},
        stop_loss=0.05,
        trailing_stop=0.10,
        execution_evidence=_evidence(),
    )
    assert [t.exit_reason for t in r.trades] == ["eod"]
    due = _run_engine(engine, {"AAA": bars}, hold=1, execution_evidence=_evidence())
    assert (
        due.trades[0].exit_date == date(2024, 1, 4)
        and due.trades[0].exit_reason == "time"
    )
