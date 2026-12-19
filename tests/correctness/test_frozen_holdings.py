from datetime import date

import pandas as pd
import pytest
from click.testing import CliRunner

from screener.backtester import run_backtest, run_rolling_backtest
from screener.backtester.optimization import walk_forward
from screener.backtester.optimization.grid import GridSearchResult
from screener.backtester.optimization.metrics import score_result
from screener.cli import cli
from tests.conftest import StubPriceFetcher
from tests.correctness.test_equity_execution_sizing_pr2 import _bars, _cfg

ENGINES = ["historical", "rolling"]


def _run(engine, stock, *, policy="freeze", n=10, **overrides):
    bench = _bars(n)
    data = {"AAA": stock, "BBB": _bars(n, volume=100), "SPY": bench}
    cfg = _cfg(
        tickers=("AAA", "BBB"), missing_quote_policy=policy, hold=20, **overrides
    )
    if engine == "historical":
        return run_backtest(cfg, StubPriceFetcher(data))
    return run_rolling_backtest(
        cfg,
        StubPriceFetcher(data),
        start_date=cfg.as_of,
        end_date=bench.index[-1].date(),
    )


@pytest.mark.parametrize("engine", ENGINES)
def test_gap_does_not_release_cash_or_a_slot_before_reopening(engine):
    complete = _bars()
    complete.iloc[6:, :4] = 50.0
    gap = complete.drop(complete.index[3:6])
    held = _run(engine, gap)
    control = _run(engine, complete)
    legacy = _run(engine, gap, policy="assume_delisted")
    assert legacy.trades[0].exit_reason == "delisted"
    assert legacy.metrics["total_return"] == 0
    assert held.metrics["total_return"] == pytest.approx(-0.5)
    assert held.comparison_eligible and not held.unresolved_holdings
    assert [t.ticker for t in held.trades] == ["AAA"]
    pd.testing.assert_series_equal(held.equity_curve, control.equity_curve)
    assert any("frozen" in w for w in held.warnings)
    never = _run(engine, complete.iloc[:3])
    pd.testing.assert_series_equal(
        held.equity_curve.iloc[:6], never.equity_curve.iloc[:6]
    )
    assert not never.trades
    assert never.metrics["zero_recovery_equity"] == 0
    assert never.metrics["exposure"] == pytest.approx(9 / 10)
    assert never.unresolved_holdings[0].stale_sessions == 7
    assert not never.comparison_eligible
    with pytest.raises(ValueError, match="unresolved"):
        score_result(never, "sharpe")


@pytest.mark.parametrize("engine", ENGINES)
def test_partial_sale_and_dividends_reconcile_when_cutoff_is_untradable(engine):
    stock = _bars(5)
    stock["dividend"] = [0, 0, 2, 0, 1]
    stock.loc[stock.index[2], "high"] = 111.0
    stock.iloc[3:, :4] = 120.0
    result = _run(engine, stock, partial_exits=((0.1, 0.5),))
    assert len(result.trades) == 1
    sale = result.trades[0]
    (remaining,) = result.unresolved_holdings
    assert remaining.shares == sale.shares == 50
    assert remaining.mark_price == 120
    assert remaining.entry_cost == 5000
    assert remaining.dividend_income == 150
    assert sale.dividend_income == 100
    assert result.metrics["zero_recovery_equity"] == 5750
    assert result.metrics["unrealized_pnl"] == 1000
    assert result.metrics["exposure"] == pytest.approx(0.9)
    assert result.metrics["final_equity"] == 11750
    assert (
        result.metrics["final_equity"]
        == 10000
        + sale.pnl
        + remaining.dividend_income
        + result.metrics["unrealized_pnl"]
    )
    assert (
        result.equity_curve.iloc[-1]
        == result.metrics["zero_recovery_equity"] + remaining.marked_value
    )


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("missing", [0, 1, 2])
def test_even_one_missing_or_zero_volume_terminal_bar_cannot_be_sold(engine, missing):
    stock = _bars(10 - missing)
    if not missing:
        stock.loc[stock.index[-1], "volume"] = 0
    result = _run(engine, stock, commission_bps=20)
    (lot,) = result.unresolved_holdings
    assert not result.trades
    assert lot.stale_sessions == missing
    assert result.metrics["total_fees"] == pytest.approx(lot.shares * 100 * 0.002)
    assert result.metrics["zero_recovery_equity"] == pytest.approx(0.0, abs=1e-9)
    assert result.metrics["final_equity"] == pytest.approx(lot.marked_value)


@pytest.mark.parametrize("engine", ENGINES)
def test_freeze_policy_preserves_pending_order_expiry(engine):
    stock = _bars(10).iloc[[0, 8, 9]]
    result = _run(engine, stock)
    assert [t.ticker for t in result.trades] == ["BBB"]
    assert result.trades[0].entry_date == date(2024, 1, 5)


def test_incomplete_fold_cannot_restart_with_frozen_capital(monkeypatch):
    def train(*args, **kwargs):
        return [
            GridSearchResult(
                params={"hold": 20}, score=1, metrics={"sharpe": 1}, trade_count=3
            )
        ]

    monkeypatch.setattr(walk_forward, "grid_search", train)
    bars = _bars(100)
    fetcher = StubPriceFetcher({"AAA": bars.iloc[:19], "SPY": bars})
    result = walk_forward.walk_forward_optimize(
        _cfg(missing_quote_policy="freeze"),
        fetcher,
        {"hold": [20]},
        start_date=date(2024, 1, 1),
        end_date=date(2024, 4, 30),
        train_days=20,
        test_days=20,
        step_days=20,
    )
    assert result.insufficient_data
    assert not result.windows
    assert result.evidence["skipped_folds"][0]["reason"] == "unresolved_test_holdings"
    assert (
        result.evidence["missing_eligible_folds"] == result.evidence["generated_folds"]
    )


def test_rolling_monte_carlo_rejects_unresolved_equity(tmp_path):
    output = tmp_path / "mc.json"
    result = CliRunner().invoke(
        cli,
        [
            "backtest-monte-carlo",
            "--start",
            "2024-01-01",
            "--end",
            "2024-01-12",
            "--hold",
            "20",
            "--entry",
            "close > 0",
            "--tickers",
            "AAA",
            "--benchmark",
            "SPY",
            "--missing-quote-policy",
            "freeze",
            "--min-price",
            "0",
            "--min-avg-dollar-volume",
            "0",
            "--json",
            str(output),
            "--block",
            "2",
        ],
        obj=StubPriceFetcher({"AAA": _bars(4), "SPY": _bars()}),
    )
    assert result.exit_code == 1, result.output
    assert "unresolved holdings" in result.output
    assert not output.exists()


def test_unresolved_positions_appear_in_report_but_not_ledger(tmp_path, capsys):
    from screener.backtester.tearsheet import render_tearsheet
    from screener.backtester.display import print_ledger_csv

    result = _run("rolling", _bars(4))
    output = render_tearsheet(result, tmp_path / "frozen.html").read_text()
    assert "Unresolved holdings" in output
    assert "Equity with zero recovery: 0.00" in output
    assert "open-holdings-table" in output
    print_ledger_csv(result)
    captured = capsys.readouterr()
    assert "unresolved holdings" in captured.err
    assert "AAA" not in captured.out


@pytest.mark.parametrize("engine", ENGINES)
def test_open_partial_sale_does_not_establish_risk_or_closed_trade_metrics(
    engine, tmp_path
):
    from screener.backtester.display import trades_dataframe
    from screener.backtester.tearsheet import render_tearsheet

    stock = _bars(5)
    stock.iloc[2, 1] = 111.0
    stock.iloc[3:, :4] = 104.0
    result = _run(engine, stock, partial_exits=((0.1, 0.5),), commission_bps=50)
    assert len(result.trades) == 1
    metrics = result.metrics
    assert (
        metrics["trade_count"] == metrics["winning_trades"] == metrics["hit_rate"] == 0
    )
    assert not any(key.startswith("regime_") for key in metrics)
    assert all(
        pd.isna(metrics[k])
        for k in ("sharpe", "cagr", "sortino", "max_drawdown", "psr", "beta")
    )
    assert metrics["fees_pct_net_pnl"] == pytest.approx(
        metrics["total_fees"] / (metrics["final_equity"] - 10000)
    )
    ledger = tmp_path / "partial.csv"
    trades_dataframe(result).to_csv(ledger, index=False)
    validated = CliRunner().invoke(
        cli, ["optimize", "validate", "--trades", str(ledger)]
    )
    assert validated.exit_code != 0 and "unresolved holdings" in validated.output
    report = render_tearsheet(result, tmp_path / "partial.html").read_text()
    assert "Unavailable while positions remain unresolved" in report
    assert "trade-ledger-table" in report


def test_historical_freeze_respects_comparison_cutoff():
    data = {"AAA": _bars(9).iloc[[0, 1, 2, 8]], "SPY": _bars(9)}
    cfg = _cfg(hold=20, missing_quote_policy="freeze", evaluation_end=date(2024, 1, 10))
    r = run_backtest(cfg, StubPriceFetcher(data))
    assert not r.trades and r.unresolved_holdings[0].mark_date == date(2024, 1, 3)
    assert r.equity_curve.index[-1].date() == cfg.evaluation_end
