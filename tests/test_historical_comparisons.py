from datetime import date, datetime

import pandas as pd
import pytest
from click.testing import CliRunner

from screener.backtester.historical import run_backtest
from screener.backtester.optimization.metrics import score_result
from screener.cli import cli
from tests.conftest import StubPriceFetcher
from tests.test_backtest_correctness_review import _cfg, _flat_bars


def _comparison_data():
    stock, bench = _flat_bars(80), _flat_bars(80)
    prices = ["open", "high", "low", "close"]
    stock.loc[stock.index[7] :, prices] = 90.0
    bench.loc[bench.index[8] :, prices] = 120.0
    config = _cfg(
        tickers=("AAA",),
        as_of=stock.index[5].date(),
        hold=20,
        evaluation_end=stock.index[26].date(),
        reinvest=False,
    )
    return config, {"AAA": stock, "SPY": bench}


def test_comparison_has_one_calendar_for_stop_hold_empty_and_unfilled():
    cfg, data = _comparison_data()
    stop, hold, empty, limit = [
        run_backtest(cfg.validated_update(changes), StubPriceFetcher(data))
        for changes in (
            {"stop_loss": 0.05},
            {},
            {"entry_expr": "close < 0"},
            {"entry_order_type": "limit", "entry_limit_bps": 1500},
        )
    ]
    assert stop.trades[0].exit_reason == "stop"
    assert hold.trades[0].exit_reason == "time"
    assert empty.selection.empty and not limit.selection.empty
    assert not empty.trades and not limit.trades
    for result in (stop, hold, empty, limit):
        assert result.comparison_eligible
        assert result.equity_curve.index.equals(data["AAA"].index[5:27])
        assert result.benchmark_curve.index.equals(result.equity_curve.index)
        assert result.metrics["benchmark_return"] == pytest.approx(0.2)
    pd.testing.assert_series_equal(stop.equity_curve, hold.equity_curve)
    for key in ("cagr", "sharpe", "total_return"):
        assert stop.metrics[key] == hold.metrics[key]
    assert stop.metrics["total_return"] == pytest.approx(-0.1)
    assert stop.metrics["exposure"] < hold.metrics["exposure"]


def test_comparison_clips_provider_tail_and_reserve_rotation():
    cfg, data = _comparison_data()
    data["BBB"] = _flat_bars(80, price=50)
    cfg = cfg.validated_update(
        {"tickers": ("AAA", "BBB"), "reinvest": True, "stop_loss": 0.05}
    )

    class ExtraBars:
        def fetch(self, tickers, start, end):
            return data

    short = run_backtest(cfg, StubPriceFetcher(data))
    for frame in data.values():
        frame.iloc[27:, :4] *= 50
    long = run_backtest(cfg, ExtraBars())
    assert short.trades == long.trades
    assert [t.ticker for t in short.trades] == ["AAA", "BBB"]
    assert long.trades[-1].exit_date == cfg.evaluation_end
    assert long.trades[-1].exit_reason == "eod"
    pd.testing.assert_series_equal(short.equity_curve, long.equity_curve)


def test_comparison_reports_coverage_and_respects_exchange_holiday():
    cfg, data = _comparison_data()
    data = {k: v.iloc[:26] for k, v in data.items()}
    fetcher = StubPriceFetcher(data)
    partial = run_backtest(cfg, fetcher)
    assert not partial.comparison_eligible
    with pytest.raises(ValueError, match="Ineligible comparison"):
        score_result(partial, "sharpe")
    assert "incomplete coverage" in partial.comparison_issues[0]
    holiday = run_backtest(cfg, fetcher, exchange_calendar=data["AAA"].index)
    assert holiday.comparison_eligible
    assert holiday.equity_curve.index[-1] == data["AAA"].index[-1]
    with pytest.raises(ValueError, match="outside the exchange calendar"):
        run_backtest(cfg, fetcher, exchange_calendar=data["AAA"].index.delete(10))
    with pytest.raises(ValueError, match="sorted"):
        run_backtest(cfg, fetcher, exchange_calendar=data["AAA"].index[::-1])
    del data["SPY"]
    assert (
        "incomplete benchmark coverage"
        in run_backtest(cfg, StubPriceFetcher(data)).comparison_issues
    )


def test_intraday_comparison_cuts_off_at_utc_bar_including_missing_stock_mark():
    bars = _flat_bars(12)
    bars.index = pd.date_range("2024-01-05 14:30", periods=12, freq="15min")
    cfg = _cfg(
        tickers=("AAA",),
        as_of=bars.index[1].to_pydatetime(),
        interval="15m",
        evaluation_end=bars.index[7].to_pydatetime(),
        hold=20,
    )
    result = run_backtest(
        cfg, StubPriceFetcher({"AAA": bars.drop(bars.index[4]), "SPY": bars})
    )
    assert result.equity_curve.index.equals(bars.index[1:8])
    assert result.trades[0].exit_date == cfg.evaluation_end
    assert result.comparison_eligible


def test_no_provider_coverage_or_no_session_is_ineligible():
    cfg, data = _comparison_data()
    result = run_backtest(cfg, StubPriceFetcher({}))
    assert not result.comparison_eligible
    assert "no evaluation bars after the signal" in result.comparison_issues
    missing = run_backtest(cfg, StubPriceFetcher({"SPY": data["SPY"]}))
    assert "no stock quote at the signal" in missing.comparison_issues


def test_comparison_cli_rejects_invalid_dates_and_prints_observed_window():
    cfg, data = _comparison_data()
    args = [
        "backtest-historical",
        "--tickers",
        "AAA",
        "--as-of",
        str(cfg.as_of),
        "--entry",
        "close > 0",
        "--evaluation-end",
    ]
    runner = CliRunner()
    bad = runner.invoke(cli, [*args, str(cfg.as_of)], obj=StubPriceFetcher(data))
    assert bad.exit_code == 2 and "after --as-of" in bad.output
    good = runner.invoke(
        cli, [*args, str(cfg.evaluation_end)], obj=StubPriceFetcher(data)
    )
    assert good.exit_code == 0, good.output
    assert f"22 marks, requested end {cfg.evaluation_end}" in good.output
    with pytest.raises(ValueError, match="daily bars"):
        cfg.validated_update({"evaluation_end": datetime(2024, 3, 1, 15)})
    with pytest.raises(ValueError, match="after --as-of"):
        cfg.validated_update({"evaluation_end": date(2023, 12, 20)})


@pytest.mark.parametrize("order", ["moo", "moc", "limit"])
def test_final_comparison_bar_is_exit_only(order):
    cfg, data = _comparison_data()
    end = data["AAA"].index[6].date()
    updates = {"evaluation_end": end, "entry_order_type": order}
    if order == "limit":
        updates["entry_limit_bps"] = 0.0
    result = run_backtest(cfg.validated_update(updates), StubPriceFetcher(data))
    assert not result.trades and result.comparison_eligible
    assert len(result.equity_curve) == 2


def test_final_bar_blocks_reserve_rotation_and_short_warmup_is_ineligible():
    cfg, data = _comparison_data()
    data["BBB"] = _flat_bars(80, price=50)
    cfg = cfg.validated_update(
        {
            "tickers": ("AAA", "BBB"),
            "stop_loss": 0.05,
            "reinvest": True,
            "evaluation_end": data["AAA"].index[8].date(),
        }
    )
    result = run_backtest(cfg, StubPriceFetcher(data))
    assert [t.ticker for t in result.trades] == ["AAA"]
    short = run_backtest(
        cfg.validated_update({"entry_expr": "close > sma(close, 50)"}),
        StubPriceFetcher(data),
    )
    assert not short.comparison_eligible
    assert "insufficient lookback" in short.comparison_issues[0]


def test_intraday_comparison_cli_uses_signal_and_cutoff_timestamps():
    bars = _flat_bars(12)
    bars.index = pd.date_range("2024-01-05 14:30", periods=12, freq="15min")
    result = CliRunner().invoke(
        cli,
        [
            "backtest-historical",
            "--tickers",
            "AAA",
            "--interval",
            "15m",
            "--entry",
            "close > 0",
            "--as-of",
            "2024-01-05T14:45",
            "--evaluation-end",
            "2024-01-05T16:15",
        ],
        obj=StubPriceFetcher({"AAA": bars, "SPY": bars}),
    )
    assert result.exit_code == 0, result.output
    assert "7 marks, requested end" in result.output
    assert "INELIGIBLE" not in result.output


def test_ineligible_grid_cells_have_a_reason_and_no_finite_score(tmp_path):
    from screener.backtester.optimization.grid import grid_search

    cfg, data = _comparison_data()
    data.pop("SPY")
    rows = grid_search(
        cfg,
        StubPriceFetcher(data),
        {"hold": [2, 5]},
        trial_db_path=tmp_path / "trials.db",
    )
    assert len(rows) == 2
    for row in rows:
        assert row.score == float("-inf")
        assert "incomplete benchmark coverage" in row.error
