from __future__ import annotations

import json
import math
from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner

from screener.backtester.core import _benchmark_dividend_warning, zero_cost_warning
from screener.backtester.costs import (
    IndiaDeliveryCosts,
    IndiaIntradayCosts,
    build_cost_model,
    cost_model_from_config,
)
from screener.backtester.historical import run_backtest
from screener.backtester.metrics import _calmar, _exposure, _sortino, deflated_sharpe
from screener.backtester.models import BacktestConfig, BacktestResult, Trade
from screener.backtester.optimization import grid as grid_module
from screener.backtester.optimization import research_report as rr_module
from screener.backtester.optimization import walk_forward as wf_module
from screener.backtester.optimization.grid import GridSearchResult, grid_search
from screener.backtester.optimization.monte_carlo import simulate_monte_carlo
from screener.backtester.optimization.reporting import (
    print_grid_table,
    write_html_report,
    write_json_report,
)
from screener.backtester.optimization.walk_forward import (
    _aggregate_trial_count,
    generate_walk_forward_windows,
    walk_forward_optimize,
)
from screener.backtester.portfolio import Portfolio, build_portfolio_curve
from screener.backtester.rolling_simulation import run_rolling_backtest
from screener.backtester.slippage import (
    CompositeSlippage,
    EstimatedHalfSpreadSlippage,
    FixedBpsSlippage,
    HalfSpreadSlippage,
)
from screener.cli import cli
from tests.conftest import StubPriceFetcher, make_bars


def _cfg(**overrides) -> BacktestConfig:
    values = dict(
        market="us",
        as_of=date(2024, 3, 1),
        hold=5,
        top=1,
        entry_expr="close > 0",
        exit_expr=None,
        stop_loss=None,
        take_profit=None,
        trailing_stop=None,
        slippage_bps=0.0,
        commission_bps=0.0,
        initial_capital=100_000.0,
        benchmark="SPY",
        tickers=("AAA",),
        min_price=None,
        min_avg_dollar_volume=None,
    )
    values.update(overrides)
    return BacktestConfig(**values)


def _trade(
    *,
    pnl: float,
    entry_cost: float = 10_000.0,
    entry_date: date = date(2024, 1, 2),
    exit_date: date = date(2024, 1, 5),
    ticker: str = "AAA",
    open_seq: int = 0,
) -> Trade:
    ret = pnl / entry_cost if entry_cost else 0.0
    return Trade(
        ticker=ticker,
        rank=1,
        signal_date=entry_date - timedelta(days=1),
        entry_date=entry_date,
        entry_price=100.0,
        exit_date=exit_date,
        exit_price=100.0 * (1.0 + ret),
        exit_reason="time",
        shares=entry_cost / 100.0 if entry_cost else 0.0,
        entry_cost=entry_cost,
        exit_value=entry_cost + pnl,
        pnl=pnl,
        return_pct=ret,
        open_seq=open_seq,
    )


def test_monte_carlo_slot_count_weights_compounding():
    trades = [_trade(pnl=1_000.0, entry_cost=10_000.0)] * 4
    single_slot = simulate_monte_carlo(
        trades, iterations=200, initial_capital=100_000.0, seed=7, slot_count=1
    )
    ten_slots = simulate_monte_carlo(
        trades, iterations=200, initial_capital=100_000.0, seed=7, slot_count=10
    )

    assert single_slot.median_return == pytest.approx(1.10**4 - 1.0)
    assert ten_slots.median_return == pytest.approx(1.01**4 - 1.0)


def test_monte_carlo_infers_slot_count_from_peak_concurrency():
    concurrent = [
        _trade(
            pnl=1_000.0,
            entry_cost=10_000.0,
            entry_date=date(2024, 1, 2),
            exit_date=date(2024, 1, 5),
        ),
        _trade(
            pnl=1_000.0,
            entry_cost=20_000.0,
            entry_date=date(2024, 1, 3),
            exit_date=date(2024, 1, 6),
        ),
    ]
    concurrent = [
        concurrent[0].model_copy(update={"ticker": "AAA"}),
        concurrent[1].model_copy(update={"ticker": "BBB", "pnl": 2_000.0}),
    ]
    inferred = simulate_monte_carlo(
        concurrent, iterations=200, initial_capital=100_000.0, seed=7
    )
    assert inferred.median_return == pytest.approx(1.05**2 - 1.0)

    large_cap_ledger = simulate_monte_carlo(
        concurrent, iterations=200, initial_capital=1_000_000.0, seed=7
    )
    assert large_cap_ledger.median_return == pytest.approx(inferred.median_return)


@pytest.mark.parametrize("bad_slots", [0, -2, True])
def test_monte_carlo_rejects_invalid_slot_count(bad_slots):
    with pytest.raises(ValueError, match="slot_count must be positive"):
        simulate_monte_carlo(
            [_trade(pnl=100.0, entry_cost=1_000.0)],
            iterations=10,
            slot_count=bad_slots,
        )


def test_optimize_validate_cli_slot_count_and_inferred_concurrency(tmp_path):
    ledger = tmp_path / "report.json"
    ledger.write_text(
        json.dumps(
            {
                "trades": [
                    {
                        "ticker": "AAA",
                        "rank": 1,
                        "signal_date": "2024-01-01",
                        "entry_date": "2024-01-02",
                        "entry_price": 100.0,
                        "exit_date": "2024-01-05",
                        "exit_price": 110.0,
                        "exit_reason": "time",
                        "shares": 100.0,
                        "entry_cost": 10_000.0,
                        "exit_value": 11_000.0,
                        "pnl": 1_000.0,
                        "return_pct": 0.10,
                    },
                    {
                        "ticker": "BBB",
                        "rank": 2,
                        "signal_date": "2024-01-01",
                        "entry_date": "2024-01-02",
                        "entry_price": 100.0,
                        "exit_date": "2024-01-05",
                        "exit_price": 110.0,
                        "exit_reason": "time",
                        "shares": 100.0,
                        "entry_cost": 10_000.0,
                        "exit_value": 11_000.0,
                        "pnl": 1_000.0,
                        "return_pct": 0.10,
                    },
                ],
            }
        )
    )
    out_auto = tmp_path / "auto.json"
    res = CliRunner().invoke(
        cli,
        [
            "optimize",
            "validate",
            "--trades",
            str(ledger),
            "--iterations",
            "50",
            "--initial-capital",
            "100000",
            "--json",
            str(out_auto),
        ],
    )
    assert res.exit_code == 0, res.output
    assert json.loads(out_auto.read_text())["median_return"] == pytest.approx(
        1.05**2 - 1.0
    )

    out_override = tmp_path / "override.json"
    res2 = CliRunner().invoke(
        cli,
        [
            "optimize",
            "validate",
            "--trades",
            str(ledger),
            "--iterations",
            "50",
            "--initial-capital",
            "100000",
            "--slots",
            "5",
            "--json",
            str(out_override),
        ],
    )
    assert res2.exit_code == 0, res2.output
    assert json.loads(out_override.read_text())["median_return"] == pytest.approx(
        1.02**2 - 1.0
    )

    bad = CliRunner().invoke(
        cli,
        [
            "optimize",
            "validate",
            "--trades",
            str(ledger),
            "--slot-count",
            "0",
        ],
    )
    assert bad.exit_code == 2
    assert "--slot-count must be positive" in bad.output


def test_walk_forward_dsr_uses_empirical_dispersion_and_sums_fold_trials(
    monkeypatch, tmp_path
):
    fold_idx = 0
    fold_grids = [
        [
            GridSearchResult(
                params={"hold": 5},
                score=3.0,
                metrics={"sharpe": 3.0, "dsr_trials": 4.0},
                trade_count=3,
            ),
            GridSearchResult(
                params={"hold": 10},
                score=0.0,
                metrics={"sharpe": 0.0, "dsr_trials": 4.0},
                trade_count=3,
            ),
        ],
        [
            GridSearchResult(
                params={"hold": 5},
                score=2.5,
                metrics={"sharpe": 2.5, "dsr_trials": 6.0},
                trade_count=3,
            ),
            GridSearchResult(
                params={"hold": 10},
                score=-0.5,
                metrics={"sharpe": -0.5, "dsr_trials": 6.0},
                trade_count=3,
            ),
        ],
    ]

    def fake_grid(*args, **kwargs):
        nonlocal fold_idx
        rows = fold_grids[min(fold_idx, len(fold_grids) - 1)]
        fold_idx += 1
        return rows

    def fake_roll(cfg_arg, fetcher, *, start_date, end_date):
        idx = pd.bdate_range(start_date, end_date)
        pattern = np.resize(np.array([0.008, -0.003, 0.005, -0.002]), len(idx))
        pattern[0] = 0.0
        eq = pd.Series(
            float(cfg_arg.initial_capital) * np.cumprod(1.0 + pattern),
            index=idx,
            dtype=float,
        )
        return BacktestResult(
            config=cfg_arg,
            trades=[_trade(pnl=100.0, entry_cost=1000.0, entry_date=start_date)],
            equity_curve=eq,
            benchmark_curve=eq,
            metrics={"sharpe": 1.0},
        )

    monkeypatch.setattr(wf_module, "grid_search", fake_grid)
    monkeypatch.setattr(wf_module, "run_rolling_backtest", fake_roll)
    monkeypatch.setattr(
        wf_module,
        "fetch_benchmark",
        lambda symbol, start, end, fetcher: pd.Series(
            400.0, index=pd.bdate_range(start, end), dtype=float
        ),
    )

    summary = walk_forward_optimize(
        _cfg(),
        StubPriceFetcher({}),
        {"hold": [5, 10]},
        start_date=date(2024, 1, 1),
        end_date=date(2024, 3, 20),
        train_days=20,
        test_days=25,
        step_days=25,
        metric="sharpe",
        trial_db_path=tmp_path / "trials.db",
    )

    assert len(summary.windows) == 2
    assert summary.aggregate_metrics["dsr_trials"] == pytest.approx(6.0)
    assert summary.evidence["aggregate_dsr_trials"] == 6

    expected_std = math.sqrt(((3.0 - 1.5) ** 2 * 2 + (2.5 - 1.0) ** 2 * 2) / 2)
    assert summary.evidence["aggregate_sr_trial_std_annual"] == pytest.approx(
        expected_std
    )
    assert summary.oos_equity is not None
    expected_dsr = deflated_sharpe(
        summary.oos_equity,
        n_trials=6,
        sr_trial_std_annual=expected_std,
    )
    default_dsr = deflated_sharpe(
        summary.oos_equity,
        n_trials=6,
        sr_trial_std_annual=0.5,
    )
    assert summary.aggregate_metrics["dsr"] == pytest.approx(expected_dsr)
    assert summary.aggregate_metrics["dsr"] != pytest.approx(default_dsr)


def test_aggregate_trial_count_keeps_single_combo_at_one():
    window = generate_walk_forward_windows(
        date(2024, 1, 1), date(2024, 3, 1), train_days=20, test_days=15, step_days=15
    )
    rows = [
        wf_module.WalkForwardResult(
            window=w,
            best_train=GridSearchResult(
                params={"hold": 5}, score=1.0, metrics={"sharpe": 1.0}, trade_count=2
            ),
            test_metrics={"sharpe": 1.0},
            test_trade_count=2,
        )
        for w in window
    ]
    assert _aggregate_trial_count(rows, n_combos=1, n_trials_effective=None) == 1


def test_walk_forward_total_return_compares_matched_annualized_horizon(
    monkeypatch, tmp_path
):
    daily_rate = 0.001
    annual_cagr = (1.0 + daily_rate) ** 252 - 1.0

    def fake_grid(cfg_arg, fetcher, parameter_grid, *, start_date, end_date, **kwargs):
        bars = max(len(pd.bdate_range(start_date, end_date)) - 1, 1)
        ret = (1.0 + daily_rate) ** bars - 1.0
        return [
            GridSearchResult(
                params={"hold": 5},
                score=ret,
                metrics={"total_return": ret, "cagr": annual_cagr, "sharpe": 2.0},
                trade_count=5,
            )
        ]

    def fake_roll(cfg_arg, fetcher, *, start_date, end_date):
        idx = pd.bdate_range(start_date, end_date)
        steps = np.full(len(idx), daily_rate)
        eq = pd.Series(
            float(cfg_arg.initial_capital) * np.cumprod(1.0 + steps),
            index=idx,
            dtype=float,
        )
        return BacktestResult(
            config=cfg_arg,
            trades=[_trade(pnl=100.0, entry_cost=1000.0, entry_date=start_date)],
            equity_curve=eq,
            benchmark_curve=eq,
            metrics={"total_return": float(eq.iloc[-1] / eq.iloc[0] - 1.0)},
        )

    monkeypatch.setattr(wf_module, "grid_search", fake_grid)
    monkeypatch.setattr(wf_module, "run_rolling_backtest", fake_roll)
    monkeypatch.setattr(rr_module, "grid_search", fake_grid)
    monkeypatch.setattr(
        wf_module,
        "fetch_benchmark",
        lambda symbol, start, end, fetcher: pd.Series(
            400.0, index=pd.bdate_range(start, end), dtype=float
        ),
    )

    summary = walk_forward_optimize(
        _cfg(),
        StubPriceFetcher({}),
        {"hold": [5]},
        start_date=date(2024, 1, 1),
        end_date=date(2024, 10, 31),
        train_days=200,
        test_days=45,
        step_days=45,
        metric="total_return",
    )

    assert len(summary.windows) == 2
    assert summary.train_test_score_ratio == pytest.approx(1.0, abs=0.05)
    assert summary.overfit_flag is False

    payload = rr_module.run_research_report(
        _cfg(),
        StubPriceFetcher({}),
        {"hold": [5]},
        start_date=date(2024, 1, 1),
        end_date=date(2024, 10, 31),
        train_days=200,
        test_days=45,
        step_days=45,
        metric="total_return",
        mc_iterations=20,
        mc_block=5,
        out_path=tmp_path / "matched_horizon",
    )
    assert payload["summary"]["overfit_flag"] is False
    assert payload["summary"]["degradation"] == pytest.approx(0.0, abs=0.05)


def test_walk_forward_fold_ruin_stops_cleanly_at_zero_equity(monkeypatch):
    roll_calls = 0

    def fake_grid(*args, **kwargs):
        return [
            GridSearchResult(
                params={"hold": 5},
                score=1.5,
                metrics={"sharpe": 1.5},
                trade_count=3,
            )
        ]

    def fake_roll(cfg_arg, fetcher, *, start_date, end_date):
        nonlocal roll_calls
        roll_calls += 1
        idx = pd.bdate_range(start_date, end_date)
        values = np.linspace(float(cfg_arg.initial_capital), 0.0, len(idx))
        eq = pd.Series(values, index=idx, dtype=float)
        return BacktestResult(
            config=cfg_arg,
            trades=[
                _trade(
                    pnl=-float(cfg_arg.initial_capital),
                    entry_cost=float(cfg_arg.initial_capital),
                    entry_date=start_date,
                )
            ],
            equity_curve=eq,
            benchmark_curve=eq,
            metrics={"sharpe": -5.0, "total_return": -1.0},
        )

    monkeypatch.setattr(wf_module, "grid_search", fake_grid)
    monkeypatch.setattr(wf_module, "run_rolling_backtest", fake_roll)
    monkeypatch.setattr(
        wf_module,
        "fetch_benchmark",
        lambda symbol, start, end, fetcher: pd.Series(
            400.0, index=pd.bdate_range(start, end), dtype=float
        ),
    )

    summary = walk_forward_optimize(
        _cfg(initial_capital=100_000.0),
        StubPriceFetcher({}),
        {"hold": [5]},
        start_date=date(2024, 1, 1),
        end_date=date(2024, 4, 30),
        train_days=20,
        test_days=20,
        step_days=20,
    )

    assert roll_calls == 1
    assert summary.evidence["ruined"] is True
    assert summary.oos_equity is not None
    assert float(summary.oos_equity.iloc[-1]) == 0.0
    assert summary.aggregate_metrics["total_return"] == pytest.approx(-1.0)
    assert summary.insufficient_data is False
    verdict = rr_module._verdict(
        insufficient_data=False,
        overfit_flag=False,
        degradation=0.0,
        mc_return_p05=0.0,
        oos_metric=-1.0,
        ruined=True,
    )
    assert verdict.startswith("FAIL:")


def test_walk_forward_embargo_days_creates_gap_and_rejects_negative():
    windows = generate_walk_forward_windows(
        date(2024, 1, 1),
        date(2024, 4, 30),
        train_days=30,
        test_days=10,
        step_days=20,
        embargo_days=5,
    )
    assert windows
    for w in windows:
        assert (w.test_start - w.train_end).days == 6

    with pytest.raises(ValueError, match="embargo_days must be non-negative"):
        generate_walk_forward_windows(
            date(2024, 1, 1),
            date(2024, 4, 30),
            train_days=30,
            test_days=10,
            embargo_days=-1,
        )


def test_portfolio_close_and_partial_close_return_pct_include_dividends():
    pf = Portfolio(initial_capital=10_000.0, slot_count=1)
    pf.assign("AAA", rank=1, signal_date=date(2024, 1, 1))
    pf.open("AAA", date(2024, 1, 2), entry_price=100.0)
    pf.credit_dividends("AAA", cash_per_share=5.0)

    partial = pf.partial_close("AAA", date(2024, 1, 5), 100.0, "target", fraction=0.5)
    assert partial.dividend_income == pytest.approx(250.0)
    assert partial.pnl == pytest.approx(250.0)
    assert partial.return_pct == pytest.approx(partial.pnl / partial.entry_cost)
    assert partial.return_pct == pytest.approx(0.05)

    final = pf.close("AAA", date(2024, 1, 10), 98.0, "time")
    assert final.dividend_income == pytest.approx(250.0)
    assert final.pnl == pytest.approx(150.0)
    assert final.return_pct == pytest.approx(final.pnl / final.entry_cost)
    assert final.return_pct == pytest.approx(0.03)


def test_exposure_no_exit_bar_double_count_and_counts_same_bar_intraday():
    index = pd.date_range("2024-01-02", periods=6, freq="B")
    back_to_back = [
        _trade(pnl=10.0, entry_date=index[0].date(), exit_date=index[3].date()),
        _trade(pnl=10.0, entry_date=index[3].date(), exit_date=index[5].date()),
    ]
    assert _exposure(index, back_to_back, slot_count=1) == pytest.approx(5 / 6)
    assert _exposure(index, back_to_back, slot_count=1) <= 1.0

    panel = {
        "AAA": pd.DataFrame({"close": [100.0] * len(index)}, index=index),
    }
    curve = build_portfolio_curve(index, back_to_back, panel, initial_capital=10_000.0)
    mtm_active_bars = int((curve["holdings_value"] > 0).sum())
    assert _exposure(index, back_to_back, slot_count=1) == pytest.approx(
        mtm_active_bars / len(index)
    )

    intraday_index = pd.date_range("2024-01-02 09:30", periods=4, freq="h")
    same_bar_trade = Trade(
        ticker="AAA",
        rank=1,
        signal_date=intraday_index[0].to_pydatetime(),
        entry_date=intraday_index[1].to_pydatetime(),
        entry_price=100.0,
        exit_date=intraday_index[1].to_pydatetime(),
        exit_price=101.0,
        exit_reason="session",
        shares=1.0,
        entry_cost=100.0,
        exit_value=101.0,
        pnl=1.0,
        return_pct=0.01,
    )
    assert _exposure(intraday_index, [same_bar_trade], slot_count=1) == pytest.approx(
        1 / 4
    )


def test_monotonic_gains_sortino_calmar_inf_ranking_and_serialization(
    monkeypatch, tmp_path
):
    rising = pd.Series([100.0, 102.0, 105.0, 109.0, 114.0])
    flat = pd.Series([100.0, 100.0, 100.0, 100.0])
    assert _calmar(rising) == float("inf")
    assert _calmar(flat) == 0.0
    assert _sortino(pd.Series([0.01, 0.02, 0.03])) == float("inf")
    assert _sortino(pd.Series([0.0, 0.0, 0.0])) == 0.0

    def fake_run_backtest(cfg_arg, fetcher):
        if cfg_arg.hold == 5:
            eq = rising
            metrics = {
                "calmar": _calmar(eq),
                "sortino": _sortino(eq.pct_change().dropna()),
                "total_return": 0.14,
                "max_drawdown": 0.0,
                "sharpe": 8.0,
            }
        else:
            eq = pd.Series([100.0, 110.0, 99.0, 112.0, 115.0])
            metrics = {
                "calmar": _calmar(eq),
                "sortino": _sortino(eq.pct_change().dropna()),
                "total_return": 0.15,
                "max_drawdown": -0.10,
                "sharpe": 3.0,
            }
        return BacktestResult(
            config=cfg_arg,
            trades=[_trade(pnl=100.0, entry_cost=1_000.0)],
            equity_curve=eq,
            benchmark_curve=eq,
            metrics=metrics,
        )

    monkeypatch.setattr(grid_module, "run_backtest", fake_run_backtest)
    for metric_name in ("calmar", "sortino"):
        ranked = grid_search(
            _cfg(),
            StubPriceFetcher({}),
            {"hold": [10, 5]},
            metric=metric_name,
            runner="historical",
            trial_db_path=tmp_path / f"{metric_name}_trials.db",
        )
        assert ranked[0].params == {"hold": 5}
        assert ranked[0].score == float("inf")
        assert math.isfinite(ranked[1].score)

        json_path = tmp_path / f"{metric_name}.json"
        html_path = tmp_path / f"{metric_name}.html"
        payload = [r.model_dump(mode="json") for r in ranked]
        write_json_report(payload, json_path)
        write_html_report(payload, html_path)
        parsed = json.loads(
            json_path.read_text(),
            parse_constant=lambda token: pytest.fail(f"invalid JSON token: {token}"),
        )
        assert parsed[0]["score"] is None
        assert "Infinity" not in html_path.read_text()
        print_grid_table(ranked)


def test_india_cost_model_forwards_commission_dp_charge_and_intraday():
    delivery = build_cost_model("india", commission_bps=5.0)
    assert isinstance(delivery, IndiaDeliveryCosts)
    assert delivery.brokerage_bps == pytest.approx(5.0)

    cfg_delivery = _cfg(cost_model="india", commission_bps=7.5)
    from_cfg = cost_model_from_config(cfg_delivery)
    assert isinstance(from_cfg, IndiaDeliveryCosts)
    assert from_cfg.brokerage_bps == pytest.approx(7.5)

    with_dp = IndiaDeliveryCosts(dp_charge_per_sell=15.93)
    buy_bd = with_dp.side_cost_breakdown("buy", 10_000.0)
    sell_bd = with_dp.side_cost_breakdown("sell", 10_000.0)
    assert buy_bd["dp_charge"] == 0.0
    assert sell_bd["dp_charge"] == pytest.approx(15.93)
    assert with_dp.side_cost_fraction("sell", 10_000.0) == pytest.approx(
        IndiaDeliveryCosts().side_cost_fraction("sell", 10_000.0)
        + (15.93 * 1.18) / 10_000.0
    )

    pf = Portfolio(100_000.0, 1, cost_model=with_dp)
    pf.open("AAA", date(2024, 1, 2), 100.0)
    assert "dp_charge" not in pf.fees_paid
    pf.close("AAA", date(2024, 1, 5), 110.0, "time")
    assert pf.fees_paid["dp_charge"] == pytest.approx(15.93)

    intraday = build_cost_model("india_intraday", commission_bps=3.0)
    assert isinstance(intraday, IndiaIntradayCosts)
    assert intraday.brokerage_bps == pytest.approx(3.0)
    buy_i = intraday.side_cost_breakdown("buy", 100_000.0)
    sell_i = intraday.side_cost_breakdown("sell", 100_000.0)
    assert buy_i["stt"] == 0.0
    assert sell_i["stt"] == pytest.approx(25.0)
    assert buy_i["stamp_duty"] == pytest.approx(3.0)
    assert sell_i["stamp_duty"] == 0.0

    cfg_intraday = _cfg(
        cost_model="india",
        commission_bps=2.0,
        interval="5m",
        intraday_only=True,
    )
    auto_intraday = cost_model_from_config(cfg_intraday)
    assert isinstance(auto_intraday, IndiaIntradayCosts)
    assert auto_intraday.brokerage_bps == pytest.approx(2.0)


def test_earnings_cli_zeroes_default_commission_bps_for_india_cost_model(monkeypatch):
    from screener.earnings_backtest import cli as ecli

    seen: list[tuple[str, float]] = []
    monkeypatch.setattr(
        ecli,
        "run_earnings_backtest",
        lambda **kw: seen.append((kw["cost_model"], kw["commission_bps"])) or [],
    )
    runner = CliRunner()
    res_default = runner.invoke(
        ecli.earnings_backtest, ["-m", "india", "--cost-model", "india"]
    )
    assert res_default.exit_code == 0, res_default.output
    res_explicit = runner.invoke(
        ecli.earnings_backtest,
        ["-m", "india", "--cost-model", "india", "--commission-bps", "5"],
    )
    assert res_explicit.exit_code == 0, res_explicit.output
    assert seen == [("india", 0.0), ("india", 5.0)]


def test_monotonic_calmar_pos_inf_eligible_and_cached():
    from screener.backtester.optimization.cache import (
        dumps_metrics_json,
        loads_metrics_json,
    )

    row = GridSearchResult(
        params={"hold": 5},
        score=float("inf"),
        metrics={"calmar": float("inf"), "sortino": float("inf"), "sharpe": 5.0},
        trade_count=3,
    )
    assert wf_module.train_result_eligible(row, min_trades=1, allow_pos_inf=True)
    assert not wf_module.train_result_eligible(row, min_trades=1, allow_pos_inf=False)
    verdict = rr_module._verdict(
        insufficient_data=False,
        overfit_flag=False,
        degradation=0.0,
        mc_return_p05=0.05,
        oos_metric=float("inf"),
    )
    assert verdict == rr_module.PASS_VERDICT

    raw = dumps_metrics_json(
        {"calmar": float("inf"), "dsr": float("nan"), "sharpe": 2.0}
    )
    loaded = loads_metrics_json(raw)
    assert math.isinf(loaded["calmar"]) and loaded["calmar"] > 0
    assert math.isnan(loaded["dsr"])
    assert loaded["sharpe"] == pytest.approx(2.0)


def test_walk_forward_and_research_report_accept_pos_inf_calmar(monkeypatch, tmp_path):
    fold_idx = 0
    fold_grids = [
        [
            GridSearchResult(
                params={"hold": 5},
                score=float("inf"),
                metrics={"calmar": float("inf"), "sharpe": 4.0},
                trade_count=3,
            )
        ],
        [
            GridSearchResult(
                params={"hold": 5},
                score=2.0,
                metrics={"calmar": 2.0, "sharpe": 3.0},
                trade_count=3,
            )
        ],
    ]

    def fake_grid(*args, **kwargs):
        nonlocal fold_idx
        rows = fold_grids[min(fold_idx, len(fold_grids) - 1)]
        fold_idx += 1
        return rows

    def fake_roll(cfg_arg, fetcher, *, start_date, end_date):
        idx = pd.bdate_range(start_date, end_date)
        eq = pd.Series(
            float(cfg_arg.initial_capital) * (1.002 ** np.arange(len(idx))),
            index=idx,
            dtype=float,
        )
        return BacktestResult(
            config=cfg_arg,
            trades=[_trade(pnl=100.0, entry_cost=1000.0, entry_date=start_date)],
            equity_curve=eq,
            benchmark_curve=eq,
            metrics={"calmar": float("inf")},
        )

    monkeypatch.setattr(wf_module, "grid_search", fake_grid)
    monkeypatch.setattr(wf_module, "run_rolling_backtest", fake_roll)
    monkeypatch.setattr(rr_module, "grid_search", fake_grid)
    monkeypatch.setattr(
        wf_module,
        "fetch_benchmark",
        lambda symbol, start, end, fetcher: pd.Series(
            400.0, index=pd.bdate_range(start, end), dtype=float
        ),
    )

    summary = walk_forward_optimize(
        _cfg(),
        StubPriceFetcher({}),
        {"hold": [5]},
        start_date=date(2024, 1, 1),
        end_date=date(2024, 3, 20),
        train_days=20,
        test_days=25,
        step_days=25,
        metric="calmar",
        trial_db_path=tmp_path / "trials.db",
    )
    assert len(summary.windows) == 2
    assert summary.insufficient_data is False
    assert summary.overfit_flag is False
    assert math.isinf(summary.aggregate_metrics["calmar"])

    fold_idx = 0
    payload = rr_module.run_research_report(
        _cfg(),
        StubPriceFetcher({}),
        {"hold": [5]},
        start_date=date(2024, 1, 1),
        end_date=date(2024, 3, 20),
        train_days=20,
        test_days=25,
        step_days=25,
        metric="calmar",
        mc_iterations=20,
        mc_block=5,
        out_path=tmp_path / "calmar_inf",
    )
    assert payload["summary"]["verdict"] == rr_module.PASS_VERDICT
    assert payload["summary"]["degradation"] == pytest.approx(0.0)


def test_rolling_cli_exposes_us_vested_and_india_intraday_cost_models():
    res = CliRunner().invoke(cli, ["backtest-rolling", "--help"])
    assert res.exit_code == 0, res.output
    assert "us_vested" in res.output
    assert "india_intraday" in res.output


def test_zero_cost_warning_and_price_index_benchmark_warning():
    assert zero_cost_warning(_cfg()) is not None
    assert zero_cost_warning(_cfg(slippage_bps=5.0)) is None
    assert zero_cost_warning(_cfg(commission_bps=1.0)) is None
    assert zero_cost_warning(_cfg(cost_model="india")) is None
    assert zero_cost_warning(_cfg(cost_model="us_vested")) is None
    assert (
        zero_cost_warning(_cfg(slippage_model=HalfSpreadSlippage(half_spread_bps=2.0)))
        is None
    )
    assert (
        zero_cost_warning(
            _cfg(
                spread_proxy=True,
                slippage_model=CompositeSlippage(
                    models=(FixedBpsSlippage(bps=0.0), EstimatedHalfSpreadSlippage())
                ),
            )
        )
        is None
    )

    bars = make_bars(n=30, seed=11, open_base=100.0)
    fetcher = StubPriceFetcher({"AAA": bars, "^NSEI": bars, "SPY": bars})
    hist = run_backtest(
        _cfg(as_of=bars.index[10].date(), benchmark="^NSEI", price_adjustment="full"),
        fetcher,
    )
    assert any("zero modeled execution costs" in w for w in hist.warnings)
    assert any("price-only index" in w and "^NSEI" in w for w in hist.warnings)

    roll = run_rolling_backtest(
        _cfg(benchmark="^NSEI", price_adjustment="full", commission_bps=5.0),
        fetcher,
        start_date=bars.index[5].date(),
        end_date=bars.index[25].date(),
    )
    assert not any("zero modeled execution costs" in w for w in roll.warnings)
    assert any("price-only index" in w and "^NSEI" in w for w in roll.warnings)

    assert _benchmark_dividend_warning({}, "SPY", "full") is None
    warn = _benchmark_dividend_warning({}, "^GSPC", "full")
    assert warn is not None and "^GSPC" in warn and "price-only index" in warn


def test_research_report_ruined_oos_equity_skips_monte_carlo_and_returns_fail(
    monkeypatch, tmp_path
):
    from screener.backtester.optimization import research_report as rr_module
    from screener.backtester.optimization import walk_forward as wf_module

    def fake_grid(*args, **kwargs):
        return [
            GridSearchResult(
                params={"hold": 5},
                score=1.5,
                metrics={"sharpe": 1.5, "total_return": 0.1},
                trade_count=5,
                status="completed",
            )
        ]

    def fake_roll(cfg_arg, fetcher, *, start_date, end_date, **kwargs):
        idx = pd.bdate_range(start_date, end_date)
        vals = np.linspace(float(cfg_arg.initial_capital), 0.0, len(idx))
        eq = pd.Series(vals, index=idx, dtype=float)
        return BacktestResult(
            config=cfg_arg,
            trades=[_trade(pnl=-1000.0, entry_cost=1000.0, entry_date=start_date)],
            equity_curve=eq,
            benchmark_curve=pd.Series(400.0, index=idx, dtype=float),
            metrics={"sharpe": -2.0, "total_return": -1.0, "max_drawdown": -1.0},
        )

    monkeypatch.setattr(wf_module, "grid_search", fake_grid)
    monkeypatch.setattr(wf_module, "run_rolling_backtest", fake_roll)
    monkeypatch.setattr(rr_module, "grid_search", fake_grid)
    monkeypatch.setattr(
        wf_module,
        "fetch_benchmark",
        lambda symbol, start, end, fetcher: pd.Series(
            400.0, index=pd.bdate_range(start, end), dtype=float
        ),
    )

    payload = rr_module.run_research_report(
        _cfg(),
        StubPriceFetcher({}),
        {"hold": [5]},
        start_date=date(2024, 1, 1),
        end_date=date(2024, 3, 20),
        train_days=20,
        test_days=25,
        step_days=25,
        metric="sharpe",
        mc_iterations=20,
        mc_block=5,
        out_path=tmp_path / "ruined_report",
    )
    assert payload["summary"]["verdict"] == "FAIL: walk-forward OOS equity ruined"
    assert payload["monte_carlo"]["completed_iterations"] == 0
    assert payload["monte_carlo"]["risk_of_ruin"] is None
    assert "ruined" in payload["monte_carlo"]["reason"]
    assert payload["monte_carlo"]["source"] == "none"


def test_monte_carlo_same_bar_simultaneous_trades_count_peak_concurrency():
    t1 = _trade(
        ticker="AAA",
        pnl=100.0,
        entry_cost=1000.0,
        entry_date=date(2024, 1, 2),
        exit_date=date(2024, 1, 2),
    )
    t2 = _trade(
        ticker="BBB",
        pnl=100.0,
        entry_cost=1000.0,
        entry_date=date(2024, 1, 2),
        exit_date=date(2024, 1, 2),
    )
    res = simulate_monte_carlo(
        [t1, t2],
        iterations=50,
        seed=7,
        initial_capital=100_000.0,
    )
    # 2 concurrent same-bar trades (+10% each) => +5% per slot => (1.05)^2 - 1 = 10.25%
    assert res.median_return == pytest.approx(0.1025, rel=1e-6)


def test_matched_horizon_scores_preserves_pos_inf_in_mixed_train_folds():
    from screener.backtester.optimization.walk_forward import (
        WalkForwardResult,
        WalkForwardWindow,
        matched_horizon_scores,
    )

    w1 = WalkForwardResult(
        window=WalkForwardWindow(
            train_start=date(2024, 1, 1),
            train_end=date(2024, 1, 20),
            test_start=date(2024, 1, 21),
            test_end=date(2024, 2, 10),
        ),
        best_train=GridSearchResult(
            params={"hold": 5},
            score=float("inf"),
            metrics={"calmar": float("inf")},
            trade_count=3,
            status="completed",
        ),
        test_metrics={"calmar": 1.0},
        test_trade_count=3,
    )
    w2 = WalkForwardResult(
        window=WalkForwardWindow(
            train_start=date(2024, 1, 21),
            train_end=date(2024, 2, 10),
            test_start=date(2024, 2, 11),
            test_end=date(2024, 3, 1),
        ),
        best_train=GridSearchResult(
            params={"hold": 5},
            score=1.0,
            metrics={"calmar": 1.0},
            trade_count=3,
            status="completed",
        ),
        test_metrics={"calmar": 1.0},
        test_trade_count=3,
    )
    train_avg, oos_score = matched_horizon_scores(
        [w1, w2], {"calmar": 1.0}, metric="calmar"
    )
    assert math.isinf(train_avg) and train_avg > 0
    assert oos_score == pytest.approx(1.0)
