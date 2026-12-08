from __future__ import annotations

from datetime import date

import pytest

from screener.backtester.models import BacktestConfig
from tests.backtest_helpers import simulate_single_ticker
from tests.correctness.fixtures.explicit_bars import bars_s1_buy_and_hold

TOL = 1e-6


def _cfg(**overrides) -> BacktestConfig:
    values = dict(
        market="us",
        as_of=date(2024, 1, 5),
        hold=100,
        top=1,
        entry_expr="close > 0",
        exit_expr=None,
        stop_loss=None,
        take_profit=None,
        trailing_stop=None,
        slippage_bps=0.0,
        commission_bps=0.0,
        initial_capital=10_000.0,
        benchmark="SPY",
        tickers=("TEST",),
        gap_fills=True,
    )
    values.update(overrides)
    return BacktestConfig(**values)


def test_india_cost_model_hand_computed_trade_cash_shares_and_fees():
    out = simulate_single_ticker(bars_s1_buy_and_hold(), 3, _cfg(cost_model="india"))
    trade = out.trade
    assert trade is not None

    buy_rate = (
        0.001
        + 0.00015
        + 0.0000297
        + 0.000001
        + 0.18 * (0.0000297 + 0.000001)
        + 0.000001
    )
    sell_rate = buy_rate - 0.00015
    shares = 10_000.0 / (100.0 * (1.0 + buy_rate))
    buy_notional = shares * 100.0
    sell_notional = shares * 115.0

    assert trade.shares == pytest.approx(shares, abs=TOL)
    assert trade.entry_cost == pytest.approx(10_000.0, abs=TOL)
    assert out.fees_paid["stt"] == pytest.approx(
        buy_notional * 0.001 + sell_notional * 0.001, abs=TOL
    )
    assert out.fees_paid["stamp_duty"] == pytest.approx(buy_notional * 0.00015, abs=TOL)
    assert out.fees_paid["exchange_txn"] == pytest.approx(
        (buy_notional + sell_notional) * 0.0000297, abs=TOL
    )
    assert trade.exit_value == pytest.approx(sell_notional * (1.0 - sell_rate), abs=TOL)
    assert out.cash == pytest.approx(11_474.4491366493, abs=TOL)


def test_us_vested_cost_model_hand_computed_trade_cash_shares_and_fees():
    out = simulate_single_ticker(
        bars_s1_buy_and_hold(), 3, _cfg(cost_model="us_vested")
    )
    trade = out.trade
    assert trade is not None

    shares = 10_000.0 / (100.0 * 1.0025)
    buy_notional = shares * 100.0
    sell_notional = shares * 115.0
    expected_brokerage = buy_notional * 0.0025 + sell_notional * 0.0025
    expected_sec = sell_notional * 0.0000206
    expected_taf = shares * 0.000195

    assert trade.shares == pytest.approx(shares, abs=TOL)
    assert trade.entry_cost == pytest.approx(10_000.0, abs=TOL)
    assert out.fees_paid["brokerage"] == pytest.approx(expected_brokerage, abs=TOL)
    assert out.fees_paid["sec_fee"] == pytest.approx(expected_sec, abs=TOL)
    assert out.fees_paid["taf"] == pytest.approx(expected_taf, abs=TOL)
    assert trade.exit_value == pytest.approx(
        sell_notional
        - expected_brokerage
        + buy_notional * 0.0025
        - expected_sec
        - expected_taf,
        abs=TOL,
    )
    assert out.cash == pytest.approx(11_442.3876309227, abs=TOL)
