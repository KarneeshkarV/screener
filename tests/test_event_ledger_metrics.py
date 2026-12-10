from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd
import pytest

from screener.earnings_backtest.metrics import (
    build_event_equity_curve,
    compute_backtest_summary,
    event_daily_returns,
)
from screener.ledger import (
    CALENDAR_DAYS_PER_YEAR,
    TRADING_DAYS_PER_YEAR,
    compute_event_trade_summary,
    trade_return_sharpe_by_holding_period,
)


@dataclass(frozen=True)
class _StubTrade:
    entry_date: date
    exit_date: date
    return_pct: float
    passed_filter: bool = True


def test_trade_return_sharpe_uses_calendar_year_annualization() -> None:
    returns = np.array([2.0, 4.0, -1.0, 3.0, 2.0])
    avg_hold = 7.0
    expected_cal = round(
        float(np.mean(returns) / np.std(returns) * math.sqrt(365.25 / avg_hold)), 4
    )
    expected_trading = round(
        float(np.mean(returns) / np.std(returns) * math.sqrt(252.0 / avg_hold)), 4
    )

    assert CALENDAR_DAYS_PER_YEAR == 365.25
    assert TRADING_DAYS_PER_YEAR == 252.0
    assert trade_return_sharpe_by_holding_period(returns, avg_hold) == expected_cal
    assert (
        trade_return_sharpe_by_holding_period(
            returns, avg_hold, days_per_year=TRADING_DAYS_PER_YEAR
        )
        == expected_trading
    )
    assert expected_cal > expected_trading


def test_event_daily_returns_and_equity_curve_overlapping_trades() -> None:
    trades = [
        _StubTrade(date(2024, 1, 1), date(2024, 1, 2), 10.0),
        _StubTrade(date(2024, 1, 1), date(2024, 1, 2), -10.0),
    ]
    daily = event_daily_returns(trades)
    assert list(daily.index) == [
        pd.Timestamp("2024-01-01"),
        pd.Timestamp("2024-01-02"),
    ]
    equity = build_event_equity_curve(trades, initial_capital=100.0)
    assert list(equity.index) == [
        pd.Timestamp("2024-01-01"),
        pd.Timestamp("2024-01-02"),
    ]
    assert equity.iloc[-1] == pytest.approx(100.0)

    asymmetric = [
        _StubTrade(date(2024, 1, 1), date(2024, 1, 2), 100.0),
        _StubTrade(date(2024, 1, 1), date(2024, 1, 2), -50.0),
    ]
    asym_equity = build_event_equity_curve(asymmetric, initial_capital=100.0)
    assert asym_equity.iloc[-1] == pytest.approx(125.0)
    asym_summary = compute_event_trade_summary(asymmetric, strategy="asym")
    assert asym_summary["portfolio_total_return_pct"] == pytest.approx(25.0)

    staggered = [
        _StubTrade(date(2024, 1, 1), date(2024, 1, 3), 0.0),
        _StubTrade(date(2024, 1, 1), date(2024, 1, 3), 0.0),
        _StubTrade(date(2024, 1, 1), date(2024, 1, 3), 0.0),
        _StubTrade(date(2024, 1, 2), date(2024, 1, 3), 100.0),
    ]
    for cap in (1.0, 100.0, 1_000_000.0):
        eq = build_event_equity_curve(staggered, initial_capital=cap)
        assert eq.iloc[-1] / cap == pytest.approx(1.25)


def test_event_equity_curve_does_not_lever_concurrent_winners_and_supports_slots() -> (
    None
):
    overlapping_winners = [
        _StubTrade(date(2024, 1, 1), date(2024, 1, 2), 10.0),
        _StubTrade(date(2024, 1, 1), date(2024, 1, 2), 10.0),
        _StubTrade(date(2024, 1, 1), date(2024, 1, 2), 99.0, passed_filter=False),
    ]
    eq_ew = build_event_equity_curve(overlapping_winners, initial_capital=1.0)
    assert eq_ew.iloc[-1] == pytest.approx(1.10)

    single = [_StubTrade(date(2024, 1, 1), date(2024, 1, 2), 8.0)]
    eq_slots = build_event_equity_curve(single, initial_capital=1.0, max_slots=4)
    assert eq_slots.iloc[-1] == pytest.approx(1.02)

    oversubscribed = [
        _StubTrade(date(2024, 1, 1), date(2024, 1, 2), 8.0) for _ in range(6)
    ]
    eq_capped = build_event_equity_curve(
        oversubscribed, initial_capital=1.0, max_slots=4
    )
    assert eq_capped.iloc[-1] == pytest.approx(1.08)


def test_event_equity_curve_compounding_idle_gaps_and_pct_change_identity() -> None:
    trades = [
        _StubTrade(date(2024, 1, 1), date(2024, 1, 3), 33.1),
        _StubTrade(date(2024, 1, 8), date(2024, 1, 9), -19.0),
    ]
    daily = event_daily_returns(trades)
    equity = build_event_equity_curve(trades, initial_capital=1.0)

    assert daily.loc[pd.Timestamp("2024-01-01")] == pytest.approx(0.10)
    assert daily.loc[pd.Timestamp("2024-01-02")] == pytest.approx(0.10)
    assert daily.loc[pd.Timestamp("2024-01-03")] == pytest.approx(0.10)
    assert daily.loc[pd.Timestamp("2024-01-04")] == pytest.approx(0.0)
    assert daily.loc[pd.Timestamp("2024-01-05")] == pytest.approx(0.0)
    assert daily.loc[pd.Timestamp("2024-01-08")] == pytest.approx(-0.10)
    assert daily.loc[pd.Timestamp("2024-01-09")] == pytest.approx(-0.10)

    pd.testing.assert_series_equal(
        equity.pct_change().dropna().rename("daily_return"), daily.iloc[1:]
    )
    assert equity.iloc[-1] == pytest.approx(1.331 * 0.81)


def test_compute_event_trade_summary_reports_portfolio_sharpe_and_drawdown() -> None:
    trades = [
        _StubTrade(date(2024, 1, 1), date(2024, 1, 1), 10.0),
        _StubTrade(date(2024, 1, 2), date(2024, 1, 2), -20.0),
        _StubTrade(date(2024, 1, 3), date(2024, 1, 3), 15.0),
    ]
    summary = compute_event_trade_summary(trades, strategy="test")
    assert summary == compute_backtest_summary(trades, strategy="test")
    assert summary["portfolio_max_drawdown_pct"] == pytest.approx(-20.0)
    assert summary["portfolio_total_return_pct"] == pytest.approx(
        (1.10 * 0.80 * 1.15 - 1.0) * 100.0, abs=1e-4
    )
    assert isinstance(summary["portfolio_sharpe"], float)

    same_day_loss = [_StubTrade(date(2024, 1, 2), date(2024, 1, 2), -10.0)]
    loss_summary = compute_event_trade_summary(same_day_loss, strategy="intraday")
    assert loss_summary["portfolio_max_drawdown_pct"] == pytest.approx(-10.0)
    assert loss_summary["portfolio_sharpe"] == 0.0

    with pytest.raises(ValueError, match="max_slots"):
        event_daily_returns(trades, max_slots=0)
    with pytest.raises(ValueError, match="initial_capital"):
        build_event_equity_curve(trades, initial_capital=0.0)
