from __future__ import annotations

from datetime import date

import pytest

from screener.backtester.models import BacktestConfig
from screener.backtester.portfolio import Portfolio


def _round_trip(
    portfolio: Portfolio, ticker: str, entry: float, exit_price: float
) -> None:
    budget = portfolio.entry_budget()
    portfolio.assign(ticker, rank=1, signal_date=date(2024, 1, 1))
    portfolio.open(ticker, date(2024, 1, 1), entry, budget=budget)
    portfolio.close(ticker, date(2024, 2, 1), exit_price, "time")


def test_frozen_slot_budget_does_not_grow_with_profits() -> None:
    portfolio = Portfolio(100_000.0, 10, compounding=False)
    assert portfolio.entry_budget() == 10_000.0
    _round_trip(portfolio, "AAA", 10.0, 20.0)
    assert portfolio.realized_equity() > 100_000.0
    assert portfolio.entry_budget() == 10_000.0


def test_compounding_slot_budget_tracks_realized_equity() -> None:
    portfolio = Portfolio(100_000.0, 10)
    assert portfolio.entry_budget() == 10_000.0
    _round_trip(portfolio, "AAA", 10.0, 20.0)
    equity = portfolio.realized_equity()
    assert equity > 100_000.0
    assert portfolio.entry_budget() == equity / 10
    assert portfolio.entry_budget() > 10_000.0


def test_compounding_shrinks_the_slot_after_a_loss() -> None:
    portfolio = Portfolio(100_000.0, 10)
    _round_trip(portfolio, "AAA", 10.0, 5.0)
    assert portfolio.realized_equity() < 100_000.0
    assert portfolio.entry_budget() < 10_000.0


def test_realized_equity_counts_open_positions_at_cost() -> None:
    portfolio = Portfolio(100_000.0, 10)
    portfolio.assign("AAA", rank=1, signal_date=date(2024, 1, 1))
    portfolio.open("AAA", date(2024, 1, 1), 10.0, budget=portfolio.entry_budget())
    assert portfolio.realized_equity() == 100_000.0


def test_slots_stay_equal_to_each_other_under_compounding() -> None:
    portfolio = Portfolio(100_000.0, 4)
    _round_trip(portfolio, "AAA", 10.0, 30.0)
    first = portfolio.entry_budget()
    portfolio.assign("BBB", rank=1, signal_date=date(2024, 3, 1))
    portfolio.open("BBB", date(2024, 3, 1), 10.0, budget=first)
    assert portfolio.entry_budget() == first


def test_basis_accumulator_agrees_with_the_recomputed_sum() -> None:
    portfolio = Portfolio(100_000.0, 4)

    def _agrees() -> None:
        expected = sum(p.shares * p.entry_fill for p in portfolio._open.values())
        assert portfolio._basis == pytest.approx(expected)
        assert portfolio.realized_equity() == pytest.approx(
            max(portfolio.cash(), 0.0) + expected
        )

    _agrees()
    for ticker, price in (("AAA", 10.0), ("BBB", 25.0), ("CCC", 4.0)):
        portfolio.assign(ticker, rank=1, signal_date=date(2024, 1, 1))
        portfolio.open(ticker, date(2024, 1, 1), price, budget=portfolio.entry_budget())
        _agrees()
    portfolio.open(
        "AAA",
        date(2024, 1, 15),
        12.0,
        budget=portfolio.entry_budget(),
        raise_if_exists=False,
    )
    _agrees()
    portfolio.partial_close("BBB", date(2024, 2, 1), 30.0, "target", 0.4)
    _agrees()
    portfolio.close("AAA", date(2024, 2, 5), 14.0, "time")
    _agrees()
    portfolio.close("CCC", date(2024, 2, 6), 2.0, "stop")
    _agrees()


def test_compounding_is_on_by_default() -> None:
    assert Portfolio(100_000.0, 10).compounding is True
    assert (
        BacktestConfig(
            market="us",
            as_of=date(2024, 1, 1),
            benchmark="SPY",
            hold=5,
            top=1,
            strategy_name=None,
            entry_expr="close > 0",
            exit_expr=None,
            stop_loss=None,
            take_profit=None,
            trailing_stop=None,
            slippage_bps=0.0,
            commission_bps=0.0,
            initial_capital=100_000.0,
        ).compounding
        is True
    )
