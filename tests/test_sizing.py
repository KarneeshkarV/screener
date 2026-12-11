from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from screener.backtester.models import BacktestConfig
from screener.backtester.portfolio import Portfolio
from screener.backtester.rolling_simulation import run_rolling_backtest
from screener.backtester.sizing import entry_budget_for, entry_opens_no_shares
from tests.conftest import StubPriceFetcher

_START = "2024-01-01"
_N = 40
_INDEX = pd.bdate_range(_START, periods=_N)


def _constant_bars(close: float, spread: float = 1.0, n: int = _N) -> pd.DataFrame:
    idx = pd.bdate_range(_START, periods=n)
    close_s = pd.Series(close, index=idx, dtype=float)
    return pd.DataFrame(
        {
            "open": close_s,
            "high": close_s + spread,
            "low": close_s - spread,
            "close": close_s,
            "volume": pd.Series(1_000_000.0, index=idx, dtype=float),
        }
    )


def _sizing_cfg(
    sizing_rule: str = "equal_slot",
    *,
    top: int = 1,
    initial_capital: float = 100_000.0,
    stop_loss: float | None = None,
    **sizing_kwargs: float,
) -> BacktestConfig:
    return BacktestConfig(
        market="us",
        as_of=_INDEX[-1].date(),
        benchmark="SPY",
        hold=5,
        top=top,
        strategy_name=None,
        entry_expr="close > 0",
        exit_expr=None,
        stop_loss=stop_loss,
        take_profit=None,
        trailing_stop=None,
        slippage_bps=0.0,
        commission_bps=0.0,
        initial_capital=initial_capital,
        tickers=("AAA",),
        sizing_rule=sizing_rule,
        **sizing_kwargs,
    )


def test_equal_slot_returns_entry_budget_exactly():
    portfolio = Portfolio(100_000.0, 4)
    cfg = _sizing_cfg("equal_slot", top=4)
    bars = _constant_bars(100.0)
    assert entry_budget_for(cfg, portfolio, bars, 20) == portfolio.entry_budget()
    assert entry_budget_for(cfg, portfolio, bars, 20) == pytest.approx(25_000.0)


@pytest.mark.parametrize(
    ("current_equity", "expected_budget"),
    [(120_000.0, 30_000.0), (80_000.0, 20_000.0)],
)
def test_reinvested_equal_slot_tracks_current_equity(
    current_equity: float, expected_budget: float
):
    portfolio = Portfolio(100_000.0, 4)
    cfg = _sizing_cfg("reinvested_equal_slot", top=4)
    bars = _constant_bars(100.0)

    budget = entry_budget_for(cfg, portfolio, bars, 20, current_equity=current_equity)

    assert budget == pytest.approx(expected_budget)


def test_reinvested_open_can_grow_above_initial_slot_ceiling():
    portfolio = Portfolio(100_000.0, 4)

    portfolio.open(
        "AAA",
        _INDEX[0].date(),
        100.0,
        budget=30_000.0,
        allow_slot_growth=True,
    )

    position = portfolio.get_position("AAA")
    assert position is not None
    assert position.slot_capital == pytest.approx(30_000.0)
    assert portfolio.cash() == pytest.approx(70_000.0)


def test_fixed_fraction_sizes_by_equity():
    portfolio = Portfolio(100_000.0, 4)
    cfg = _sizing_cfg("fixed_fraction", top=4, sizing_position_pct=0.10)
    bars = _constant_bars(100.0)
    assert entry_budget_for(cfg, portfolio, bars, 20) == pytest.approx(10_000.0)


def test_fixed_fraction_honors_weight_and_optional_max_position_pct():
    portfolio = Portfolio(100_000.0, 4)
    bars = _constant_bars(100.0)
    uncapped = _sizing_cfg("fixed_fraction", top=4, sizing_position_pct=0.50)
    assert entry_budget_for(uncapped, portfolio, bars, 20) == pytest.approx(50_000.0)
    capped = _sizing_cfg(
        "fixed_fraction", top=4, sizing_position_pct=0.50, max_position_pct=0.25
    )
    assert entry_budget_for(capped, portfolio, bars, 20) == pytest.approx(25_000.0)


def test_fixed_risk_math():
    portfolio = Portfolio(100_000.0, 4)
    cfg = _sizing_cfg("fixed_risk", top=4, stop_loss=0.08, sizing_risk_pct=0.01)
    bars = _constant_bars(100.0)
    assert entry_budget_for(cfg, portfolio, bars, 20) == pytest.approx(12_500.0)


def test_atr_risk_with_constant_true_range():
    portfolio = Portfolio(100_000.0, 1)
    cfg = _sizing_cfg(
        "atr_risk",
        top=1,
        sizing_risk_pct=0.01,
        sizing_atr_window=14,
        sizing_atr_multiple=2.0,
    )
    bars = _constant_bars(100.0)
    assert entry_budget_for(cfg, portfolio, bars, 20) == pytest.approx(25_000.0)


def test_atr_risk_warmup_skips_with_warning():
    portfolio = Portfolio(100_000.0, 1)
    cfg = _sizing_cfg("atr_risk", top=1)
    bars = _constant_bars(100.0)
    warnings: list[str] = []
    assert (
        entry_budget_for(cfg, portfolio, bars, 0, warnings=warnings, ticker="AAA")
        == 0.0
    )
    assert len(warnings) == 1
    assert "atr_risk" in warnings[0]


def test_inverse_vol_zero_volatility_skips_with_warning():
    portfolio = Portfolio(100_000.0, 1)
    cfg = _sizing_cfg("inverse_vol", top=1, sizing_vol_window=20)
    bars = _constant_bars(100.0)
    warnings: list[str] = []
    assert (
        entry_budget_for(cfg, portfolio, bars, 25, warnings=warnings, ticker="AAA")
        == 0.0
    )
    assert len(warnings) == 1
    assert "inverse_vol" in warnings[0]


def test_open_clamps_oversized_budget_to_entry_budget():
    portfolio = Portfolio(100_000.0, 4)
    portfolio.open("AAA", _INDEX[0].date(), 100.0, budget=1_000_000.0)
    pos = portfolio.get_position("AAA")
    assert pos is not None
    assert pos.shares == pytest.approx(250.0)
    assert portfolio.cash() == pytest.approx(75_000.0)


def test_open_smaller_budget_spends_exactly_that_budget():
    portfolio = Portfolio(100_000.0, 4)
    portfolio.open("AAA", _INDEX[0].date(), 100.0, budget=5_000.0)
    pos = portfolio.get_position("AAA")
    assert pos is not None
    assert pos.shares == pytest.approx(50.0)
    assert portfolio.cash() == pytest.approx(95_000.0)


def test_portfolio_policy_rejects_unknown_sizing_rule():
    with pytest.raises(ValidationError):
        _sizing_cfg(sizing_rule="nonsense")


def test_config_rejects_fixed_risk_without_stop_loss():
    with pytest.raises(ValidationError):
        _sizing_cfg("fixed_risk", stop_loss=None)


def _ramp(start_px: float, end_px: float, volume: float) -> pd.DataFrame:
    close = pd.Series(np.linspace(start_px, end_px, _N), index=_INDEX, dtype=float)
    openp = close.shift(1).fillna(close.iloc[0] - 1.0)
    high = pd.concat([openp, close], axis=1).max(axis=1) + 1.0
    low = pd.concat([openp, close], axis=1).min(axis=1) - 1.0
    vol = pd.Series(volume, index=_INDEX, dtype=float)
    return pd.DataFrame(
        {"open": openp, "high": high, "low": low, "close": close, "volume": vol}
    )


_RISING_DATA = {
    "AAA": _ramp(100.0, 160.0, 500_000.0),
    "BBB": _ramp(100.0, 150.0, 300_000.0),
    "SPY": _ramp(400.0, 440.0, 1_000_000.0),
}


def _rolling_cfg(**overrides) -> BacktestConfig:
    base = dict(
        market="us",
        as_of=_INDEX[-1].date(),
        hold=5,
        top=2,
        strategy_name=None,
        entry_expr="close > sma(close, 3)",
        exit_expr=None,
        stop_loss=None,
        take_profit=None,
        trailing_stop=None,
        slippage_bps=0.0,
        commission_bps=0.0,
        initial_capital=100_000.0,
        benchmark="SPY",
        tickers=("AAA", "BBB"),
    )
    base.update(overrides)
    return BacktestConfig(**base)


def test_rolling_fixed_fraction_spends_configured_budget():
    fetcher = StubPriceFetcher(_RISING_DATA)
    cfg = _rolling_cfg(
        sizing_rule="fixed_fraction",
        sizing_position_pct=0.05,
        compounding=False,
    )
    result = run_rolling_backtest(
        cfg, fetcher, start_date=_INDEX[0].date(), end_date=_INDEX[-1].date()
    )
    assert result.trades
    for trade in result.trades:
        assert trade.entry_cost == pytest.approx(5_000.0)


def test_rolling_frozen_slots_match_legacy_when_compounding_is_off():
    fetcher = StubPriceFetcher(_RISING_DATA)
    cfg = _rolling_cfg(compounding=False)
    result = run_rolling_backtest(
        cfg, fetcher, start_date=_INDEX[0].date(), end_date=_INDEX[-1].date()
    )
    assert result.trades
    for trade in result.trades:
        assert trade.entry_cost == pytest.approx(50_000.0)


def test_rolling_default_compounds_later_entry_budgets():
    fetcher = StubPriceFetcher(_RISING_DATA)
    cfg = _rolling_cfg()

    result = run_rolling_backtest(
        cfg, fetcher, start_date=_INDEX[0].date(), end_date=_INDEX[-1].date()
    )

    entry_costs = [trade.entry_cost for trade in result.trades]
    assert entry_costs[:2] == pytest.approx([50_000.0, 50_000.0])
    assert max(entry_costs[2:]) > 50_000.0


def test_entry_opens_no_shares_gates_every_empty_quote():
    assert entry_opens_no_shares(50_000.0, 0.0) is True
    assert entry_opens_no_shares(50_000.0, -1.0) is True
    assert entry_opens_no_shares(0.0, 10.0) is False
    assert entry_opens_no_shares(0.0, None) is True
    assert entry_opens_no_shares(-1.0, None) is True
    assert entry_opens_no_shares(1e-9, None) is False


def test_risk_rule_sizing_equity_tracks_realized_equity_under_compounding():
    portfolio = Portfolio(100_000.0, 10)
    cfg = _sizing_cfg("fixed_fraction", top=10, sizing_position_pct=0.05)
    bars = _constant_bars(100.0)

    assert entry_budget_for(cfg, portfolio, bars, 20) == pytest.approx(5_000.0)

    portfolio.assign("AAA", rank=1, signal_date=_INDEX[0].date())
    portfolio.open("AAA", _INDEX[0].date(), 10.0, budget=portfolio.entry_budget())
    portfolio.close("AAA", _INDEX[1].date(), 20.0, "time")
    equity = portfolio.realized_equity()
    assert equity == pytest.approx(110_000.0)

    assert entry_budget_for(cfg, portfolio, bars, 20) == pytest.approx(equity * 0.05)


def test_risk_rule_sizing_equity_stays_frozen_without_compounding():
    portfolio = Portfolio(100_000.0, 10, compounding=False)
    cfg = _sizing_cfg(
        "fixed_fraction", top=10, sizing_position_pct=0.05, compounding=False
    )
    bars = _constant_bars(100.0)

    portfolio.assign("AAA", rank=1, signal_date=_INDEX[0].date())
    portfolio.open("AAA", _INDEX[0].date(), 10.0, budget=portfolio.entry_budget())
    portfolio.close("AAA", _INDEX[1].date(), 20.0, "time")
    assert portfolio.realized_equity() > 100_000.0

    assert entry_budget_for(cfg, portfolio, bars, 20) == pytest.approx(5_000.0)


def test_rolling_reinvested_equal_slot_compounds_later_entry_budgets():
    fetcher = StubPriceFetcher(_RISING_DATA)
    cfg = _rolling_cfg(sizing_rule="reinvested_equal_slot")

    result = run_rolling_backtest(
        cfg, fetcher, start_date=_INDEX[0].date(), end_date=_INDEX[-1].date()
    )

    entry_costs = [trade.entry_cost for trade in result.trades]
    assert entry_costs[:2] == pytest.approx([50_000.0, 50_000.0])
    assert max(entry_costs[2:]) > 50_000.0


def test_reinvested_budget_splits_cash_across_the_slots_being_refilled():
    cfg = _rolling_cfg(sizing_rule="reinvested_equal_slot", top=4)
    portfolio = Portfolio(100_000.0, 4)
    for ticker in ("AAA", "BBB"):
        portfolio.assign(ticker, 1, _INDEX[0].date().isoformat())
        portfolio.open(ticker, _INDEX[0], 100.0, budget=25_000.0)
    assert portfolio.cash() == pytest.approx(50_000.0)
    bars = _constant_bars(100.0)

    first = entry_budget_for(
        cfg, portfolio, bars, len(bars) - 1, current_equity=400_000.0, free_slots=2
    )
    assert first == pytest.approx(25_000.0)

    portfolio.assign("CCC", 1, _INDEX[0].date().isoformat())
    portfolio.open("CCC", _INDEX[0], 100.0, budget=first, allow_slot_growth=True)
    second = entry_budget_for(
        cfg, portfolio, bars, len(bars) - 1, current_equity=400_000.0, free_slots=1
    )
    assert second == pytest.approx(25_000.0)


def test_open_with_quoted_shares_cannot_overdraw_available_cash():
    portfolio = Portfolio(100_000.0, 4)
    quoted_shares = 25_000.0 / 100.0
    portfolio.assign("AAA", 1, _INDEX[0].date().isoformat())
    position = portfolio.open(
        "AAA",
        _INDEX[0],
        110.0,
        budget=25_000.0,
        shares=quoted_shares,
    )

    assert position.slot_capital <= 25_000.0 + 1e-9
    assert portfolio.cash() >= 0.0
