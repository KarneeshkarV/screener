import numpy as np
import pandas as pd
import pytest

from screener.strategies.plugins.sharpe_momentum import (
    BREAKOUT,
    CIRCUIT_BASES,
    CIRCUIT_SUFFIX,
    SHARPE_WINDOWS,
    below_weekly_ema,
    mean_sharpe,
)
from screener.strategies.spec import ExpressionStrategySpec, resolve_strategy_spec


def _prices(sessions: int = 420, seed: int = 7) -> pd.Series:
    returns = np.random.default_rng(seed).normal(0.001, 0.02, sessions)
    index = pd.bdate_range("2020-01-01", periods=sessions)
    return pd.Series(100 * np.cumprod(1 + returns), index=index)


@pytest.mark.parametrize("windows", SHARPE_WINDOWS.values())
def test_score_is_the_mean_of_the_annualized_window_sharpes(windows):
    close = _prices()
    returns = close.pct_change()
    expected = np.mean(
        [
            returns.tail(window).mean() / returns.tail(window).std() * np.sqrt(252)
            for window in windows
        ]
    )
    score = mean_sharpe(close, None, windows)
    assert score.iloc[-1] == pytest.approx(expected)
    assert score.iloc[: max(windows)].isna().all()


def test_flat_prices_have_no_score():
    close = pd.Series(100.0, index=pd.bdate_range("2020-01-01", periods=300))
    assert mean_sharpe(close, None, (252,)).isna().all()


def test_mostly_untraded_names_have_no_score():
    close = _prices()
    volume = pd.Series(0.0, index=close.index)
    volume.iloc[::4] = 1000.0
    assert mean_sharpe(close, volume, (252,)).isna().all()


def test_weekly_break_shows_on_the_first_bar_of_the_next_week():
    index = pd.bdate_range("2020-01-06", periods=50 * 5)  # starts on a Monday
    close = pd.Series(np.linspace(100, 200, len(index)), index=index)
    close.iloc[-10:] = 50.0
    below = below_weekly_ema(close)
    assert below.iloc[:-5].eq(0).all()
    assert below.iloc[-5:].eq(1).all()


def test_weekly_break_does_not_change_when_later_bars_arrive():
    close = _prices()
    full = below_weekly_ema(close)
    assert full.any()
    for cut in range(300, 330):
        pd.testing.assert_series_equal(
            below_weekly_ema(close.iloc[:cut]), full.iloc[:cut]
        )


@pytest.mark.parametrize("name", CIRCUIT_BASES)
def test_circuit_variant_adds_only_the_circuit_gate(name):
    base = resolve_strategy_spec(name)
    filtered = resolve_strategy_spec(f"{name}{CIRCUIT_SUFFIX}")
    assert isinstance(base, ExpressionStrategySpec)
    assert isinstance(filtered, ExpressionStrategySpec)
    assert filtered.entry == f"{base.entry} and circuit_hits <= 3"
    assert filtered.exit == base.exit


def test_breakout_exits_on_the_weekly_average():
    spec = resolve_strategy_spec(BREAKOUT)
    assert isinstance(spec, ExpressionStrategySpec)
    assert spec.exit == "below_ema_40w > 0"


def test_breakout_needs_no_more_history_than_the_sharpe_strategy():
    # The engine blocks entries until this many bars exist. A longer value left
    # the Top-750 book in cash for the first six months of 2014.
    breakout = resolve_strategy_spec(BREAKOUT)
    sharpe = resolve_strategy_spec("sharpe_1y")
    assert breakout.required_lookback() == sharpe.required_lookback()
