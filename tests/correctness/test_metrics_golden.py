from __future__ import annotations

import math

import numpy as np
import pandas as pd

from screener.backtester.metrics import (
    _cagr,
    _calendar_cagr,
    _calmar,
    bar_returns,
    _max_drawdown,
    _sortino,
    _vol_annual,
    equity_curve_sharpe,
)


def test_equity_curve_sharpe_five_bar_golden():
    returns = pd.Series([0.01, 0.02, -0.01, 0.0, 0.03])

    mean = 0.05 / 5
    var_pop = 1e-3 / 5
    std_pop = math.sqrt(var_pop)
    expected = mean / std_pop * math.sqrt(252)

    assert abs(equity_curve_sharpe(returns) - expected) < 1e-7


def test_equity_curve_sharpe_matches_numpy_formula_directly():
    rng = np.random.default_rng(0)
    returns = pd.Series(rng.normal(0.0005, 0.01, 252))
    expected = float(returns.mean() / returns.std(ddof=0) * math.sqrt(252))
    assert abs(equity_curve_sharpe(returns) - expected) < 1e-12


def test_sortino_five_bar_golden():
    returns = pd.Series([0.02, -0.01, 0.03, -0.02, 0.01])

    mean = 3 / 500
    target_dd = 1e-2
    expected = mean / target_dd * math.sqrt(252)

    assert abs(_sortino(returns) - expected) < 1e-7


def test_vol_annual_golden():
    returns = pd.Series([0.01, -0.01, 0.0])
    var_pop = (0.01**2 + 0.01**2 + 0.0**2) / 3
    std_pop = math.sqrt(var_pop)
    expected = std_pop * math.sqrt(252)

    assert abs(_vol_annual(returns) - expected) < 1e-12


def test_cagr_linear_equity_one_year_golden():
    equity = pd.Series(np.linspace(100.0, 200.0, 253))
    assert abs(_cagr(equity) - 1.0) < 1e-12


def test_cagr_two_year_equity_golden():
    equity = pd.Series(np.linspace(100.0, 200.0, 505))
    years = (505 - 1) / 252
    expected = (200.0 / 100.0) ** (1.0 / years) - 1.0
    assert abs(_cagr(equity) - expected) < 1e-12


def test_cagr_decreasing_equity_is_negative():
    equity = pd.Series(np.linspace(200.0, 100.0, 252))
    assert _cagr(equity) < 0.0


def test_max_drawdown_peak_trough_golden():
    equity = pd.Series([100.0, 120.0, 90.0, 110.0, 80.0, 95.0])
    expected = -40.0 / 120.0

    assert abs(_max_drawdown(equity) - expected) < 1e-12


def test_max_drawdown_monotone_rising_is_zero():
    equity = pd.Series(np.linspace(100.0, 200.0, 50))
    assert _max_drawdown(equity) == 0.0


def test_max_drawdown_matches_empyrical_on_random_equity():
    import empyrical

    rng = np.random.default_rng(3)
    returns = pd.Series(rng.normal(0.0005, 0.01, 252))
    equity = pd.Series(
        np.concatenate([[100.0], 100.0 * np.cumprod(1.0 + returns.values)])
    )

    screener_mdd = _max_drawdown(equity)
    emp_mdd = empyrical.max_drawdown(returns)

    assert abs(screener_mdd - emp_mdd) < 1e-10


def test_cagr_of_wiped_out_equity_is_total_loss():
    equity = pd.Series(
        [100.0, 50.0, -10.0], index=pd.bdate_range("2024-01-01", periods=3)
    )
    assert _cagr(equity) == -1.0
    assert _calendar_cagr(equity) == -1.0


def test_calmar_matches_empyrical_oracle():
    import empyrical

    rng = np.random.default_rng(7)
    returns = pd.Series(rng.normal(0.001, 0.01, 252))
    equity = pd.Series(
        np.concatenate([[100.0], 100.0 * np.cumprod(1.0 + returns.values)])
    )

    screener = _calmar(equity)
    emp = empyrical.calmar_ratio(returns)
    assert abs(screener - emp) < 1e-9, f"_calmar {screener} != empyrical {emp}"


def test_calmar_returns_inf_when_no_drawdown():
    equity = pd.Series(np.linspace(100.0, 200.0, 252))
    assert _calmar(equity) == float("inf")


def test_bar_returns_pct_change_golden():
    equity = pd.Series([100.0, 110.0, 99.0])
    expected = [10.0 / 100.0, (99.0 - 110.0) / 110.0]
    result = bar_returns(equity).tolist()

    assert len(result) == 2
    assert abs(result[0] - expected[0]) < 1e-12
    assert abs(result[1] - expected[1]) < 1e-12
