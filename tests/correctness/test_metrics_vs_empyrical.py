from __future__ import annotations

import math

import empyrical
import numpy as np
import pandas as pd
import pytest
import scipy.stats

from screener.backtester.metrics import (
    _alpha_beta,
    _cagr,
    _max_drawdown,
    _sortino,
    _vol_annual,
    equity_curve_sharpe,
)


@pytest.fixture(scope="module")
def sample_returns() -> pd.Series:
    rng = np.random.default_rng(42)
    return pd.Series(rng.normal(loc=0.0005, scale=0.01, size=252))


@pytest.fixture(scope="module")
def sample_equity(sample_returns: pd.Series) -> pd.Series:
    values = np.concatenate([[100.0], 100.0 * np.cumprod(1.0 + sample_returns.values)])
    return pd.Series(values)


@pytest.fixture(scope="module")
def sample_bench(sample_returns: pd.Series) -> pd.Series:
    rng = np.random.default_rng(7)
    return pd.Series(rng.normal(loc=0.0003, scale=0.008, size=252))


def test_equity_curve_sharpe_exceeds_empyrical_by_sqrt_n_over_n_minus_1(
    sample_returns: pd.Series,
):
    N = len(sample_returns)
    screener = equity_curve_sharpe(sample_returns)
    emp = empyrical.sharpe_ratio(sample_returns, period="daily")
    expected_ratio = math.sqrt(N / (N - 1))

    assert screener > emp, "screener Sharpe (ddof=0) must exceed empyrical (ddof=1)"
    assert abs(screener / emp - expected_ratio) < 1e-10, (
        f"Ratio {screener / emp} != sqrt(N/(N-1)) = {expected_ratio}"
    )


def test_equity_curve_sharpe_reconciliation_is_exact_across_sizes():
    rng = np.random.default_rng(0)
    for N in (50, 126, 252, 504):
        rets = pd.Series(rng.normal(0.0005, 0.01, N))
        screener = equity_curve_sharpe(rets)
        emp = empyrical.sharpe_ratio(rets, period="daily")
        if emp == 0:
            continue
        assert abs(screener / emp - math.sqrt(N / (N - 1))) < 1e-10, (
            f"N={N}: ratio {screener / emp} != {math.sqrt(N / (N - 1))}"
        )


def test_vol_annual_less_than_empyrical_by_sqrt_n_minus_1_over_n(
    sample_returns: pd.Series,
):
    N = len(sample_returns)
    screener = _vol_annual(sample_returns)
    emp = empyrical.annual_volatility(sample_returns)
    expected_ratio = math.sqrt((N - 1) / N)

    assert screener < emp, (
        "screener vol (ddof=0) must be smaller than empyrical (ddof=1)"
    )
    assert abs(screener / emp - expected_ratio) < 1e-10, (
        f"Ratio {screener / emp} != sqrt((N-1)/N) = {expected_ratio}"
    )


def test_cagr_screener_uses_elapsed_periods_formula(sample_equity: pd.Series):
    start = float(sample_equity.iloc[0])
    end = float(sample_equity.iloc[-1])
    years = (len(sample_equity) - 1) / 252
    expected = (end / start) ** (1.0 / years) - 1.0

    screener = _cagr(sample_equity)
    assert abs(screener - expected) < 1e-12, (
        f"screener CAGR {screener} != elapsed-periods formula {expected}"
    )


def test_cagr_matches_empyrical_after_off_by_one_fix(
    sample_equity: pd.Series, sample_returns: pd.Series
):
    assert len(sample_equity) == len(sample_returns) + 1, (
        "Fixture invariant: equity must have exactly one more bar than returns"
    )
    screener = _cagr(sample_equity)
    emp = empyrical.cagr(sample_returns)

    assert abs(screener - emp) < 1e-9, (
        f"screener CAGR {screener} != empyrical {emp} (diff {abs(screener - emp):.2e})"
    )

    start = float(sample_equity.iloc[0])
    end = float(sample_equity.iloc[-1])
    years = (len(sample_equity) - 1) / 252
    screener_formula = (end / start) ** (1.0 / years) - 1.0
    assert abs(screener - screener_formula) < 1e-12


def test_sortino_matches_empyrical(sample_returns: pd.Series):
    screener = _sortino(sample_returns)
    emp = empyrical.sortino_ratio(sample_returns, period="daily")

    assert abs(screener - emp) < 1e-9, (
        f"screener Sortino {screener} != empyrical {emp} "
        f"(diff {abs(screener - emp):.2e})"
    )

    rms_denominator = float(np.sqrt(np.mean(np.minimum(sample_returns.values, 0) ** 2)))
    hand_sortino = float(sample_returns.mean() / rms_denominator * math.sqrt(252))
    assert abs(screener - hand_sortino) < 1e-10, (
        f"screener Sortino {screener} != RMS-downside formula {hand_sortino}"
    )


def test_beta_matches_empyrical_and_scipy(
    sample_returns: pd.Series, sample_bench: pd.Series
):
    _, screener_beta = _alpha_beta(sample_returns, sample_bench)
    emp_beta = empyrical.beta(sample_returns, sample_bench)
    scipy_result = scipy.stats.linregress(sample_bench.values, sample_returns.values)

    assert abs(screener_beta - emp_beta) < 1e-10, (
        f"Beta vs empyrical: {screener_beta} != {emp_beta}"
    )
    assert abs(screener_beta - scipy_result.slope) < 1e-10, (
        f"Beta vs scipy slope: {screener_beta} != {scipy_result.slope}"
    )


def test_alpha_screener_is_geometric_annualization(
    sample_returns: pd.Series, sample_bench: pd.Series
):
    screener_alpha, _ = _alpha_beta(sample_returns, sample_bench)
    emp_alpha = empyrical.alpha(sample_returns, sample_bench, period="daily")
    scipy_result = scipy.stats.linregress(sample_bench.values, sample_returns.values)

    daily_intercept = scipy_result.intercept

    geometric_alpha = (1.0 + daily_intercept) ** 252 - 1.0
    assert abs(screener_alpha - geometric_alpha) < 1e-10, (
        f"screener alpha {screener_alpha} != geometric formula {geometric_alpha}"
    )

    assert abs(screener_alpha - emp_alpha) < 1e-6, (
        f"screener alpha {screener_alpha} != empyrical {emp_alpha}"
    )


def test_max_drawdown_matches_empyrical(
    sample_equity: pd.Series, sample_returns: pd.Series
):
    screener = _max_drawdown(sample_equity)
    emp = empyrical.max_drawdown(sample_returns)

    assert abs(screener - emp) < 1e-10, (
        f"max drawdown mismatch: screener {screener} vs empyrical {emp}"
    )
