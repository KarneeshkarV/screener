from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from screener.backtester.metrics import (
    _alpha_beta,
    _cagr,
    _calmar,
    bar_returns,
    _dsr,
    _max_drawdown,
    _psr,
    _sortino,
    _vol_annual,
    compute_metrics,
    deflated_sharpe,
    equity_curve_sharpe,
)


def test_equity_curve_sharpe_empty_returns_zero():
    assert equity_curve_sharpe(pd.Series(dtype=float)) == 0.0


def test_sortino_empty_returns_zero():
    assert _sortino(pd.Series(dtype=float)) == 0.0


def test_vol_annual_empty_returns_zero():
    assert _vol_annual(pd.Series(dtype=float)) == 0.0


def test_cagr_empty_returns_zero():
    assert _cagr(pd.Series(dtype=float)) == 0.0


def test_max_drawdown_empty_returns_zero():
    assert _max_drawdown(pd.Series(dtype=float)) == 0.0


def test_calmar_empty_returns_zero():
    assert _calmar(pd.Series(dtype=float)) == 0.0


def test_bar_returns_empty_is_empty():
    result = bar_returns(pd.Series(dtype=float))
    assert isinstance(result, pd.Series)
    assert result.empty


def test_alpha_beta_empty_returns_zeros():
    empty = pd.Series(dtype=float)
    alpha, beta = _alpha_beta(empty, empty)
    assert alpha == 0.0
    assert beta == 0.0


def test_psr_empty_returns_zero():
    assert _psr(pd.Series(dtype=float)) == 0.0


def test_cagr_single_element_equity_returns_zero():
    assert _cagr(pd.Series([100.0])) == 0.0


def test_calmar_single_element_equity_returns_zero():
    assert _calmar(pd.Series([100.0])) == 0.0


def test_bar_returns_single_element_is_empty():
    result = bar_returns(pd.Series([100.0]))
    assert result.empty


def test_alpha_beta_single_aligned_row_returns_zeros():
    alpha, beta = _alpha_beta(
        pd.Series([0.01], index=[0]),
        pd.Series([0.02], index=[0]),
    )
    assert alpha == 0.0
    assert beta == 0.0


def test_equity_curve_sharpe_all_zero_returns_zero():
    zeros = pd.Series([0.0] * 10)
    assert equity_curve_sharpe(zeros) == 0.0


def test_sortino_all_zero_no_downside_returns_zero():
    zeros = pd.Series([0.0] * 10)
    assert _sortino(zeros) == 0.0


def test_vol_annual_all_zero_is_zero():
    zeros = pd.Series([0.0] * 10)
    assert _vol_annual(zeros) == 0.0


def test_psr_all_zero_short_returns_zero():
    assert _psr(pd.Series([0.0] * 25)) == 0.0


def test_psr_all_zero_long():
    result = _psr(pd.Series([0.0] * 30))
    assert abs(result - 0.5) < 1e-9


def test_sortino_all_positive_returns_inf():
    all_pos = pd.Series([0.005, 0.01, 0.015, 0.02, 0.025])
    assert _sortino(all_pos) == float("inf")


def test_sortino_single_negative_computes_correctly():
    one_neg = pd.Series([0.01, 0.02, -0.005, 0.015])
    assert abs(_sortino(one_neg) - 63.49803146555016) < 1e-9


def test_sortino_two_equal_negatives_zero_std_returns_zero():
    returns = pd.Series([0.01, -0.005, -0.005, 0.02])
    assert abs(_sortino(returns) - 22.449944320643652) < 1e-9


def test_max_drawdown_constant_equity_is_zero():
    equity = pd.Series([100.0] * 20)
    assert _max_drawdown(equity) == 0.0


def test_cagr_constant_equity_is_zero():
    equity = pd.Series([100.0] * 10)
    assert _cagr(equity) == 0.0


def test_calmar_constant_equity_is_zero():
    equity = pd.Series([100.0] * 10)
    assert _calmar(equity) == 0.0


def test_bar_returns_constant_equity_all_zeros():
    equity = pd.Series([100.0] * 5)
    result = bar_returns(equity)
    assert len(result) == 4
    assert (result == 0.0).all()


def test_psr_returns_zero_when_len_less_than_30():
    rng = np.random.default_rng(0)
    for n in (0, 1, 10, 25, 29):
        series = pd.Series(rng.normal(0.001, 0.01, n) if n > 0 else [], dtype=float)
        assert _psr(series) == 0.0, f"PSR(len={n}) should be 0.0"


def test_psr_nonzero_when_len_equals_30():
    rng = np.random.default_rng(1)
    series = pd.Series(rng.normal(0.001, 0.01, 30))
    result = _psr(series)
    assert 0.0 < result < 1.0


def test_dsr_n_trials_1_equals_psr_zero_benchmark():
    rng = np.random.default_rng(2)
    series = pd.Series(rng.normal(0.001, 0.01, 252))
    assert _dsr(series, n_trials=1) == _psr(series, 0.0)


def test_dsr_n_trials_0_rejected():
    rng = np.random.default_rng(2)
    series = pd.Series(rng.normal(0.001, 0.01, 252))
    with pytest.raises(ValueError, match="n_trials must be an int >= 1"):
        _dsr(series, n_trials=0)


def test_dsr_n_trials_bool_rejected():
    rng = np.random.default_rng(2)
    series = pd.Series(rng.normal(0.001, 0.01, 252))
    with pytest.raises(ValueError, match="n_trials must be an int >= 1"):
        _dsr(series, n_trials=True)


def test_dsr_n_trials_greater_than_1_uses_higher_benchmark():
    rng = np.random.default_rng(2)
    series = pd.Series(rng.normal(0.001, 0.01, 252))
    psr = _psr(series, 0.0)
    dsr = _dsr(series, n_trials=10, sr_trial_std_annual=0.5)
    assert dsr < psr


def test_dsr_n_trials_greater_than_1_without_dispersion_is_nan():
    rng = np.random.default_rng(2)
    series = pd.Series(rng.normal(0.001, 0.01, 252))
    dsr = _dsr(series, n_trials=10)
    assert dsr != dsr


def _equity(n: int = 260, seed: int = 3) -> pd.Series:
    rng = np.random.default_rng(seed)
    returns = rng.normal(0.001, 0.01, n)
    return pd.Series(100_000.0 * np.cumprod(1.0 + returns))


def test_compute_metrics_omits_dsr_for_a_single_trial():
    equity = _equity()
    metrics = compute_metrics(equity, pd.Series(dtype=float), [], slot_count=1)

    assert "dsr" not in metrics
    assert "dsr_trials" not in metrics
    assert metrics["psr"] == _psr(bar_returns(equity), 0.0)


def test_compute_metrics_deflates_dsr_below_psr_for_many_trials():
    equity = _equity()
    metrics = compute_metrics(
        equity,
        pd.Series(dtype=float),
        [],
        slot_count=1,
        n_trials=64,
        sr_trial_std_annual=0.5,
    )

    assert metrics["dsr_trials"] == 64
    assert metrics["dsr"] == deflated_sharpe(equity, n_trials=64)
    assert metrics["dsr"] < metrics["psr"]


def test_compute_metrics_psr_is_identical_with_and_without_trials():
    equity = _equity()
    single = compute_metrics(equity, pd.Series(dtype=float), [], slot_count=1)
    searched = compute_metrics(
        equity, pd.Series(dtype=float), [], slot_count=1, n_trials=25
    )

    assert searched["psr"] == single["psr"]
    assert searched["sharpe"] == single["sharpe"]


def test_deflated_sharpe_helper_matches_dsr_on_the_curve_returns():
    equity = _equity()

    assert deflated_sharpe(equity, n_trials=12) == _dsr(
        bar_returns(equity), 12, sr_trial_std_annual=0.5
    )
    assert deflated_sharpe(equity, n_trials=1) == _psr(bar_returns(equity), 0.0)


def test_cagr_nonpositive_start_returns_zero():
    equity_zero_start = pd.Series([0.0, 100.0, 110.0])
    assert _cagr(equity_zero_start) == 0.0


def test_alpha_beta_constant_benchmark_returns_zeros():
    returns = pd.Series([0.01, 0.02, -0.01, 0.0, 0.03])
    const_bench = pd.Series([0.005] * 5)
    alpha, beta = _alpha_beta(returns, const_bench)
    assert alpha == 0.0
    assert beta == 0.0


def test_alpha_beta_extreme_intercept_handles_overflow_explicitly() -> None:
    returns = pd.Series([100.0, 100.0], index=pd.date_range("2024-01-01", periods=2))
    benchmark = pd.Series([-1.0, 1.0], index=returns.index)

    with np.errstate(over="raise", invalid="raise"):
        alpha, beta = _alpha_beta(returns, benchmark)

    assert alpha == float("inf")
    assert beta == 0.0


def test_alpha_beta_non_overlapping_indices_returns_zeros():
    returns = pd.Series([0.01, 0.02], index=[0, 1])
    bench = pd.Series([0.01, 0.02], index=[2, 3])
    alpha, beta = _alpha_beta(returns, bench)
    assert alpha == 0.0
    assert beta == 0.0
