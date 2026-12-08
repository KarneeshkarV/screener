from __future__ import annotations

import pandas as pd
import pytest

from screener.garp import INDIA_THRESHOLDS, US_THRESHOLDS, _passes_garp, add_garp_score
from screener.scanner import _add_setup_score
from screener.scoring.components import log_percentile as _log_percentile


def _neutral_row(**overrides) -> dict:
    base = {
        "close": 100.0,
        "EMA5": 102.0,
        "EMA20": 100.0,
        "EMA100": 95.0,
        "EMA200": 90.0,
        "change": 2.5,
        "RSI": 60.0,
        "volume": 1_000_000.0,
        "market_cap_basic": 1_000_000_000.0,
    }
    base.update(overrides)
    return base


class TestLogPercentileMonotonicity:
    def test_strictly_increasing_input_yields_increasing_percentiles(self):
        series = pd.Series([1, 4, 9, 16, 25], dtype=float)
        result = _log_percentile(series)
        assert result.is_monotonic_increasing, (
            "log_percentile must be non-decreasing for sorted input"
        )
        diffs = result.diff().dropna()
        assert (diffs > 0).all(), (
            "log_percentile should be strictly increasing for distinct sorted input"
        )

    def test_single_value_returns_one(self):
        result = _log_percentile(pd.Series([42.0]))
        assert result.iloc[0] == pytest.approx(1.0, abs=1e-9)

    def test_negative_values_clipped_to_zero_before_log(self):
        series = pd.Series([-10.0, -5.0, -1.0])
        result = _log_percentile(series)
        assert result.iloc[0] == pytest.approx(result.iloc[1], abs=1e-9)
        assert result.iloc[1] == pytest.approx(result.iloc[2], abs=1e-9)

    def test_nan_fills_to_zero(self):
        series = pd.Series([float("nan"), 10.0])
        result = _log_percentile(series)
        assert result.iloc[0] == pytest.approx(0.0, abs=1e-9)


class TestRsiQuality:
    def _rsi_quality_single_row(self, rsi: float) -> float:
        df = pd.DataFrame([_neutral_row(RSI=rsi)])
        result = _add_setup_score(df)
        score = result["setup_score"].iloc[0]
        return (score - 82.5) / 10.0

    def test_rsi_60_quality_is_1(self):
        q = self._rsi_quality_single_row(60.0)
        assert q == pytest.approx(1.0, abs=1e-9)

    def test_rsi_20_quality_is_0(self):
        q = self._rsi_quality_single_row(20.0)
        assert q == pytest.approx(0.0, abs=1e-9)

    def test_rsi_40_quality_is_half(self):
        q = self._rsi_quality_single_row(40.0)
        assert q == pytest.approx(0.5, abs=1e-9)

    def test_rsi_100_quality_is_0(self):
        q = self._rsi_quality_single_row(100.0)
        assert q == pytest.approx(0.0, abs=1e-9)


class TestMomentum:
    def _momentum_single_row(self, change: float) -> float:
        df = pd.DataFrame([_neutral_row(change=change, RSI=60.0)])
        result = _add_setup_score(df)
        score = result["setup_score"].iloc[0]
        return (score - 85.0) / 15.0

    def test_change_10_momentum_is_1(self):
        m = self._momentum_single_row(10.0)
        assert m == pytest.approx(1.0, abs=1e-9)

    def test_change_neg5_momentum_is_0(self):
        m = self._momentum_single_row(-5.0)
        assert m == pytest.approx(0.0, abs=1e-9)

    def test_change_2p5_momentum_is_half(self):
        m = self._momentum_single_row(2.5)
        assert m == pytest.approx(0.5, abs=1e-9)

    def test_change_above_10_clips_to_1(self):
        m = self._momentum_single_row(20.0)
        assert m == pytest.approx(1.0, abs=1e-9)

    def test_change_below_neg5_clips_to_0(self):
        m = self._momentum_single_row(-20.0)
        assert m == pytest.approx(0.0, abs=1e-9)


class TestOverextensionPenalty:
    def _penalty_single_row(self, extension: float) -> float:
        ema20 = 100.0
        close = ema20 * (1.0 + extension)
        ema5 = close * 1.02
        ema100 = close * 0.95
        ema200 = close * 0.90
        df = pd.DataFrame(
            [
                {
                    "close": close,
                    "EMA5": ema5,
                    "EMA20": ema20,
                    "EMA100": ema100,
                    "EMA200": ema200,
                    "change": 2.5,
                    "RSI": 60.0,
                    "volume": 1_000_000.0,
                    "market_cap_basic": 1_000_000_000.0,
                }
            ]
        )
        result = _add_setup_score(df)
        score = result["setup_score"].iloc[0]
        return (92.5 - score) / 15.0

    def test_ext_0p12_penalty_is_0(self):
        p = self._penalty_single_row(0.12)
        assert p == pytest.approx(0.0, abs=1e-9)

    def test_ext_0p245_penalty_is_half(self):
        p = self._penalty_single_row(0.245)
        assert p == pytest.approx(0.5, abs=1e-9)

    def test_ext_0p37_penalty_is_1(self):
        p = self._penalty_single_row(0.37)
        assert p == pytest.approx(1.0, abs=1e-9)

    def test_ext_above_0p37_clips_at_1(self):
        p = self._penalty_single_row(0.50)
        assert p == pytest.approx(1.0, abs=1e-9)

    def test_ext_below_0p12_clips_at_0(self):
        p = self._penalty_single_row(0.05)
        assert p == pytest.approx(0.0, abs=1e-9)


class TestSetupScoreFullWeighting:
    def test_best_case_score_is_100(self):
        df = pd.DataFrame(
            [
                {
                    "close": 100.0,
                    "EMA5": 105.0,
                    "EMA20": 100.0,
                    "EMA100": 95.0,
                    "EMA200": 90.0,
                    "change": 10.0,
                    "RSI": 60.0,
                    "volume": 1_000_000.0,
                    "market_cap_basic": 1_000_000_000.0,
                }
            ]
        )
        result = _add_setup_score(df)
        score = result["setup_score"].iloc[0]
        assert score == pytest.approx(100.0, abs=0.01)

    def test_worst_case_score(self):
        df = pd.DataFrame(
            [
                {
                    "close": 150.0,
                    "EMA5": 155.0,
                    "EMA20": 100.0,
                    "EMA100": 95.0,
                    "EMA200": 90.0,
                    "change": -5.0,
                    "RSI": 20.0,
                    "volume": 1_000_000.0,
                    "market_cap_basic": 1_000_000_000.0,
                }
            ]
        )
        result = _add_setup_score(df)
        score = result["setup_score"].iloc[0]
        assert score == pytest.approx(60.0, abs=0.01)

    def test_weight_vector_matches_source(self):
        df_best = pd.DataFrame([_neutral_row(change=10.0, RSI=60.0)])
        df_norsi = pd.DataFrame([_neutral_row(change=10.0, RSI=20.0)])
        score_best = _add_setup_score(df_best)["setup_score"].iloc[0]
        score_norsi = _add_setup_score(df_norsi)["setup_score"].iloc[0]
        assert (score_best - score_norsi) == pytest.approx(10.0, abs=0.01)

        df_mom0 = pd.DataFrame([_neutral_row(change=-5.0, RSI=60.0)])
        score_mom0 = _add_setup_score(df_mom0)["setup_score"].iloc[0]
        assert (score_best - score_mom0) == pytest.approx(15.0, abs=0.01)

        df_ext = pd.DataFrame(
            [
                {
                    "close": 137.0,
                    "EMA5": 140.0,
                    "EMA20": 100.0,
                    "EMA100": 95.0,
                    "EMA200": 90.0,
                    "change": 10.0,
                    "RSI": 60.0,
                    "volume": 1_000_000.0,
                    "market_cap_basic": 1_000_000_000.0,
                }
            ]
        )
        score_ext = _add_setup_score(df_ext)["setup_score"].iloc[0]
        assert (score_best - score_ext) == pytest.approx(15.0, abs=0.01)


class TestGarpInvPeg:
    def _make_garp_df(self, pegs: list[float]) -> pd.DataFrame:
        n = len(pegs)
        return pd.DataFrame(
            {
                "peg": pegs,
                "eps_growth_5y": [10.0 * (i + 1) for i in range(n)],
                "sales_growth_5y": [10.0 * (i + 1) for i in range(n)],
                "roe_5y": [10.0 * (i + 1) for i in range(n)],
                "roce_or_roic": [10.0 * (i + 1) for i in range(n)],
                "quarterly_profit_growth": [10.0 * (i + 1) for i in range(n)],
            }
        )

    def test_inv_peg_four_values(self):
        pegs = [0.5, 1.0, 2.0, 4.0]
        df = self._make_garp_df(pegs)
        result = add_garp_score(df)
        result = result.set_index("peg")

        assert result.loc[0.5, "garp_score"] == pytest.approx(40.0, abs=0.01)

        assert result.loc[4.0, "garp_score"] == pytest.approx(70.0, abs=0.01)

        assert result.loc[1.0, "garp_score"] == pytest.approx(50.0, abs=0.01)

        assert result.loc[2.0, "garp_score"] == pytest.approx(60.0, abs=0.01)


class TestGarpNegativePeg:
    def _other_cols(self, n: int) -> dict:
        return {
            "eps_growth_5y": [10.0 * (i + 1) for i in range(n)],
            "sales_growth_5y": [10.0 * (i + 1) for i in range(n)],
            "roe_5y": [10.0 * (i + 1) for i in range(n)],
            "roce_or_roic": [10.0 * (i + 1) for i in range(n)],
            "quarterly_profit_growth": [10.0 * (i + 1) for i in range(n)],
        }

    def test_negative_peg_gets_zero_inv_peg(self):
        df = pd.DataFrame({"peg": [-1.0, 1.0, 2.0, 4.0], **self._other_cols(4)})
        result = add_garp_score(df).set_index("peg")
        assert result.loc[-1.0, "garp_score"] == pytest.approx(17.5, abs=0.01)

    def test_negative_peg_not_top_value_score(self):
        df = pd.DataFrame(
            [
                {
                    "peg": -2.0,
                    "eps_growth_5y": 10.0,
                    "sales_growth_5y": 10.0,
                    "roe_5y": 10.0,
                    "roce_or_roic": 10.0,
                    "quarterly_profit_growth": 10.0,
                },
                {
                    "peg": 0.5,
                    "eps_growth_5y": 30.0,
                    "sales_growth_5y": 30.0,
                    "roe_5y": 30.0,
                    "roce_or_roic": 30.0,
                    "quarterly_profit_growth": 30.0,
                },
            ]
        )
        result = add_garp_score(df).set_index("peg")
        assert result.loc[0.5, "garp_score"] > result.loc[-2.0, "garp_score"]
        assert result.loc[-2.0, "garp_score"] == pytest.approx(35.0, abs=0.01)


class TestGarpPctRank:
    def test_pct_rank_four_distinct_values(self):
        df = pd.DataFrame(
            {
                "peg": [1.0, 1.5, 2.0, 2.5],
                "eps_growth_5y": [5.0, 10.0, 20.0, 40.0],
                "sales_growth_5y": [5.0, 10.0, 20.0, 40.0],
                "roe_5y": [5.0, 10.0, 20.0, 40.0],
                "roce_or_roic": [5.0, 10.0, 20.0, 40.0],
                "quarterly_profit_growth": [5.0, 10.0, 20.0, 40.0],
            }
        )
        result = add_garp_score(df)
        result_sorted = result.sort_values("peg")
        assert result_sorted["garp_score"].iloc[0] == pytest.approx(40.0, abs=0.01)

        result_sorted = result.sort_values("peg", ascending=False)
        assert result_sorted["garp_score"].iloc[0] == pytest.approx(70.0, abs=0.01)


class TestGarpFullWeighting:
    def test_single_row_garp_score(self):
        df = pd.DataFrame(
            [
                {
                    "peg": 1.5,
                    "eps_growth_5y": 25.0,
                    "sales_growth_5y": 20.0,
                    "roe_5y": 18.0,
                    "roce_or_roic": 22.0,
                    "quarterly_profit_growth": 15.0,
                }
            ]
        )
        result = add_garp_score(df)
        assert result["garp_score"].iloc[0] == pytest.approx(70.0, abs=0.01)

    def test_two_row_best_row_score(self):
        df = pd.DataFrame(
            [
                {
                    "peg": 0.5,
                    "eps_growth_5y": 30.0,
                    "sales_growth_5y": 25.0,
                    "roe_5y": 20.0,
                    "roce_or_roic": 25.0,
                    "quarterly_profit_growth": 20.0,
                },
                {
                    "peg": 2.0,
                    "eps_growth_5y": 10.0,
                    "sales_growth_5y": 10.0,
                    "roe_5y": 10.0,
                    "roce_or_roic": 10.0,
                    "quarterly_profit_growth": 10.0,
                },
            ]
        )
        result = add_garp_score(df)
        best = result["garp_score"].max()
        assert best == pytest.approx(85.0, abs=0.01)

    def test_four_row_best_row_score(self):
        df = pd.DataFrame(
            [
                {
                    "peg": 0.5,
                    "eps_growth_5y": 40.0,
                    "sales_growth_5y": 40.0,
                    "roe_5y": 40.0,
                    "roce_or_roic": 40.0,
                    "quarterly_profit_growth": 40.0,
                },
                {
                    "peg": 1.0,
                    "eps_growth_5y": 30.0,
                    "sales_growth_5y": 30.0,
                    "roe_5y": 30.0,
                    "roce_or_roic": 30.0,
                    "quarterly_profit_growth": 30.0,
                },
                {
                    "peg": 2.0,
                    "eps_growth_5y": 20.0,
                    "sales_growth_5y": 20.0,
                    "roe_5y": 20.0,
                    "roce_or_roic": 20.0,
                    "quarterly_profit_growth": 20.0,
                },
                {
                    "peg": 4.0,
                    "eps_growth_5y": 10.0,
                    "sales_growth_5y": 10.0,
                    "roe_5y": 10.0,
                    "roce_or_roic": 10.0,
                    "quarterly_profit_growth": 10.0,
                },
            ]
        )
        result = add_garp_score(df)
        best = result["garp_score"].max()
        assert best == pytest.approx(92.5, abs=0.01)


class TestPassesGarp:
    def _passing_india_row(self) -> dict:
        return {
            "market_cap": 1001.0,
            "sales": 1001.0,
            "peg": 1.0,
            "sales_growth_5y": 16.0,
            "operating_profit_growth": 11.0,
            "eps_growth_5y": 13.0,
            "roe_5y": 16.0,
            "roce_or_roic": 16.0,
            "quarterly_profit_growth": 1.0,
        }

    def test_passing_row_passes_india(self):
        assert _passes_garp(self._passing_india_row(), INDIA_THRESHOLDS) is True

    def test_market_cap_at_min_fails(self):
        row = self._passing_india_row()
        row["market_cap"] = 1000.0
        assert _passes_garp(row, INDIA_THRESHOLDS) is False

    def test_market_cap_just_above_min_passes(self):
        row = self._passing_india_row()
        row["market_cap"] = 1000.01
        assert _passes_garp(row, INDIA_THRESHOLDS) is True

    def test_sales_at_min_fails(self):
        row = self._passing_india_row()
        row["sales"] = 1000.0
        assert _passes_garp(row, INDIA_THRESHOLDS) is False

    def test_peg_at_zero_fails(self):
        row = self._passing_india_row()
        row["peg"] = 0.0
        assert _passes_garp(row, INDIA_THRESHOLDS) is False

    def test_peg_negative_fails(self):
        row = self._passing_india_row()
        row["peg"] = -0.5
        assert _passes_garp(row, INDIA_THRESHOLDS) is False

    def test_peg_at_max_fails(self):
        row = self._passing_india_row()
        row["peg"] = 2.0
        assert _passes_garp(row, INDIA_THRESHOLDS) is False

    def test_peg_just_below_max_passes(self):
        row = self._passing_india_row()
        row["peg"] = 1.99
        assert _passes_garp(row, INDIA_THRESHOLDS) is True

    def test_sales_growth_at_min_fails(self):
        row = self._passing_india_row()
        row["sales_growth_5y"] = 15.0
        assert _passes_garp(row, INDIA_THRESHOLDS) is False

    def test_sales_growth_just_above_min_passes(self):
        row = self._passing_india_row()
        row["sales_growth_5y"] = 15.01
        assert _passes_garp(row, INDIA_THRESHOLDS) is True

    def test_operating_profit_growth_at_min_fails(self):
        row = self._passing_india_row()
        row["operating_profit_growth"] = 10.0
        assert _passes_garp(row, INDIA_THRESHOLDS) is False

    def test_eps_growth_at_min_fails(self):
        row = self._passing_india_row()
        row["eps_growth_5y"] = 12.0
        assert _passes_garp(row, INDIA_THRESHOLDS) is False

    def test_roe_at_min_fails(self):
        row = self._passing_india_row()
        row["roe_5y"] = 15.0
        assert _passes_garp(row, INDIA_THRESHOLDS) is False

    def test_roce_at_min_fails(self):
        row = self._passing_india_row()
        row["roce_or_roic"] = 15.0
        assert _passes_garp(row, INDIA_THRESHOLDS) is False

    def test_quarterly_profit_growth_zero_fails(self):
        row = self._passing_india_row()
        row["quarterly_profit_growth"] = 0.0
        assert _passes_garp(row, INDIA_THRESHOLDS) is False

    def test_quarterly_profit_growth_negative_fails(self):
        row = self._passing_india_row()
        row["quarterly_profit_growth"] = -1.0
        assert _passes_garp(row, INDIA_THRESHOLDS) is False

    def test_missing_required_field_fails(self):
        row = self._passing_india_row()
        row["peg"] = None
        assert _passes_garp(row, INDIA_THRESHOLDS) is False

    def test_us_thresholds_market_cap_min_is_1B(self):
        row = self._passing_india_row()
        row["market_cap"] = 999_999_999.0
        row["sales"] = 1_000_000_001.0
        assert _passes_garp(row, US_THRESHOLDS) is False

    def test_us_thresholds_passing_row(self):
        row = self._passing_india_row()
        row["market_cap"] = 1_000_000_001.0
        row["sales"] = 1_000_000_001.0
        assert _passes_garp(row, US_THRESHOLDS) is True
