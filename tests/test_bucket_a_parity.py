from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from screener.strategies.plugins.ma_cross import strat_ma_cross
from screener.strategies.plugins.ma_cross_regime import strat_ma_cross_regime
from screener.strategies.plugins.macd_oscillator import strat_macd_oscillator
from screener.strategies.plugins.rsi_ema import strat_rsi_ema
from screener.strategies.plugins.rsi_reversion import strat_rsi_reversion
from screener.strategies.registry import STRATEGIES

CASES = {
    "macd_oscillator": (strat_macd_oscillator, 21),
    "rsi_reversion": (strat_rsi_reversion, 14),
    "ma_cross": (strat_ma_cross, 20),
    "ma_cross_regime": (strat_ma_cross_regime, 600),
    "rsi_ema": (strat_rsi_ema, 600),
}


def _ohlcv(n: int = 1400) -> pd.DataFrame:
    dates = pd.date_range("2018-01-01", periods=n, freq="D")
    x = np.linspace(0, 60, n)
    close = 100 + np.linspace(0, 120, n) + np.sin(x) * 14 + np.sin(x * 3.7) * 5
    return pd.DataFrame(
        {
            "date": dates,
            "open": close + np.sin(x / 2) * 0.5,
            "high": close + 1.5,
            "low": close - 1.5,
            "close": close,
            "adj_close": close,
            "volume": np.full(n, 10_000.0),
        }
    )


def _as_tuples(trades) -> list[tuple]:
    return [
        (t.entry_idx, t.exit_idx, round(t.entry_px, 9), round(t.exit_px, 9))
        for t in trades
    ]


@pytest.mark.parametrize("name", sorted(CASES))
def test_expression_reproduces_the_original_body(name: str) -> None:
    reference, warmup = CASES[name]
    df = _ohlcv()

    expected = _as_tuples(reference(df))
    actual = _as_tuples(STRATEGIES[name](df))

    assert expected, f"{name}: reference body produced no trades on the fixture"

    settled_expected = [t for t in expected if t[0] >= warmup]
    settled_actual = [t for t in actual if t[0] >= warmup]
    assert settled_actual == settled_expected
    assert settled_expected, f"{name}: no trades survive the {warmup}-bar warm-up"


@pytest.mark.parametrize("name", sorted(CASES))
def test_only_the_pine_side_suppresses_warmup_signals(name: str) -> None:
    reference, warmup = CASES[name]
    df = _ohlcv()

    early_expected = {t[0] for t in _as_tuples(reference(df)) if t[0] < warmup}
    early_actual = {t[0] for t in _as_tuples(STRATEGIES[name](df)) if t[0] < warmup}

    assert early_actual <= early_expected


def test_converted_names_are_in_both_views() -> None:
    from screener.strategies.expressions import NAMED_STRATEGIES

    for name in CASES:
        assert name in NAMED_STRATEGIES, name
        assert name in STRATEGIES, name
