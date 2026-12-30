from __future__ import annotations

import pytest

from screener.research.factor_demo import run_demo_backtest

_EXPECTED = [
    ("momentum_12_1", 2.613331, 0.378727, 30, {"MOMA", "MOMB", "WILD"}),
    ("low_volatility", 7.597750, 0.210954, 30, {"CALM", "MOMB", "STDY"}),
    ("mom_lowvol_combo", 5.416513, 0.328813, 30, {"MOMA", "MOMB", "STDY"}),
]

_BENCHMARK_RETURN = 0.104718


@pytest.mark.parametrize(
    "name,exp_sharpe,exp_total_return,exp_trades,exp_held", _EXPECTED
)
def test_strategy_report_metrics(
    name: str,
    exp_sharpe: float,
    exp_total_return: float,
    exp_trades: int,
    exp_held: set[str],
) -> None:
    result = run_demo_backtest(name)
    m = result.metrics
    assert m["trade_count"] == exp_trades
    assert m["sharpe"] == pytest.approx(exp_sharpe, rel=1e-4)
    assert m["total_return"] == pytest.approx(exp_total_return, rel=1e-4)
    assert m["benchmark_return"] == pytest.approx(_BENCHMARK_RETURN, rel=1e-4)
    assert m["total_return"] > m["benchmark_return"]
    assert {t.ticker for t in result.trades} == exp_held
