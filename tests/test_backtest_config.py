from datetime import date

import pytest
from pydantic import ValidationError

from screener.backtester.models import BacktestConfig
from screener.backtester.slippage import FixedBpsSlippage


def _config() -> BacktestConfig:
    return BacktestConfig(
        market="america",
        as_of=date(2025, 1, 31),
        benchmark="SPY",
        tickers=("AAPL", "MSFT"),
        max_universe=50,
        strategy_name="momentum",
        entry_expr="close > sma(close, 20)",
        exit_expr=None,
        interval="1h",
        price_adjustment="splits_only",
        hold=10,
        stop_loss=0.08,
        take_profit=0.2,
        trailing_stop=None,
        slippage_bps=5.0,
        commission_bps=1.0,
        top=5,
        initial_capital=100_000.0,
    )


def test_flat_slippage_bps_builds_the_fixed_model() -> None:
    config = _config()

    assert isinstance(config.slippage_model, FixedBpsSlippage)
    assert config.slippage_model.bps == 5.0


def _flat_dict() -> dict:
    return _config().model_dump(exclude={"slippage_model"})


def test_interval_validation() -> None:
    with pytest.raises(ValidationError, match="unsupported interval"):
        BacktestConfig.model_validate({**_flat_dict(), "interval": "2h"})


def test_risk_free_rate_rejects_invalid() -> None:
    assert (
        BacktestConfig.model_validate(
            {**_flat_dict(), "risk_free_rate": 0.06}
        ).risk_free_rate
        == 0.06
    )
    with pytest.raises(ValidationError):
        BacktestConfig.model_validate({**_flat_dict(), "risk_free_rate": -0.01})
    with pytest.raises(ValidationError):
        BacktestConfig.model_validate({**_flat_dict(), "risk_free_rate": float("nan")})


def test_hold_below_one_is_rejected() -> None:
    for value in (0, -5):
        with pytest.raises(ValidationError, match="greater than or equal to 1"):
            BacktestConfig.model_validate({**_flat_dict(), "hold": value})


def test_hold_of_one_is_the_lower_bound() -> None:
    assert BacktestConfig.model_validate({**_flat_dict(), "hold": 1}).hold == 1


def test_unknown_flat_field_is_rejected() -> None:
    with pytest.raises(ValidationError, match="bogus_flat_field"):
        BacktestConfig.model_validate({**_flat_dict(), "bogus_flat_field": True})
