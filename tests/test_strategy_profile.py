from __future__ import annotations

from datetime import date
from typing import get_type_hints

import pytest
from pydantic import ValidationError

from screener.backtester.models import BacktestConfig
from screener.backtester.signal_panel import (
    NON_PANEL_PROFILE_FIELDS,
    RUN_SCOPED_SIGNAL_PANEL_FIELDS,
    SIGNAL_PANEL_INPUT_FIELDS,
    SignalPanelInputs,
)
from screener.strategies.spec import (
    DEFAULT_STRATEGY_PROFILE,
    ExpressionStrategySpec,
    StrategyProfile,
    discover_plugins,
    registry,
    resolve_strategy_profile,
)


def _minimal_config() -> BacktestConfig:
    return BacktestConfig(
        market="us",
        as_of=date(2024, 6, 3),
        benchmark="SPY",
        entry_expr="close > 0",
        exit_expr=None,
        hold=5,
        stop_loss=None,
        take_profit=None,
        trailing_stop=None,
        slippage_bps=0.0,
        commission_bps=0.0,
        top=2,
        initial_capital=100_000.0,
    )


def _floored(profile: StrategyProfile, market: str = "us") -> StrategyProfile:
    from screener.markets import get_market

    venue = get_market(market)
    return profile.model_copy(
        update={
            "min_price": (
                venue.min_price if profile.min_price is None else profile.min_price
            ),
            "min_avg_dollar_volume": (
                venue.min_adv
                if profile.min_avg_dollar_volume is None
                else profile.min_avg_dollar_volume
            ),
        }
    )


def test_profile_fields_partition_signal_panel_inputs():
    gate_fields = frozenset(StrategyProfile.model_fields) - NON_PANEL_PROFILE_FIELDS
    assert not (gate_fields & RUN_SCOPED_SIGNAL_PANEL_FIELDS)
    assert gate_fields | RUN_SCOPED_SIGNAL_PANEL_FIELDS == SIGNAL_PANEL_INPUT_FIELDS
    assert NON_PANEL_PROFILE_FIELDS <= frozenset(StrategyProfile.model_fields)


def test_profile_annotations_match_signal_panel_inputs_field_for_field():
    panel_hints = get_type_hints(SignalPanelInputs)
    profile_hints = get_type_hints(StrategyProfile)
    inherited_rules = {"entry_expr", "exit_expr"}
    assert panel_hints["exit_expr"] == str | None
    assert profile_hints["entry_expr"] == str | None
    assert profile_hints["exit_expr"] == str | None
    skip = inherited_rules | set(NON_PANEL_PROFILE_FIELDS)
    for name in set(StrategyProfile.model_fields) - skip:
        assert profile_hints[name] == panel_hints[name], name


def test_profile_defaults_equal_backtest_config_effective_gates():
    inputs = SignalPanelInputs.from_config(_minimal_config())
    profile = StrategyProfile()
    assert profile.min_price == inputs.min_price
    assert profile.min_avg_dollar_volume == inputs.min_avg_dollar_volume
    assert profile.avg_dollar_volume_window == inputs.avg_dollar_volume_window
    assert profile.regime_filter == inputs.regime_filter
    assert profile.earnings_blackout_days == inputs.earnings_blackout_days
    assert profile.sector_neutral == inputs.sector_neutral


def test_default_profile_is_the_shared_baseline():
    assert DEFAULT_STRATEGY_PROFILE == StrategyProfile()
    assert resolve_strategy_profile(None, market="us") == _floored(
        DEFAULT_STRATEGY_PROFILE
    )


def test_spec_without_profile_resolves_to_default_unchanged():
    spec = ExpressionStrategySpec(name="no_profile", entry=" close > 0 ")

    assert spec.profile is None
    assert resolve_strategy_profile(spec, market="us") == _floored(
        DEFAULT_STRATEGY_PROFILE
    )


def test_attached_profile_wins_over_default_and_overrides_win_last():
    attached = StrategyProfile(min_price=10.0, sector_neutral=True)
    spec = ExpressionStrategySpec(
        name="with_profile", entry="close > 0", profile=attached
    )

    assert resolve_strategy_profile(spec, market="us") == _floored(attached)
    assert resolve_strategy_profile(spec, {"min_price": 99.0}, market="us") == _floored(
        StrategyProfile(min_price=99.0, sector_neutral=True)
    )
    assert resolve_strategy_profile(
        None, {"regime_filter": ("bull",)}, market="us"
    ) == _floored(StrategyProfile(regime_filter=("bull",)))


def test_override_rejects_unknown_keys_by_name():
    with pytest.raises(ValueError, match="min_price"):
        resolve_strategy_profile(None, {"minn_price": 5.0}, market="us")


def test_override_values_are_validated_by_the_model():
    with pytest.raises(ValidationError):
        resolve_strategy_profile(
            None, {"avg_dollar_volume_window": "not-an-int"}, market="us"
        )


def test_every_registered_expression_plugin_keeps_current_effective_defaults():
    discover_plugins()
    for name, spec in registry.items():
        if not isinstance(spec, ExpressionStrategySpec):
            continue
        resolved = resolve_strategy_profile(spec, market="us")
        gates = resolved.model_copy(
            update=dict.fromkeys(NON_PANEL_PROFILE_FIELDS, None)
        )
        assert gates == _floored(DEFAULT_STRATEGY_PROFILE), name


def test_only_strategies_with_a_tradingview_spelling_declare_a_prefilter():
    # ``momentum_12_1`` has a TradingView spelling but declares no prefilter:
    # ``Perf.Y > Perf.1M`` is calendar-anchored where the rule reads 21/252
    # session offsets, so it drops names the rule keeps (D21).
    from screener.criteria import registry as criteria_registry

    discover_plugins()
    declared = {
        name: resolve_strategy_profile(spec, market="us").tv_prefilter
        for name, spec in registry.items()
        if isinstance(spec, ExpressionStrategySpec)
        and resolve_strategy_profile(spec, market="us").tv_prefilter is not None
    }

    assert set(declared) == {"breakout"}
    for strategy_name, criterion in declared.items():
        assert criteria_registry.get_optional(criterion) is not None, strategy_name


def _rolling_request(**overrides):
    from screener.backtester.workflow import BacktestRequest

    values = dict(
        mode="rolling",
        context_obj=None,
        market="us",
        hold=20,
        top=10,
        entry_expr="close > 0",
        exit_expr=None,
        strategy_name=None,
        stop_loss=None,
        take_profit=None,
        trailing_stop=None,
        slippage_bps=0.0,
        commission_bps=0.0,
        cost_model="flat",
        initial_capital=100_000.0,
        benchmark=None,
        tickers="AAPL",
        universe_file=None,
        max_universe=0,
        min_price=None,
        min_avg_dollar_volume=None,
        adv_window=20,
        slippage_model="fixed",
        half_spread_bps=0.0,
        vol_impact_k=0.1,
        no_gap_fills=False,
        entry_order="moo",
        entry_limit_bps=None,
        partial_exit_args=(),
        price_adjustment="full",
        interval="1d",
        output_csv=False,
        report_path=None,
        open_report=False,
        sizing_rule="equal_slot",
        compounding=True,
        sizing_risk_pct=0.01,
        sizing_position_pct=0.1,
        sizing_atr_window=14,
        sizing_atr_multiple=2.0,
        sizing_vol_window=20,
        intraday_only=False,
    )
    values.update(overrides)
    return BacktestRequest(**values)


_PROBE_PROFILE = StrategyProfile(
    min_price=12.5,
    min_avg_dollar_volume=4_000_000.0,
    avg_dollar_volume_window=45,
    regime_filter=("spy_above_sma200",),
    earnings_blackout_days=4,
    sector_neutral=True,
)


@pytest.fixture
def probe_strategy():
    from screener.strategies.spec import register_expression_strategy

    discover_plugins()
    name = "profile_gate_probe"
    register_expression_strategy(
        name, entry="close > 0", exit=None, profile=_PROBE_PROFILE
    )
    try:
        yield name
    finally:
        registry.remove(name)


def test_the_backtest_resolves_the_gates_a_strategy_declares(probe_strategy):
    from screener.backtester.workflow import _effective_gates

    gates = _effective_gates(_rolling_request(strategy_name=probe_strategy))

    assert gates == _floored(_PROBE_PROFILE)


def test_a_typed_flag_wins_over_the_declared_gate(probe_strategy):
    from screener.backtester.workflow import _effective_gates

    gates = _effective_gates(
        _rolling_request(
            strategy_name=probe_strategy,
            min_price=3.0,
            adv_window=10,
            earnings_blackout_days=0,
        )
    )

    assert gates.min_price == 3.0
    assert gates.avg_dollar_volume_window == 10
    assert gates.earnings_blackout_days == 0
    assert gates.min_avg_dollar_volume == 4_000_000.0
    assert gates.sector_neutral is True


def test_a_typed_default_adv_window_wins_over_the_declared_gate(probe_strategy):
    from screener.backtester.workflow import _effective_gates

    gates = _effective_gates(
        _rolling_request(
            strategy_name=probe_strategy,
            adv_window=20,
            adv_window_was_explicit=True,
        )
    )

    assert gates.avg_dollar_volume_window == 20


def test_a_strategy_without_a_profile_keeps_the_effective_defaults():
    from screener.backtester.workflow import _effective_gates

    discover_plugins()
    assert _effective_gates(_rolling_request()) == _floored(DEFAULT_STRATEGY_PROFILE)
