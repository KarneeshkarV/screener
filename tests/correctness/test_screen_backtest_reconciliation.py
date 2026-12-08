from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date

import numpy as np
import pandas as pd
import pytest

from screener.backtester.models import BacktestConfig
from screener.backtester.price_panel import (
    PricePanel,
    PricePanelInputs,
    build_price_panel,
)
from screener.backtester.rolling_candidates import _candidate_rows_for_day
from screener.backtester.cli_common import ADV_WINDOW_DEFAULT
from screener.backtester.workflow import BacktestRequest, resolve_rolling_gates
from screener.backtester.rolling_simulation import prepare_rolling_backtest
from screener.backtester.signal_panel import (
    RUN_SCOPED_SIGNAL_PANEL_FIELDS,
    SIGNAL_PANEL_INPUT_FIELDS,
    DayCandidates,
    SignalPanelInputs,
    SignalProgram,
    build_day_candidates,
    build_signal_panel,
    day_candidates_from_panel,
    parse_signal_program,
)
from screener.gate_options import gate_overrides
from screener.screen_candidates import ScreenStrategy, resolve_screen_gates
from screener.criteria import registry as criteria_registry
from screener.strategies.spec import (
    ExpressionStrategySpec,
    StrategyProfile,
    StrategySpec,
    discover_plugins,
    registry as strategy_registry,
    resolve_strategy_profile,
)
from tests.conftest import StubPriceFetcher


_MARKET = "us"
_BENCHMARK = "SPY"
_TICKERS = (
    "AAA",
    "BBB",
    "CCC",
    "DDD",
    "EEE",
    "FFF",
    "GGG",
    "HHH",
    "III",
    "JJJ",
    "KKK",
    "LLL",
)
_BAR_COUNT = 900
_WINDOW_BARS = 60
_AS_OF_OFFSET = 30


def _fixture_bars(seed: int, dates: pd.DatetimeIndex) -> pd.DataFrame:
    rng = np.random.default_rng(1000 + seed)
    n = len(dates)
    drift = 0.0012 - 0.0004 * (seed % 5)
    vol = 0.010 + 0.004 * (seed % 3)
    returns = rng.normal(drift, vol, n)
    close = 50.0 * (1.0 + seed * 0.1) * np.exp(np.cumsum(returns))
    openp = np.concatenate(([close[0]], close[:-1]))
    high = np.maximum(openp, close) * (1.0 + rng.uniform(0.001, 0.008, n))
    low = np.minimum(openp, close) * (1.0 - rng.uniform(0.001, 0.008, n))
    volume = rng.uniform(500_000.0, 3_000_000.0, n) * (1.0 + 0.1 * seed)
    return pd.DataFrame(
        {
            "open": openp,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
        },
        index=dates,
    )


@pytest.fixture(scope="module")
def fixture_panel() -> dict[str, pd.DataFrame]:
    dates = pd.bdate_range("2019-01-01", periods=_BAR_COUNT)
    bars = {tv: _fixture_bars(i, dates) for i, tv in enumerate(_TICKERS)}
    bars[_BENCHMARK] = _fixture_bars(len(_TICKERS), dates)
    return bars


@pytest.fixture(scope="module")
def fetcher(fixture_panel: dict[str, pd.DataFrame]) -> StubPriceFetcher:
    return StubPriceFetcher(fixture_panel)


@pytest.fixture(scope="module")
def window(fixture_panel: dict[str, pd.DataFrame]) -> tuple[date, date, pd.Timestamp]:
    index = fixture_panel[_TICKERS[0]].index
    return (
        index[-_WINDOW_BARS].date(),
        index[-1].date(),
        pd.Timestamp(index[-_AS_OF_OFFSET]),
    )


def _registered_specs() -> list[tuple[str, StrategySpec]]:
    discover_plugins()
    return sorted(strategy_registry.items())


_SPECS = _registered_specs()
_EXPRESSION_SPECS = [
    pytest.param(spec, id=name) for name, spec in _SPECS if spec.kind == "expression"
]
_CALLABLE_NAMES = [name for name, spec in _SPECS if spec.kind == "callable"]

assert len(_EXPRESSION_SPECS) >= 30, "expression-strategy sweep shrank unexpectedly"


def _gate_values(spec: ExpressionStrategySpec) -> dict[str, object]:
    profile = resolve_strategy_profile(spec, market=_MARKET)
    run_scoped: dict[str, object] = {
        "market": _MARKET,
        "membership_added": (),
        "membership_windows": (),
        "dynamic_universe_size": None,
        "dynamic_universe_lookback": 60,
        "dynamic_universe_rebalance": "monthly",
    }
    values: dict[str, object] = {}
    for field in sorted(SIGNAL_PANEL_INPUT_FIELDS):
        if field in RUN_SCOPED_SIGNAL_PANEL_FIELDS:
            values[field] = run_scoped[field]
        else:
            values[field] = getattr(profile, field)
    values["entry_expr"] = profile.entry_expr or spec.entry
    values["exit_expr"] = profile.exit_expr or spec.exit
    return values


@dataclass(frozen=True)
class _ScreenSide:
    inputs: SignalPanelInputs
    program: SignalProgram
    panel: PricePanel
    start_ts: pd.Timestamp
    end_ts: pd.Timestamp
    warnings: list[str]


def _backtest_config(spec: ExpressionStrategySpec, as_of: date) -> BacktestConfig:
    return BacktestConfig(
        **_gate_values(spec),
        as_of=as_of,
        benchmark=_BENCHMARK,
        tickers=_TICKERS,
        strategy_name=spec.name,
        hold=5,
        top=5,
        stop_loss=None,
        take_profit=None,
        trailing_stop=None,
        slippage_bps=0.0,
        commission_bps=0.0,
        initial_capital=100_000.0,
    )


def _screen_panel(
    spec: ExpressionStrategySpec,
    fetcher: StubPriceFetcher,
    start_date: date,
    end_date: date,
    as_of: pd.Timestamp,
) -> _ScreenSide:
    cfg = _backtest_config(spec, as_of.date())
    inputs = SignalPanelInputs(**_gate_values(spec))
    program = parse_signal_program(inputs)
    start_ts = pd.Timestamp(start_date).normalize()
    end_ts = pd.Timestamp(end_date).normalize()
    warnings: list[str] = []
    panel = build_price_panel(
        PricePanelInputs.from_config(cfg),
        fetcher,
        entry_ast=program.entry_ast,
        exit_ast=program.exit_ast,
        lookback=program.lookback,
        start_ts=start_ts,
        end_ts=end_ts,
        warnings=warnings,
    )
    return _ScreenSide(
        inputs=inputs,
        program=program,
        panel=panel,
        start_ts=start_ts,
        end_ts=end_ts,
        warnings=warnings,
    )


def _screen_candidates(
    spec: ExpressionStrategySpec,
    fetcher: StubPriceFetcher,
    start_date: date,
    end_date: date,
    as_of: pd.Timestamp,
) -> DayCandidates:
    side = _screen_panel(spec, fetcher, start_date, end_date, as_of)
    return build_day_candidates(
        side.inputs,
        side.panel,
        program=side.program,
        as_of=as_of,
        start_ts=side.start_ts,
        end_ts=side.end_ts,
        warnings=side.warnings,
    )


def _rolling_candidate_rows(
    spec: ExpressionStrategySpec,
    fetcher: StubPriceFetcher,
    start_date: date,
    end_date: date,
    as_of: pd.Timestamp,
) -> list[dict]:
    prepared = prepare_rolling_backtest(
        _backtest_config(spec, as_of.date()),
        fetcher,
        start_date=start_date,
        end_date=end_date,
    )
    matrices = prepared.candidate_matrices
    if matrices is None:
        return []
    rows, _ = _candidate_rows_for_day(as_of, matrices, exclude=set(), limit=None)
    return list(rows)


@pytest.mark.parametrize("spec", _EXPRESSION_SPECS)
def test_screen_candidates_equal_the_rolling_engine(
    spec: ExpressionStrategySpec,
    fetcher: StubPriceFetcher,
    window: tuple[date, date, pd.Timestamp],
    sweep_record: dict[str, set[str]],
) -> None:
    start_date, end_date, as_of = window
    expected = _rolling_candidate_rows(spec, fetcher, start_date, end_date, as_of)
    day = _screen_candidates(spec, fetcher, start_date, end_date, as_of)

    sweep_record["ran"].add(spec.name)
    assert day.as_of == as_of
    assert [c.ticker for c in day.candidates] == [str(r["ticker"]) for r in expected]
    for got, want in zip(day.candidates, expected, strict=True):
        assert got.rank == want["rank"]
        assert got.role == want["role"]
        assert got.signal_idx == want["signal_idx"]
        assert got.as_of_close == pytest.approx(want["as_of_close"])
        assert got.as_of_volume == pytest.approx(want["as_of_volume"])
        assert got.as_of_dollar_vol == pytest.approx(want["as_of_dollar_vol"])
    if day.candidates:
        sweep_record["non_empty"].add(spec.name)


@pytest.fixture(scope="module")
def sweep_record() -> dict[str, set[str]]:
    return {"ran": set(), "non_empty": set()}


def test_the_fixture_makes_the_equality_sweep_non_vacuous(
    sweep_record: dict[str, set[str]],
) -> None:
    if len(sweep_record["ran"]) < len(_EXPRESSION_SPECS):
        pytest.skip("equality sweep was filtered; the record is incomplete")
    assert len(sweep_record["non_empty"]) >= 12, (
        "the fixture panel produced candidates for only "
        f"{sorted(sweep_record['non_empty'])}; the equality sweep is near-vacuous"
    )


def test_callable_strategies_are_skipped_by_kind_not_by_name() -> None:
    assert _CALLABLE_NAMES, "the callable escape hatch is untested if none exist"
    for name in _CALLABLE_NAMES:
        assert not isinstance(strategy_registry.get(name), ExpressionStrategySpec)


def _snapshot_row(bars: pd.DataFrame, as_of: pd.Timestamp) -> dict[str, float]:
    history = bars.loc[bars.index <= as_of]
    close = history["close"].astype(float)

    def _calendar_return(offset: pd.DateOffset) -> float:
        anchor = close.loc[close.index <= as_of - offset]
        if anchor.empty:
            return float("nan")
        return float(close.iloc[-1] / anchor.iloc[-1] - 1.0)

    return {
        "close": float(close.iloc[-1]),
        "volume": float(history["volume"].iloc[-1]),
        "average_volume_10d_calc": float(history["volume"].iloc[-10:].mean()),
        "price_52_week_high": float(history["high"].iloc[-252:].max()),
        "price_52_week_low": float(history["low"].iloc[-252:].min()),
        "SMA50": float(close.iloc[-50:].mean()),
        "SMA150": float(close.iloc[-150:].mean()),
        "SMA200": float(close.iloc[-200:].mean()),
        "Perf.Y": _calendar_return(pd.DateOffset(years=1)),
        "Perf.1M": _calendar_return(pd.DateOffset(months=1)),
    }


def _resolve_operand(row: dict[str, float], operand: object) -> float:
    if isinstance(operand, str):
        if operand not in row:
            raise KeyError(f"prefilter reads unmodelled snapshot column {operand!r}")
        return row[operand]
    return float(operand)


def _passes_filter(row: dict[str, float], filt: dict) -> bool:
    operation = filt["operation"]
    left = _resolve_operand(row, filt["left"])
    right = filt["right"]
    if operation == "greater":
        return left > _resolve_operand(row, right)
    if operation == "above%":
        column, pct = right
        return left >= _resolve_operand(row, column) * float(pct)
    raise NotImplementedError(
        f"prefilter operation {operation!r} is not modelled by this test; "
        "add it here rather than letting the filter go un-evaluated"
    )


def _prefilter_survivors(
    criterion_name: str, snapshots: dict[str, dict[str, float]]
) -> set[str]:
    filters = criteria_registry.get(criterion_name)()
    return {
        ticker
        for ticker, row in snapshots.items()
        if all(_passes_filter(row, dict(f)) for f in filters)
    }


_PREFILTERED_SPECS = [
    pytest.param(
        spec,
        id=name,
    )
    for name, spec in _SPECS
    if spec.kind == "expression"
    and resolve_strategy_profile(spec, market=_MARKET).tv_prefilter
]

assert _PREFILTERED_SPECS, "no strategy declares a tv_prefilter"


@pytest.mark.parametrize("spec", _PREFILTERED_SPECS)
def test_prefilter_keeps_every_bar_rule_candidate(
    spec: ExpressionStrategySpec,
    fetcher: StubPriceFetcher,
    fixture_panel: dict[str, pd.DataFrame],
    window: tuple[date, date, pd.Timestamp],
) -> None:
    start_date, end_date, as_of = window
    criterion_name = resolve_strategy_profile(spec, market=_MARKET).tv_prefilter
    assert criterion_name is not None

    side = _screen_panel(spec, fetcher, start_date, end_date, as_of)
    signals = build_signal_panel(
        side.inputs,
        side.panel,
        program=side.program,
        start_ts=side.start_ts,
        end_ts=side.end_ts,
        warnings=side.warnings,
    )
    assert signals.candidate_matrices is not None

    violations: list[str] = []
    kept_total = 0
    for day in side.panel.master_dates:
        kept = {c.ticker for c in day_candidates_from_panel(signals, day).candidates}
        if not kept:
            continue
        kept_total += len(kept)
        snapshots = {tv: _snapshot_row(fixture_panel[tv], day) for tv in kept}
        survivors = _prefilter_survivors(criterion_name, snapshots)
        for ticker in sorted(kept - survivors):
            violations.append(f"{day.date()} {ticker}")

    assert kept_total, f"{spec.name} kept nobody in the window; the sweep is vacuous"
    assert not violations, (
        f"criterion {criterion_name!r} drops {len(violations)} name-days the "
        f"{spec.name} bar rules keep ({violations[:10]}): the prefilter is "
        "narrower than the rule it fronts"
    )


_GATE_MARKETS = ("india", "us")

_RESOLVED_GATE_FIELDS = tuple(
    sorted(
        set(StrategyProfile.model_fields) - {"entry_expr", "exit_expr", "tv_prefilter"}
    )
)


def _rolling_request(spec: ExpressionStrategySpec, market: str) -> BacktestRequest:
    return BacktestRequest(
        mode="rolling",
        context_obj=None,
        market=market,
        hold=20,
        top=10,
        entry_expr=None,
        exit_expr=None,
        strategy_name=spec.name,
        stop_loss=None,
        take_profit=None,
        trailing_stop=None,
        slippage_bps=0.0,
        commission_bps=0.0,
        cost_model="flat",
        initial_capital=100_000.0,
        benchmark=None,
        tickers=None,
        universe_file=None,
        max_universe=0,
        min_price=None,
        min_avg_dollar_volume=None,
        adv_window=ADV_WINDOW_DEFAULT,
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
        sizing_position_pct=0.10,
        sizing_atr_window=14,
        sizing_atr_multiple=2.0,
        sizing_vol_window=20,
        intraday_only=False,
    )


@pytest.mark.parametrize("market", _GATE_MARKETS)
@pytest.mark.parametrize("spec", _EXPRESSION_SPECS)
def test_screen_and_rolling_resolve_identical_gates(
    spec: ExpressionStrategySpec, market: str
) -> None:
    screen_gates = resolve_screen_gates(
        ScreenStrategy(criterion=spec.name, spec=spec), market=market
    )
    rolling_gates = resolve_rolling_gates(_rolling_request(spec, market))

    mismatched = {
        field: (getattr(screen_gates, field), getattr(rolling_gates, field))
        for field in _RESOLVED_GATE_FIELDS
        if getattr(screen_gates, field) != getattr(rolling_gates, field)
    }
    assert not mismatched, (
        f"{spec.name} on {market}: the screen and the rolling engine resolved "
        f"different gates {{field: (screen, rolling)}} = {mismatched}. A screen "
        "that gates differently from the backtest names candidates the backtest "
        "would never have entered."
    )


_TYPED_FLAGS = {
    "min_price": 7.5,
    "min_avg_dollar_volume": 3_000_000.0,
    "adv_window": 33,
    "regime_filter_args": ("bull",),
    "earnings_blackout_days": 6,
    "sector_neutral": True,
    "min_score": 42.0,
}


@pytest.mark.parametrize("market", _GATE_MARKETS)
@pytest.mark.parametrize("spec", _EXPRESSION_SPECS)
def test_a_typed_flag_reaches_both_paths_the_same_way(
    spec: ExpressionStrategySpec, market: str
) -> None:
    overrides = gate_overrides(**_TYPED_FLAGS)
    screen_gates = resolve_screen_gates(
        ScreenStrategy(criterion=spec.name, spec=spec),
        market=market,
        overrides=overrides,
    )
    rolling_gates = resolve_rolling_gates(
        replace(_rolling_request(spec, market), **_TYPED_FLAGS)
    )

    mismatched = {
        field: (getattr(screen_gates, field), getattr(rolling_gates, field))
        for field in _RESOLVED_GATE_FIELDS
        if getattr(screen_gates, field) != getattr(rolling_gates, field)
    }
    assert not mismatched, (
        f"{spec.name} on {market}: the same flags resolved differently "
        f"{{field: (screen, rolling)}} = {mismatched}."
    )
    assert screen_gates.min_price == 7.5
    assert screen_gates.avg_dollar_volume_window == 33
    assert screen_gates.min_score == 42.0


def test_every_gate_flag_is_offered_by_both_commands() -> None:
    from click.testing import CliRunner

    from screener.cli import cli
    from screener.gate_options import GATE_OPTION_NAMES

    runner = CliRunner()
    for command in ("screen", "backtest-rolling"):
        help_text = runner.invoke(cli, [command, "--help"]).output
        missing = [name for name in GATE_OPTION_NAMES if f"--{name}" not in help_text]
        assert not missing, f"{command} is missing gate flags {missing}"
