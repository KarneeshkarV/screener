from __future__ import annotations

from collections.abc import Iterable, Iterator
from datetime import date, timedelta

import pandas as pd
import pytest

from screener.backtester.core import strategy_required_lookback
from screener.backtester.factor_tearsheet import load_factor_panels
from screener.backtester.historical import run_backtest
from screener.backtester.models import BacktestConfig
from screener.backtester.pine import parse, required_lookback
from screener.backtester.rolling_simulation import (
    prepare_rolling_backtest,
    run_rolling_backtest,
)
from screener.backtester.warmup import _warmup_days_for_interval
from screener.screen_candidates import ScreenStrategy, screen_candidates
from screener.strategies.spec import (
    ExpressionStrategySpec,
    discover_plugins,
    register_expression_strategy,
    registry,
    resolve_strategy_spec,
)
from tests.conftest import StubPriceFetcher, make_bars

_PROBE = "unit_prepared_column_lookback_probe"
_PROBE_PERIOD = 350
_PROBE_COLUMN = "probe_sma"
_ENTRY = f"{_PROBE_COLUMN} > 0"


class _RecordingFetcher:
    def __init__(self, inner: StubPriceFetcher) -> None:
        self._inner = inner
        self.starts: list[date] = []

    def fetch(
        self, tickers: Iterable[str], start: date, end: date
    ) -> dict[str, pd.DataFrame]:
        self.starts.append(start)
        return self._inner.fetch(tickers, start, end)


def _prepare_probe_column(ctx):
    out: dict[str, pd.DataFrame] = {}
    for tv, bars in ctx.bars_by_tv.items():
        if bars is None or bars.empty:
            out[tv] = bars
            continue
        frame = bars.copy()
        close = frame["close"].astype(float)
        frame[_PROBE_COLUMN] = close.rolling(
            _PROBE_PERIOD, min_periods=_PROBE_PERIOD
        ).mean()
        out[tv] = frame
    return out


@pytest.fixture(autouse=True, scope="module")
def _probe_strategy() -> Iterator[str]:
    register_expression_strategy(
        _PROBE,
        entry=_ENTRY,
        exit=None,
        prepare_bars=_prepare_probe_column,
        required_lookback=lambda: _PROBE_PERIOD,
    )
    yield _PROBE
    registry.remove(_PROBE)


def _cfg(**overrides) -> BacktestConfig:
    defaults = dict(
        market="us",
        as_of=date(2024, 6, 3),
        hold=5,
        top=1,
        entry_expr=_ENTRY,
        exit_expr=None,
        stop_loss=None,
        take_profit=None,
        trailing_stop=None,
        slippage_bps=0.0,
        commission_bps=0.0,
        initial_capital=100_000.0,
        benchmark="SPY",
        strategy_name=_PROBE,
        tickers=("AAA",),
        min_price=None,
        min_avg_dollar_volume=None,
    )
    defaults.update(overrides)
    return BacktestConfig(**defaults)


def _panel(n: int = 800) -> dict[str, pd.DataFrame]:
    bars = make_bars(start="2021-01-04", n=n, open_base=100.0, seed=1)
    return {"AAA": bars, "SPY": bars.copy()}


def test_probe_entry_expression_does_not_encode_the_prepare_window() -> None:
    assert required_lookback(parse(_ENTRY)) == 0
    assert strategy_required_lookback(_PROBE) == _PROBE_PERIOD
    assert strategy_required_lookback("low_volatility") == 253
    assert strategy_required_lookback("bb_breakout") == 350
    assert strategy_required_lookback(None) == 0


def test_unresolvable_strategy_reports_instead_of_dropping_the_floor() -> None:
    warnings: list[str] = []
    assert strategy_required_lookback("combo:", warnings) == 0
    assert warnings and "strategy lookback unavailable" in warnings[0]


def test_historical_fetch_covers_strategy_required_lookback() -> None:
    as_of = date(2024, 6, 3)
    fetcher = _RecordingFetcher(StubPriceFetcher(_panel()))
    run_backtest(_cfg(as_of=as_of), fetcher)

    assert fetcher.starts
    expected = as_of - timedelta(days=_warmup_days_for_interval(_PROBE_PERIOD, "1d"))
    expression_only = as_of - timedelta(days=_warmup_days_for_interval(0, "1d"))
    assert min(fetcher.starts) == expected
    assert expected < expression_only


def test_rolling_fetch_covers_strategy_required_lookback() -> None:
    start = date(2024, 1, 2)
    end = date(2024, 3, 1)
    fetcher = _RecordingFetcher(StubPriceFetcher(_panel()))
    run_rolling_backtest(_cfg(as_of=end), fetcher, start_date=start, end_date=end)

    assert fetcher.starts
    expected = start - timedelta(days=_warmup_days_for_interval(_PROBE_PERIOD, "1d"))
    expression_only = start - timedelta(days=_warmup_days_for_interval(0, "1d"))
    assert min(fetcher.starts) == expected
    assert expected < expression_only


def test_rolling_takes_trades_once_prepared_columns_have_history() -> None:
    bars = _panel(n=900)
    index = bars["AAA"].index
    start = index[-40].date()
    end = index[-1].date()
    result = run_rolling_backtest(
        _cfg(as_of=end),
        StubPriceFetcher(bars),
        start_date=start,
        end_date=end,
    )
    assert result.trades, "probe_sma stayed NaN; fetch window was too short"


class _Requested(Exception):
    pass


class _StopAtFetch:
    def fetch(
        self, tickers: Iterable[str], start: date, end: date
    ) -> dict[str, pd.DataFrame]:
        raise _Requested(start)


_WINDOW = (date(2022, 1, 3), date(2024, 1, 2))


def _loaded_days(monkeypatch, name: str) -> dict[str, int]:
    spec = resolve_strategy_spec(name)
    assert isinstance(spec, ExpressionStrategySpec)
    start, end = _WINDOW
    cfg = _cfg(as_of=end, strategy_name=name, entry_expr=spec.entry)
    cfg = cfg.model_copy(update={"exit_expr": spec.exit})
    monkeypatch.setattr(
        "screener.backtester.data.build_price_fetcher", lambda **_: _StopAtFetch()
    )
    monkeypatch.setattr(
        "screener.screen_candidates._fundamentals_for", lambda *_, **__: (None, None)
    )
    paths = {
        "rolling": (
            start,
            lambda: prepare_rolling_backtest(
                cfg, _StopAtFetch(), start_date=start, end_date=end
            ),
        ),
        "historical": (end, lambda: run_backtest(cfg, _StopAtFetch())),
        "screen": (
            end - timedelta(days=15),
            lambda: screen_candidates(
                ScreenStrategy(criterion=name, spec=spec),
                market="us",
                tickers=["AAA"],
                as_of=end,
                warnings=[],
            ),
        ),
        "factor": (
            start,
            lambda: load_factor_panels(
                market="us",
                strategy_name=name,
                tickers=["AAA"],
                start=start,
                end=end,
                fetcher=_StopAtFetch(),
                warnings=[],
            ),
        ),
    }
    loaded = {}
    for path, (first_day, run) in paths.items():
        with pytest.raises(_Requested) as requested:
            run()
        loaded[path] = (first_day - requested.value.args[0]).days
    return loaded


def _registered() -> dict[str, ExpressionStrategySpec]:
    discover_plugins()
    return {
        name: spec
        for name, spec in sorted(registry.items())
        if isinstance(spec, ExpressionStrategySpec)
    }


@pytest.mark.parametrize(
    "name", [n for n, spec in _registered().items() if spec.history_bars is None]
)
def test_a_strategy_without_history_bars_loads_the_same_span_as_before(
    monkeypatch, name
) -> None:
    spec = _registered()[name]
    in_rules = max(
        required_lookback(parse(rule)) for rule in (spec.entry, spec.exit) if rule
    )
    declared = strategy_required_lookback(name)
    before = max(3 * max(declared, in_rules, 21) + 30, 365)
    loaded = _loaded_days(monkeypatch, name)
    factor = loaded.pop("factor")
    assert loaded == {"rolling": before, "historical": before, "screen": before}
    factor_lookback = declared if spec.required_lookback else 252
    assert factor == max(3 * factor_lookback + 30, 365)


def test_only_the_deep_history_strategies_declare_history_bars() -> None:
    assert {n for n, spec in _registered().items() if spec.history_bars} == {
        "ath_atr_trail",
        "calm_momentum",
        "calm_momentum_dividend",
    }


@pytest.mark.parametrize(
    ("name", "days"),
    [
        ("calm_momentum", 1146),
        ("ath_atr_trail", 3790),
        ("combo:calm_momentum=0.5,low_volatility=0.5", 1146),
    ],
)
def test_every_path_loads_the_declared_history(monkeypatch, name, days) -> None:
    assert _loaded_days(monkeypatch, name) == dict.fromkeys(
        ("rolling", "historical", "screen", "factor"), days
    )


def test_history_bars_does_not_raise_the_minimum_listing_age() -> None:
    combo = resolve_strategy_spec("combo:calm_momentum=0.5,low_volatility=0.5")
    assert strategy_required_lookback("calm_momentum") == 252
    assert strategy_required_lookback("ath_atr_trail") == 38
    assert strategy_required_lookback(combo) == 253


def test_a_lookback_longer_than_history_bars_still_sets_the_span(monkeypatch) -> None:
    name = "unit_short_history_probe"
    register_expression_strategy(
        name,
        entry="close > 0",
        prepare_bars=lambda ctx: ctx.bars_by_tv,
        required_lookback=lambda: _PROBE_PERIOD,
        history_bars=10,
    )
    try:
        loaded = _loaded_days(monkeypatch, name)
    finally:
        registry.remove(name)
    assert set(loaded.values()) == {_warmup_days_for_interval(_PROBE_PERIOD, "1d")}
