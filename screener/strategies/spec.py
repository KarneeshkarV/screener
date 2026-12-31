from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from contextvars import ContextVar
from datetime import date
from typing import Any, Literal, TypeVar, cast

import numpy as np
import pandas as pd
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SkipValidation,
    field_validator,
    model_validator,
)

from screener._registry import Registry
from screener.backtester.data import PriceFetcher
from screener.strategies.trades import ResearchTrade

StrategyFn = Callable[[pd.DataFrame], list[ResearchTrade]]
F = TypeVar("F", bound=Callable[..., Any])
V = TypeVar("V")


class PrepareCtx(BaseModel):
    market: str
    benchmark: str
    bars_by_tv: dict[str, pd.DataFrame]
    price_panel: dict[str, pd.DataFrame]
    tv_symbols: list[str]
    start: date
    end: date
    fetcher: SkipValidation[PriceFetcher]
    # Validation would copy the list, and warnings from a prepare hook would be lost.
    warnings: SkipValidation[list[str]]
    membership_windows: tuple[tuple[str, date, date | None], ...] = ()
    membership_added: tuple[tuple[str, date], ...] = ()
    #: Members of the run's dynamic universe, True per session and ticker, over the
    #: loaded history and the window. ``None`` when the universe is not dynamic.
    dynamic_members: SkipValidation[Callable[[], pd.DataFrame]] | None = None

    model_config = ConfigDict(arbitrary_types_allowed=True)

    def mask_reference_universe(self, scores: pd.DataFrame) -> pd.DataFrame:
        """:meth:`mask_rank_reference`, and only dynamic members in a dynamic run."""
        scores = self.mask_rank_reference(scores)
        if self.dynamic_members is None:
            return scores
        members = self.dynamic_members().reindex(
            index=scores.index, columns=scores.columns, fill_value=False
        )
        return scores.where(members)

    def mask_rank_reference(self, scores: pd.DataFrame) -> pd.DataFrame:
        if self.membership_windows:
            eligible = pd.DataFrame(False, index=scores.index, columns=scores.columns)
            for ticker, start, end in self.membership_windows:
                if ticker not in eligible.columns:
                    continue
                active = scores.index >= pd.Timestamp(start)
                if end is not None:
                    active &= scores.index < pd.Timestamp(end)
                eligible.loc[active, ticker] = True
            scores = scores.where(eligible)
        if self.membership_added:
            scores = scores.copy()
            for ticker, added in self.membership_added:
                if ticker in scores.columns:
                    scores.loc[scores.index < pd.Timestamp(added), ticker] = float(
                        "nan"
                    )
        return scores


PrepareBarsFn = Callable[[PrepareCtx], dict[str, pd.DataFrame]]
LookbackFn = Callable[[], int]

BarColumnFn = Callable[[pd.DataFrame], pd.Series]

BarColumnPanelFn = Callable[[Mapping[str, np.ndarray]], np.ndarray]

_PANEL_FIELDS = ("open", "high", "low", "close", "volume")

_BAR_COLUMN_LOOKBACK = "_bar_column_lookback"

_BAR_COLUMN_PANEL = "_bar_column_panel"

_DERIVED_FROM_BAR_COLUMNS = "_derived_from_bar_columns"


def bar_column(
    required_lookback: int, panel: BarColumnPanelFn | None = None
) -> Callable[[BarColumnFn], BarColumnFn]:
    if required_lookback < 0:
        raise ValueError("bar column lookback must not be negative")

    def _wrap(fn: BarColumnFn) -> BarColumnFn:
        setattr(fn, _BAR_COLUMN_LOOKBACK, required_lookback)
        setattr(fn, _BAR_COLUMN_PANEL, panel)
        return fn

    return _wrap


def bar_column_panel_fn(build: BarColumnFn) -> BarColumnPanelFn | None:
    return cast("BarColumnPanelFn | None", getattr(build, _BAR_COLUMN_PANEL, None))


def bar_columns_lookback(bar_columns: Mapping[str, BarColumnFn]) -> int:
    floor = 0
    for column, build in bar_columns.items():
        declared = getattr(build, _BAR_COLUMN_LOOKBACK, None)
        if declared is None:
            raise ValueError(
                f"bar column {column!r} does not declare its warm-up: "
                "decorate the recipe with @bar_column(n)"
            )
        floor = max(floor, int(declared))
    return floor


_SHARED_INTERMEDIATES: ContextVar[dict[str, Any] | None] = ContextVar(
    "_SHARED_INTERMEDIATES", default=None
)


def shared_intermediate(key: str, compute: Callable[[], V]) -> V:
    memo = _SHARED_INTERMEDIATES.get()
    if memo is None:
        return compute()
    if key not in memo:
        memo[key] = compute()
    return cast(V, memo[key])


def apply_bar_columns(
    bar_columns: Mapping[str, BarColumnFn] | None, bars: pd.DataFrame
) -> pd.DataFrame:
    if not bar_columns or bars is None or bars.empty:
        return bars
    frame = bars.copy()
    token = _SHARED_INTERMEDIATES.set({})
    try:
        for column, build in bar_columns.items():
            frame[column] = build(frame)
    finally:
        _SHARED_INTERMEDIATES.reset(token)
    return frame


_MAX_PANEL_COLUMNS = 512

_MAX_PANEL_PADDING = 2.0


def _panel_groups(bars_by_tv: Mapping[str, pd.DataFrame]) -> list[list[str]]:
    ordered = sorted(
        (tv for tv, bars in bars_by_tv.items() if bars is not None and not bars.empty),
        key=lambda tv: bars_by_tv[tv].shape[0],
        reverse=True,
    )
    groups: list[list[str]] = []
    current: list[str] = []
    height = 0
    total = 0
    for tv in ordered:
        rows = int(bars_by_tv[tv].shape[0])
        if current and (
            len(current) >= _MAX_PANEL_COLUMNS
            or height * (len(current) + 1) > _MAX_PANEL_PADDING * (total + rows)
        ):
            groups.append(current)
            current, height, total = [], 0, 0
        if not current:
            height = rows
        current.append(tv)
        total += rows
    if current:
        groups.append(current)
    return [group for group in groups if len(group) > 1]


def apply_bar_columns_to_panel(
    bar_columns: Mapping[str, BarColumnFn] | None,
    bars_by_tv: Mapping[str, pd.DataFrame],
) -> dict[str, pd.DataFrame]:
    if not bar_columns:
        return dict(bars_by_tv)
    panel_builders = {}
    for column, build in bar_columns.items():
        panel_build = bar_column_panel_fn(build)
        if panel_build is not None:
            panel_builders[column] = panel_build
    if not panel_builders:
        return {
            tv: apply_bar_columns(bar_columns, bars) for tv, bars in bars_by_tv.items()
        }
    per_ticker = {
        column: build
        for column, build in bar_columns.items()
        if column not in panel_builders
    }

    prepared: dict[str, pd.DataFrame] = {}
    for members in _panel_groups(bars_by_tv):
        frames = [bars_by_tv[tv] for tv in members]
        height = max(frame.shape[0] for frame in frames)
        fields: dict[str, np.ndarray] = {}
        for field in _PANEL_FIELDS:
            if not all(field in frame.columns for frame in frames):
                continue
            stacked = np.full((height, len(frames)), np.nan, dtype=float)
            for position, frame in enumerate(frames):
                values = frame[field].to_numpy(dtype=float)
                stacked[: values.size, position] = values
            fields[field] = stacked
        try:
            built = {column: build(fields) for column, build in panel_builders.items()}
        except KeyError:
            continue
        for position, (tv, frame) in enumerate(zip(members, frames)):
            prepared_frame = apply_bar_columns(per_ticker, frame)
            if prepared_frame is frame:
                prepared_frame = frame.copy()
            rows = slice(0, frame.shape[0])
            for column, values in built.items():
                prepared_frame[column] = pd.Series(
                    values[rows, position], index=frame.index, dtype=float
                )
            prepared[tv] = prepared_frame

    for tv, bars in bars_by_tv.items():
        if tv not in prepared:
            prepared[tv] = apply_bar_columns(bar_columns, bars)
    return prepared


def _prepare_from_bar_columns(bar_columns: Mapping[str, BarColumnFn]) -> PrepareBarsFn:

    def _prepare(ctx: PrepareCtx) -> dict[str, pd.DataFrame]:
        return apply_bar_columns_to_panel(bar_columns, ctx.bars_by_tv)

    setattr(_prepare, _DERIVED_FROM_BAR_COLUMNS, True)
    return _prepare


def is_derived_from_bar_columns(prepare_bars: PrepareBarsFn | None) -> bool:
    return bool(getattr(prepare_bars, _DERIVED_FROM_BAR_COLUMNS, False))


class StrategyProfile(BaseModel):
    """Per-strategy candidate-gate defaults for screen and backtest.

    Mirrors the eligibility inputs of
    :class:`~screener.backtester.signal_panel.SignalPanelInputs` field for
    field, minus the run-scoped universe and venue fields collected in
    ``RUN_SCOPED_SIGNAL_PANEL_FIELDS``: a strategy declares how a candidate is
    judged, not which names or venue a run covers.

    The field list is derived, not restated: the partition against
    ``SIGNAL_PANEL_INPUT_FIELDS`` is asserted at import time in
    :mod:`screener.backtester.signal_panel` (which imports this module - the
    sanctioned backtester -> strategies direction), so a gate added to
    ``SignalPanelInputs`` cannot ship without either mirroring it here or
    classifying it as run-scoped. Scalar values are the effective
    ``BacktestConfig`` defaults, so an attached profile that restates them
    changes nothing. Both callers resolve and apply it: the screen in
    :mod:`screener.screen_candidates` and the rolling backtest in
    ``screener.backtester.workflow._effective_gates``.

    ``entry_expr``/``exit_expr`` are ``None`` when unset, meaning "the spec's
    own ``entry``/``exit`` stand" - they stay required on
    :class:`ExpressionStrategySpec`.
    """

    entry_expr: str | None = None
    exit_expr: str | None = None
    regime_filter: tuple[str, ...] = ()
    earnings_blackout_days: int | None = None
    sector_neutral: bool = False
    min_price: float | None = None
    min_avg_dollar_volume: float | None = None
    avg_dollar_volume_window: int = 20
    #: Percentile floor a candidate's ``setup_score`` must clear, 0-100.
    #: ``None`` disables the gate. Cross-sectional, so it is a statement about
    #: standing in the day's field, not an absolute quality bar.
    min_score: float | None = Field(default=None, ge=0.0, le=100.0)

    #: Name of the criterion in :mod:`screener.criteria` whose TradingView
    #: filters cut the field before bars are downloaded, or ``None`` for a
    #: strategy that has no vendor-side prefilter.
    #:
    #: This is the one field that is *not* mirrored from
    #: ``SignalPanelInputs``, and deliberately so: it names an optimisation,
    #: never a rule. The prefilter may only ever remove names the bar rules
    #: would have removed anyway, so a run with ``--universe`` (no prefilter)
    #: and a default run must reach the same candidates on the names both saw.
    #: A criterion *name* rather than the filter list itself, so this module
    #: stays free of the ``tradingview_screener`` import and the filters keep
    #: living exactly once, in ``screener/criteria/plugins/``.
    tv_prefilter: str | None = None


DEFAULT_STRATEGY_PROFILE = StrategyProfile()


class StrategySpec(BaseModel):
    kind: Literal["callable", "expression"]
    name: str

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    @field_validator("name")
    @classmethod
    def _normalize_name(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("strategy name must not be empty")
        return normalized


class CallableStrategySpec(StrategySpec):
    kind: Literal["callable"] = "callable"
    callable_fn: StrategyFn


class ExpressionStrategySpec(StrategySpec):
    kind: Literal["expression"] = "expression"
    entry: str
    exit: str | None = None
    prepare_bars: PrepareBarsFn | None = None
    #: Minimum listing age: a name needs more than this many bars to be a
    #: candidate. It also sets how much history is loaded when
    #: ``history_bars`` is ``None``.
    required_lookback: LookbackFn | None = None
    #: Bars to load before the first day of the window, for a rule that reads
    #: further back than its minimum listing age. It only extends the load and
    #: never makes a name ineligible.
    history_bars: int | None = Field(default=None, ge=1)
    #: Prepared bar columns that the screen shows next to each candidate.
    screen_columns: tuple[str, ...] = ()
    bar_columns: SkipValidation[Mapping[str, BarColumnFn]] | None = None
    profile: StrategyProfile | None = None

    @field_validator("entry")
    @classmethod
    def _normalize_entry(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("strategy entry must not be empty")
        return normalized

    @model_validator(mode="after")
    def _prepare_bars_requires_lookback(self) -> ExpressionStrategySpec:
        if self.prepare_bars is not None and self.required_lookback is None:
            raise ValueError(
                "prepare_bars requires required_lookback: columns written in "
                "prepare_bars are invisible to the entry expression, so fetch "
                "cannot size history from the AST"
            )
        return self


registry: Registry[StrategySpec] = Registry("strategy")


class DerivedView(Mapping[str, V]):
    def __init__(self, project: Callable[[StrategySpec], V | None]) -> None:
        self._project = project

    def __getitem__(self, key: str) -> V:
        value = self._project(registry.get(key))
        if value is None:
            raise KeyError(key)
        return value

    def __iter__(self) -> Iterator[str]:
        return (
            name for name, spec in registry.items() if self._project(spec) is not None
        )

    def __len__(self) -> int:
        return sum(1 for _ in self)


def strategy(
    name: str,
    **meta: Any,
) -> Callable[[F], F]:

    def _wrap(value: F) -> F:
        spec = CallableStrategySpec(
            name=name,
            callable_fn=cast(StrategyFn, value),
        )
        registry.add(name, spec, **meta)
        return value

    return _wrap


def register_expression_strategy(
    name: str,
    *,
    entry: str,
    exit: str | None = None,
    prepare_bars: PrepareBarsFn | None = None,
    required_lookback: LookbackFn | None = None,
    history_bars: int | None = None,
    screen_columns: tuple[str, ...] = (),
    profile: StrategyProfile | None = None,
    bar_columns: Mapping[str, BarColumnFn] | None = None,
    **meta: Any,
) -> ExpressionStrategySpec:
    if bar_columns and prepare_bars is not None:
        raise ValueError(
            f"strategy {name!r} declares both bar_columns and prepare_bars; "
            "fold the columns into the hook with apply_bar_columns"
        )
    if bar_columns:
        column_floor = bar_columns_lookback(bar_columns)
        prepare_bars = _prepare_from_bar_columns(bar_columns)
        declared_lookback = required_lookback

        def _lookback_with_columns() -> int:
            explicit = declared_lookback() if declared_lookback else 0
            return max(column_floor, explicit)

        required_lookback = _lookback_with_columns
    spec = ExpressionStrategySpec(
        name=name,
        entry=entry,
        exit=exit,
        prepare_bars=prepare_bars,
        required_lookback=required_lookback,
        history_bars=history_bars,
        screen_columns=screen_columns,
        profile=profile,
        bar_columns=bar_columns,
    )
    registry.add(name, spec, **meta)
    return spec


def discover_plugins() -> None:
    from screener.strategies.plugins import (  # noqa: F401
        ath_atr_trail,
        awesome_oscillator,
        bb_breakout,
        bb_pattern,
        breakout,
        calm_momentum,
        donchian_breakout,
        ema150_200_revenue,
        ema_stack_lowvol,
        ema_trend,
        ha_momentum,
        heikin_ashi,
        india_momentum,
        low_volatility,
        ma_cross,
        ma_cross_regime,
        ma_cross_st_entry,
        ma_cross_st_exit,
        macd_oscillator,
        macd_rsi,
        mark_minervini,
        minervini_filtered,
        mom_lowvol_combo,
        momentum_12_1,
        momentum_12_1_tsmom,
        nse_momentum_score,
        parabolic_sar,
        rs_breakout,
        rs_momentum_regime,
        rsi_ema,
        rsi_pattern,
        rsi_reversion,
        sharpe_momentum,
        shooting_star,
        supertrend,
        supertrend_flip,
        supertrend_rsi,
        vivek_equity_tool,
    )


def resolve_strategy_spec(name: str | None) -> StrategySpec | None:
    if name is None:
        return None
    discover_plugins()
    from screener.strategies.combo import is_combo_strategy, resolve_combo_spec

    if is_combo_strategy(name):
        return resolve_combo_spec(name)
    spec = registry.get_optional(name)
    if spec is None:
        from screener.scoring import ensure_backtestable_scorer

        ensure_backtestable_scorer(name)
    return spec


def _floor(value: float | None, default: float | None) -> float | None:
    resolved = default if value is None else value
    return None if resolved == 0 else resolved


def resolve_strategy_profile(
    spec: ExpressionStrategySpec | None = None,
    overrides: Mapping[str, Any] | None = None,
    *,
    market: str,
) -> StrategyProfile:
    from screener.markets import get_market

    base = (
        spec.profile
        if isinstance(spec, ExpressionStrategySpec) and spec.profile is not None
        else DEFAULT_STRATEGY_PROFILE
    )
    if overrides:
        unknown = [key for key in overrides if key not in StrategyProfile.model_fields]
        if unknown:
            raise ValueError(
                f"unknown strategy-profile override(s): {sorted(unknown)}; "
                f"known gates: {sorted(StrategyProfile.model_fields)}"
            )
        base = StrategyProfile(**{**base.model_dump(), **overrides})

    venue = get_market(market)
    return base.model_copy(
        update={
            "min_price": _floor(base.min_price, venue.min_price),
            "min_avg_dollar_volume": _floor(base.min_avg_dollar_volume, venue.min_adv),
        }
    )
