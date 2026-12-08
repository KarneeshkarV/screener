from __future__ import annotations

from pydantic import BaseModel, ConfigDict, field_validator

from screener.strategies.spec import (
    DerivedView,
    ExpressionStrategySpec,
    StrategySpec,
    discover_plugins,
)

discover_plugins()


class NamedStrategy(BaseModel):
    entry: str
    exit: str | None

    model_config = ConfigDict(frozen=True)

    @field_validator("entry")
    @classmethod
    def _normalize_entry(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("entry must not be empty")
        return normalized


def _named_from_expression(spec: ExpressionStrategySpec) -> NamedStrategy:
    profile = spec.profile
    if profile is None:
        return NamedStrategy(entry=spec.entry, exit=spec.exit)
    return NamedStrategy(
        entry=profile.entry_expr or spec.entry,
        exit=profile.exit_expr or spec.exit,
    )


def _named_of(spec: StrategySpec) -> NamedStrategy | None:
    if not isinstance(spec, ExpressionStrategySpec):
        return None
    return _named_from_expression(spec)


NAMED_STRATEGIES: DerivedView[NamedStrategy] = DerivedView(_named_of)


def resolve_strategy(name: str) -> NamedStrategy:
    from screener.strategies.spec import resolve_strategy_spec

    try:
        spec = resolve_strategy_spec(name)
    except ValueError as exc:
        raise KeyError(str(exc)) from exc
    if not isinstance(spec, ExpressionStrategySpec):
        raise KeyError(
            f"Unknown strategy {name!r}. Known: {sorted(NAMED_STRATEGIES)}"
        ) from None
    return _named_from_expression(spec)
