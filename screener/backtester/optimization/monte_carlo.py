from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal, Self

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict

from screener.backtester.bootstrap import (
    BootstrapMethod,
    sample_return_indices,
    validate_block_options,
)
from screener.backtester.metrics import bar_returns, group_position_trades
from screener.backtester.models import Trade


_ESTIMATES = (
    "median_return",
    "return_p05",
    "return_p95",
    "median_drawdown",
    "drawdown_p05",
    "worst_drawdown",
    "probability_of_profit",
    "risk_of_ruin",
)


class MonteCarloOutcome(BaseModel):
    model_config = ConfigDict(frozen=True)

    iterations: int
    seed: int
    initial_capital: float
    median_return: float
    return_p05: float
    return_p95: float
    median_drawdown: float
    drawdown_p05: float
    worst_drawdown: float
    probability_of_profit: float
    risk_of_ruin: float
    skip_reason: str | None = None

    @property
    def completed_iterations(self) -> int:
        return self.iterations if self.skip_reason is None else 0

    def report_payload(self) -> dict[str, Any]:
        """Encode unavailable estimates as null, keeping legacy numeric API fields."""
        data = self.model_dump(mode="json", exclude={"skip_reason"})
        data.update(
            schema_version=2,
            status="skipped" if self.skip_reason is not None else "completed",
            reason=self.skip_reason,
            requested_iterations=self.iterations,
            completed_iterations=self.completed_iterations,
        )
        if self.skip_reason is not None:
            for key in _ESTIMATES:
                data[key] = None
        return data

    @classmethod
    def zeroed(cls, **fields: Any) -> Self:
        return cls.model_validate({**fields, **dict.fromkeys(_ESTIMATES, 0.0)})


class MonteCarloResult(MonteCarloOutcome): ...


def validate_ruin_threshold(ruin_threshold: float) -> None:
    if not np.isfinite(ruin_threshold) or not 0.0 < ruin_threshold <= 1.0:
        raise ValueError(
            "ruin_threshold must be a fraction of starting capital in (0, 1] and finite"
        )


def validate_trade_monte_carlo_flags(
    *,
    iterations: int,
    seed: int,
    initial_capital: float,
    ruin_threshold: float,
    slot_count: int | None = None,
) -> None:
    if iterations <= 0:
        raise ValueError("iterations must be positive")
    if seed < 0:
        raise ValueError("seed must not be negative")
    if not np.isfinite(initial_capital) or initial_capital <= 0:
        raise ValueError("initial_capital must be positive and finite")
    if slot_count is not None and (
        isinstance(slot_count, bool)
        or not isinstance(slot_count, int)
        or slot_count <= 0
    ):
        raise ValueError("slot_count must be positive")
    validate_ruin_threshold(ruin_threshold)


def validate_equity_monte_carlo_flags(
    *,
    iterations: int,
    block: int,
    seed: int,
    keep_paths: int,
    ruin_threshold: float,
    method: BootstrapMethod = "circular",
    sensitivity_blocks: Sequence[int] = (),
) -> None:
    validate_block_options(method, sensitivity_blocks)
    if iterations <= 0:
        raise ValueError("iterations must be positive")
    if isinstance(block, bool) or not isinstance(block, int) or block <= 0:
        raise ValueError("block must be positive and an integer")
    if seed < 0:
        raise ValueError("seed must not be negative")
    if keep_paths < 0:
        raise ValueError("keep_paths must not be negative")
    validate_ruin_threshold(ruin_threshold)


def _validate_equity_curve(equity: "pd.Series") -> None:
    values = equity.to_numpy(dtype=float)
    holes = np.flatnonzero(~np.isfinite(values))
    if holes.size:
        first = int(holes[0])
        raise ValueError(
            f"equity curve must be finite at every bar: "
            f"{values[first]} at position {first}"
        )
    non_positive = np.flatnonzero(values <= 0.0)
    if non_positive.size:
        first = int(non_positive[0])
        raise ValueError(
            f"equity curve must be positive at every bar: "
            f"{values[first]} at position {first}"
        )


_CHUNK_CELLS = 1_000_000


def _chunk_rows(bars: int) -> int:
    return max(1, _CHUNK_CELLS // max(bars, 1))


def _path_drawdowns(paths: np.ndarray, initial_capital: float) -> np.ndarray:
    peak = np.maximum.accumulate(paths, axis=1)
    np.maximum(peak, initial_capital, out=peak)
    drawdown = paths - peak
    drawdown /= peak
    return np.asarray(np.minimum(drawdown.min(axis=1), 0.0), dtype=float)


def _max_concurrent_positions(groups: Sequence[Sequence[Trade]]) -> int:
    events: list[tuple[pd.Timestamp, int, int]] = []
    for group in groups:
        starts = [pd.Timestamp(t.entry_date) for t in group]
        ends = [pd.Timestamp(t.exit_date) for t in group]
        if not starts or not ends:
            continue
        start = min(starts)
        end = max(ends)
        if end < start:
            start, end = end, start
        events.append((start, 1, 1))
        events.append((end, 2 if end == start else 0, -1))
    if not events:
        return 1
    events.sort(key=lambda item: (item[0], item[1]))
    active = 0
    peak = 0
    for _, _, delta in events:
        active += delta
        if active > peak:
            peak = active
    return max(peak, 1)


def _position_returns(
    trades: Sequence[Trade],
    *,
    initial_capital: float | None = None,
    slot_count: int | None = None,
) -> np.ndarray:
    del initial_capital
    if not trades:
        return np.empty(0, dtype=float)

    for idx, trade in enumerate(trades):
        pnl_val = float(trade.pnl)
        cost_val = float(trade.entry_cost)
        for field_name, val in (("pnl", pnl_val), ("entry_cost", cost_val)):
            if not np.isfinite(val):
                raise ValueError(
                    f"trade returns must be finite: {field_name}={val} at position {idx}"
                )
        if cost_val < 0.0:
            raise ValueError(
                f"position entry_cost must be non-negative: {cost_val} at position {idx}"
            )

    groups = list(group_position_trades(trades))
    effective_slots = (
        int(slot_count) if slot_count is not None else _max_concurrent_positions(groups)
    )
    weight = 1.0 / float(max(effective_slots, 1))

    computed: list[float] = []
    for pos_idx, group in enumerate(groups):
        pnl = sum(float(trade.pnl) for trade in group)
        cost = sum(float(trade.entry_cost) for trade in group)
        if cost > 0.0:
            pos_return = pnl / cost
        else:
            tranche_returns = [float(trade.return_pct) for trade in group]
            for val in tranche_returns:
                if not np.isfinite(val):
                    raise ValueError(
                        f"trade returns must be finite: return_pct={val} at position {pos_idx}"
                    )
            if len(group) == 1:
                pos_return = tranche_returns[0]
            else:
                shares = [float(trade.shares) for trade in group]
                total_shares = sum(shares)
                if (
                    all(np.isfinite(s) and s >= 0.0 for s in shares)
                    and np.isfinite(total_shares)
                    and total_shares > 0.0
                ):
                    pos_return = (
                        sum(s * r for s, r in zip(shares, tranche_returns, strict=True))
                        / total_shares
                    )
                else:
                    pos_return = sum(tranche_returns) / len(tranche_returns)

        computed.append(weight * pos_return)

    returns = np.array(computed, dtype=float)
    non_finite = np.flatnonzero(~np.isfinite(returns))
    if non_finite.size:
        first = int(non_finite[0])
        raise ValueError(
            f"trade returns must be finite: {returns[first]} at position {first}"
        )
    return returns


def simulate_monte_carlo(
    trades: Sequence[Trade],
    *,
    iterations: int = 5000,
    initial_capital: float = 100_000.0,
    seed: int = 42,
    ruin_threshold: float = 0.5,
    slot_count: int | None = None,
) -> MonteCarloResult:
    validate_trade_monte_carlo_flags(
        iterations=iterations,
        seed=seed,
        initial_capital=initial_capital,
        ruin_threshold=ruin_threshold,
        slot_count=slot_count,
    )
    rng = np.random.default_rng(seed)
    returns = _position_returns(
        trades,
        initial_capital=initial_capital,
        slot_count=slot_count,
    )
    if returns.size == 0:
        return MonteCarloResult.zeroed(
            skip_reason="No closed positions to resample",
            iterations=iterations,
            seed=seed,
            initial_capital=initial_capital,
        )

    ruin_level = initial_capital * ruin_threshold
    sample_size = int(returns.size)
    terminal = np.empty(iterations, dtype=float)
    dds = np.empty(iterations, dtype=float)
    ruin_count = 0
    chunk = _chunk_rows(sample_size)
    for lo in range(0, iterations, chunk):
        hi = min(lo + chunk, iterations)
        # Drawn a chunk of iterations at a time. ``Generator.choice`` of shape
        # ``(k, n)`` consumes the stream exactly as ``k`` draws of ``n`` do, so a
        # seed reproduces the same paths it did when this looped per iteration.
        sampled = rng.choice(returns, size=(hi - lo, sample_size), replace=True)
        equity = initial_capital * np.cumprod(np.maximum(1.0 + sampled, 0.0), axis=1)
        terminal[lo:hi] = equity[:, -1] / initial_capital - 1.0
        dds[lo:hi] = _path_drawdowns(equity, initial_capital)
        ruin_count += int(np.count_nonzero(equity.min(axis=1) <= ruin_level))
    return MonteCarloResult(
        iterations=iterations,
        seed=seed,
        initial_capital=initial_capital,
        median_return=float(np.median(terminal)),
        return_p05=float(np.percentile(terminal, 5)),
        return_p95=float(np.percentile(terminal, 95)),
        median_drawdown=float(np.median(dds)),
        drawdown_p05=float(np.percentile(dds, 5)),
        worst_drawdown=float(dds.min()),
        probability_of_profit=float(np.mean(terminal > 0)),
        risk_of_ruin=float(ruin_count / iterations),
    )


class BlockSensitivity(BaseModel):
    model_config = ConfigDict(frozen=True)
    block: int
    status: Literal["completed", "skipped"]
    reason: str | None = None
    completed_iterations: int = 0
    return_p05: float | None = None
    drawdown_p05: float | None = None
    probability_of_profit: float | None = None
    risk_of_ruin: float | None = None


class EquityMonteCarloResult(MonteCarloOutcome):
    block: int
    bars: int
    ruin_threshold: float
    bootstrap_method: BootstrapMethod = "circular"
    sensitivity: tuple[BlockSensitivity, ...] = ()
    requested_sensitivity_blocks: tuple[int, ...] = ()

    @property
    def sensitivity_reason(self) -> str | None:
        if self.skip_reason and self.requested_sensitivity_blocks:
            return f"Primary estimate skipped. {self.skip_reason}"
        return None

    def report_payload(self) -> dict[str, Any]:
        return {
            **super().report_payload(),
            "sensitivity_reason": self.sensitivity_reason,
        }


def _with_sensitivity(
    equity: pd.Series, primary: EquityMonteCarloResult, blocks: Sequence[int]
) -> EquityMonteCarloResult:
    """Keep the primary draw and decision fixed, including when it was skipped."""
    if primary.skip_reason or not blocks:
        return primary
    rows = []
    for block in blocks:
        if block >= primary.bars:
            rows.append(
                BlockSensitivity(
                    block=block,
                    status="skipped",
                    reason=f"Block must be shorter than {primary.bars} returns",
                )
            )
            continue
        run = (
            primary
            if block == primary.block
            else simulate_equity_monte_carlo(
                equity,
                iterations=primary.iterations,
                block=block,
                seed=primary.seed,
                ruin_threshold=primary.ruin_threshold,
                method=primary.bootstrap_method,
            )
        )
        rows.append(
            BlockSensitivity(
                block=block,
                status="completed",
                completed_iterations=run.completed_iterations,
                return_p05=run.return_p05,
                drawdown_p05=run.drawdown_p05,
                probability_of_profit=run.probability_of_profit,
                risk_of_ruin=run.risk_of_ruin,
            )
        )
    return primary.model_copy(update={"sensitivity": tuple(rows)})


_BAND_PERCENTILES = (5, 50, 95)
_BAND_CELL_BUDGET = 25_000_000


@dataclass(frozen=True)
class EquityMonteCarloPaths:
    initial_capital: float
    paths: np.ndarray
    terminal_returns: np.ndarray
    drawdowns: np.ndarray
    band_percentiles: tuple[int, ...]
    bands: np.ndarray
    band_iterations: int


def _empty_paths(initial_capital: float) -> EquityMonteCarloPaths:
    empty = np.empty(0, dtype=float)
    return EquityMonteCarloPaths(
        initial_capital=initial_capital,
        paths=np.empty((0, 0), dtype=np.float32),
        terminal_returns=empty,
        drawdowns=empty,
        band_percentiles=_BAND_PERCENTILES,
        bands=np.empty((len(_BAND_PERCENTILES), 0), dtype=float),
        band_iterations=0,
    )


def simulate_equity_monte_carlo(
    equity: "pd.Series",
    *,
    iterations: int = 5000,
    block: int = 20,
    method: BootstrapMethod = "circular",
    sensitivity_blocks: Sequence[int] = (),
    seed: int = 42,
    ruin_threshold: float = 0.5,
) -> EquityMonteCarloResult:
    result, _ = _simulate_equity_monte_carlo(
        equity,
        iterations=iterations,
        block=block,
        method=method,
        sensitivity_blocks=sensitivity_blocks,
        seed=seed,
        ruin_threshold=ruin_threshold,
        keep_paths=0,
        collect_chart_data=False,
    )
    return _with_sensitivity(equity, result, sensitivity_blocks)


def simulate_equity_monte_carlo_paths(
    equity: "pd.Series",
    *,
    iterations: int = 5000,
    block: int = 20,
    method: BootstrapMethod = "circular",
    sensitivity_blocks: Sequence[int] = (),
    seed: int = 42,
    ruin_threshold: float = 0.5,
    keep_paths: int = 1000,
) -> tuple[EquityMonteCarloResult, EquityMonteCarloPaths]:
    result, paths = _simulate_equity_monte_carlo(
        equity,
        iterations=iterations,
        block=block,
        method=method,
        sensitivity_blocks=sensitivity_blocks,
        seed=seed,
        ruin_threshold=ruin_threshold,
        keep_paths=keep_paths,
        collect_chart_data=True,
    )
    assert paths is not None
    return _with_sensitivity(equity, result, sensitivity_blocks), paths


def _simulate_equity_monte_carlo(
    equity: "pd.Series",
    *,
    iterations: int,
    block: int,
    seed: int,
    ruin_threshold: float,
    keep_paths: int,
    method: BootstrapMethod,
    sensitivity_blocks: Sequence[int],
    collect_chart_data: bool,
) -> tuple[EquityMonteCarloResult, EquityMonteCarloPaths | None]:
    validate_equity_monte_carlo_flags(
        iterations=iterations,
        block=block,
        seed=seed,
        keep_paths=keep_paths,
        ruin_threshold=ruin_threshold,
        method=method,
        sensitivity_blocks=sensitivity_blocks,
    )
    _validate_equity_curve(equity)
    initial_capital = float(equity.iloc[0]) if len(equity) else 0.0
    returns = bar_returns(equity).to_numpy(dtype=float)
    n = int(returns.size)
    if n < 2:
        empty = EquityMonteCarloResult.zeroed(
            skip_reason="At least two equity returns are required",
            iterations=iterations,
            seed=seed,
            block=0,
            bars=0,
            bootstrap_method=method,
            requested_sensitivity_blocks=tuple(sensitivity_blocks),
            ruin_threshold=ruin_threshold,
            initial_capital=initial_capital,
        )
        return empty, _empty_paths(initial_capital) if collect_chart_data else None
    if block >= n:
        detail = (
            "a block that long rotates the whole curve, so every path repeats the realized result"
            if method == "circular"
            else "choose a shorter mean block to allow enough restarts"
        )
        raise ValueError(
            f"block must be shorter than the {n} resampled bars "
            f"({len(equity)} bars of equity). {detail}"
        )

    rng = np.random.default_rng(seed)
    ruin_level = initial_capital * ruin_threshold

    terminal_returns = np.empty(iterations, dtype=float)
    drawdowns = np.empty(iterations, dtype=float)
    kept = min(keep_paths, iterations) if collect_chart_data else 0
    stored = np.empty((kept, n), dtype=np.float32) if collect_chart_data else None
    if collect_chart_data:
        band_rows = min(iterations, max(1, _BAND_CELL_BUDGET // n))
        band_stride = -(-iterations // band_rows)
        band_iterations = -(-iterations // band_stride)
        band_buffer = np.empty((n, band_iterations), dtype=np.float32)
    else:
        band_stride = 0
        band_iterations = 0
        band_buffer = None
    ruin_count = 0
    chunk = _chunk_rows(n)
    for lo in range(0, iterations, chunk):
        hi = min(lo + chunk, iterations)
        rows = hi - lo
        index = sample_return_indices(rng, n=n, rows=rows, block=block, method=method)
        equity_paths = initial_capital * np.cumprod(1.0 + returns[index], axis=1)
        terminal_returns[lo:hi] = equity_paths[:, -1] / initial_capital - 1.0
        drawdowns[lo:hi] = _path_drawdowns(equity_paths, initial_capital)
        ruin_count += int(np.count_nonzero(equity_paths.min(axis=1) <= ruin_level))
        if collect_chart_data:
            assert stored is not None
            assert band_buffer is not None
            if lo < kept:
                stored[lo : min(hi, kept)] = equity_paths[: min(hi, kept) - lo]
            first = -(-lo // band_stride) * band_stride
            banded = np.arange(first, hi, band_stride)
            band_buffer[:, banded // band_stride] = equity_paths[banded - lo].T

    result = EquityMonteCarloResult(
        iterations=iterations,
        seed=seed,
        block=block,
        bars=n,
        bootstrap_method=method,
        requested_sensitivity_blocks=tuple(sensitivity_blocks),
        ruin_threshold=ruin_threshold,
        initial_capital=initial_capital,
        median_return=float(np.median(terminal_returns)),
        return_p05=float(np.percentile(terminal_returns, 5)),
        return_p95=float(np.percentile(terminal_returns, 95)),
        median_drawdown=float(np.median(drawdowns)),
        drawdown_p05=float(np.percentile(drawdowns, 5)),
        worst_drawdown=float(drawdowns.min()),
        probability_of_profit=float(np.mean(terminal_returns > 0)),
        risk_of_ruin=float(ruin_count / iterations),
    )
    if not collect_chart_data:
        return result, None

    assert stored is not None
    assert band_buffer is not None
    bands = np.empty((len(_BAND_PERCENTILES), n + 1), dtype=float)
    bands[:, 0] = initial_capital
    bands[:, 1:] = np.percentile(
        band_buffer, _BAND_PERCENTILES, axis=1, overwrite_input=True
    )
    return result, EquityMonteCarloPaths(
        initial_capital=initial_capital,
        paths=stored,
        terminal_returns=terminal_returns,
        drawdowns=drawdowns,
        band_percentiles=_BAND_PERCENTILES,
        bands=bands,
        band_iterations=band_iterations,
    )


def equity_monte_carlo_metrics(result: EquityMonteCarloResult) -> dict[str, float]:
    if result.skip_reason is not None:
        return {"mc_iterations": 0}
    return {
        "mc_iterations": result.iterations,
        "mc_block": result.block,
        "mc_median_return": result.median_return,
        "mc_return_p05": result.return_p05,
        "mc_return_p95": result.return_p95,
        "mc_median_drawdown": result.median_drawdown,
        "mc_drawdown_p05": result.drawdown_p05,
        "mc_worst_drawdown": result.worst_drawdown,
        "mc_probability_of_profit": result.probability_of_profit,
        "mc_risk_of_ruin": result.risk_of_ruin,
        "mc_ruin_threshold": result.ruin_threshold,
    }
