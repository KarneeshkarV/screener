#!/usr/bin/env python
"""Sharpe momentum, 52-week-high breakout and 200-DMA curve study on the rolling engine.

uv run python -m scripts.kushagra_sharpe_momentum all
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable, Iterator
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from screener.backtester.data import build_price_fetcher
from screener.backtester.models import BacktestConfig, BacktestResult
from screener.backtester.rolling_simulation import (
    PreparedRollingBacktest,
    prepare_rolling_backtest,
    run_prepared_rolling_backtest,
)
from screener.backtester.workflow import BacktestRequest, resolve_backtest_run
from screener.strategies.expressions import resolve_strategy
from screener.strategies.plugins.sharpe_momentum import (
    BREAKOUT,
    CIRCUIT_SUFFIX,
    SHARPE_WINDOWS,
)
from scripts.india_pit_bhavcopy import BhavcopyPriceFetcher
from scripts.run_india_momentum_ablation import DEBT_YIELD, curve_stats

ROOT = Path(__file__).resolve().parent.parent
SNAPSHOTS = ROOT / "data" / "universes" / "nifty500_pit_entity.csv.gz"
PIT750 = "india_turnover750_pit"
STATIC = "nifty500_static"
WINDOWS = {
    "nifty500_pit": (date(2018, 10, 5), date(2026, 9, 30)),
    STATIC: (date(2018, 10, 5), date(2026, 9, 30)),
    PIT750: (date(2014, 2, 1), date(2026, 11, 6)),
}
FACTORS = ("momentum_12_1", "momentum_12_1_riskadj", *SHARPE_WINDOWS)
SIZES = (5, 10, 15, 20, 30)
BUFFER = 50
RANK_CHECK_SESSIONS = (17, 19, 23, 25)  # around the 21 of rank_exit="monthly"
BREAKOUT_SLOTS = (10, 20, 50, 100)
CURVE_WINDOW = 200
CURVE_FACTORS = ("momentum_12_1", *SHARPE_WINDOWS)
SCHEDULES = {"daily": "D", "weekly": "W-FRI", "monthly": "M"}
GOLD = "GOLDBEES.NS"
GOLD_SWITCH_COST = 0.0012


class StudyFetcher:
    """Keep the last price load, and add the curve gate to every frame."""

    def __init__(self, inner) -> None:
        self.inner = inner
        self.gate: pd.Series | None = None
        self._key: tuple | None = None
        self._frames: dict[str, pd.DataFrame] = {}

    def fetch(
        self, tickers: Iterable[str], start: date, end: date
    ) -> dict[str, pd.DataFrame]:
        key = (tuple(tickers), start, end)
        if key != self._key:
            self._frames = {}
            self._frames = self.inner.fetch(list(key[0]), start, end)
            self._key = key
        if self.gate is None:
            return dict(self._frames)
        return {
            ticker: frame
            if frame.empty
            else frame.assign(
                curve_on=self.gate.reindex(frame.index, method="ffill").fillna(1.0)
            )
            for ticker, frame in self._frames.items()
        }


def make_request(
    strategy: str, universe: str, *, gated: bool = False
) -> BacktestRequest:
    start, end = WINDOWS[universe]
    spec = resolve_strategy(strategy)
    static = universe == STATIC
    return BacktestRequest(
        mode="rolling",
        context_obj=None,
        market="india",
        hold=5000,
        top=10,
        entry_expr=f"{spec.entry} and curve_on > 0" if gated else None,
        exit_expr="curve_on < 1" if gated else None,
        strategy_name=strategy,
        stop_loss=None,
        take_profit=None,
        trailing_stop=None,
        slippage_bps=10.0,
        commission_bps=0.0,
        cost_model="india",
        initial_capital=10_000_000.0,
        benchmark="^NSEI",
        tickers=",".join(latest_nifty500()) if static else None,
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
        sizing_rule="reinvested_equal_slot",
        compounding=True,
        sizing_risk_pct=0.01,
        sizing_position_pct=0.10,
        sizing_atr_window=14,
        sizing_atr_multiple=2.0,
        sizing_vol_window=20,
        intraday_only=False,
        start_arg=datetime.combine(start, datetime.min.time()),
        end_arg=datetime.combine(end, datetime.min.time()),
        universe=None if static else universe,
        universe_config=ROOT / "universes.yaml",
        point_in_time=not static,
        point_in_time_was_explicit=not static,
        rank_exit=None if strategy == BREAKOUT else "monthly",
        rank_universe_size=BUFFER,
    )


def latest_nifty500() -> list[str]:
    """Return the last snapshot, for the survivorship-biased comparison."""
    snapshots = pd.read_csv(SNAPSHOTS)
    last = snapshots["effective_date"] == snapshots["effective_date"].max()
    return sorted(snapshots.loc[last, "symbol"])


def prepare(
    request: BacktestRequest, fetcher: StudyFetcher
) -> tuple[PreparedRollingBacktest, BacktestConfig]:
    run = resolve_backtest_run(request)
    prepared = prepare_rolling_backtest(
        run.config, fetcher, start_date=run.start_date, end_date=run.end_date
    )
    return prepared, run.config


def run_book(
    prepared: PreparedRollingBacktest,
    config: BacktestConfig,
    top: int,
    buffer: int = BUFFER,
    **changes: object,
) -> BacktestResult:
    return run_prepared_rolling_backtest(
        prepared,
        config.validated_update({"top": top, "rank_universe_size": buffer, **changes}),
    )


def annual_turnover(result: BacktestResult) -> float:
    """Return one-way turnover per year as a multiple of average equity."""
    equity = result.equity_curve
    years = (equity.index[-1] - equity.index[0]).days / 365.25
    traded = sum(t.shares * (t.entry_price + t.exit_price) for t in result.trades)
    return traded / 2 / float(equity.mean()) / years


def grid_rows(
    strategy: str, universe: str, books: Iterable[tuple[int, int]], fetcher
) -> Iterator[dict]:
    prepared, config = prepare(make_request(strategy, universe), fetcher)
    for top, buffer in books:
        result = run_book(prepared, config, top, buffer)
        metrics = result.metrics
        blocked = run_book(prepared, config, top, buffer, block_circuit_lock_buys=True)
        cagrs = [float(metrics["cagr"])]
        if config.rank_exit_every:
            for sessions in RANK_CHECK_SESSIONS:
                moved = run_book(
                    prepared, config, top, buffer, rank_exit_every=sessions
                )
                cagrs.append(float(moved.metrics["cagr"]))
        row = {
            "universe": universe,
            "strategy": strategy,
            "N": top,
            "M": buffer,
            **{
                name: float(metrics[name])
                for name in ("cagr", "max_drawdown", "sharpe", "calmar", "exposure")
            },
            "turnover": annual_turnover(result),
            "trades": int(metrics["trade_count"]),
            "cagr_no_lock_buys": float(blocked.metrics["cagr"]),
            "cagr_low": min(cagrs),
            "cagr_median": float(np.median(cagrs)),
            "cagr_high": max(cagrs),
        }
        print(
            f"{universe:22s} {strategy:28s} N={top:<3d} M={buffer:<3d} "
            f"CAGR {row['cagr']:6.1%} "
            f"[{row['cagr_low']:.1%} {row['cagr_median']:.1%} {row['cagr_high']:.1%}]  "
            f"MaxDD {row['max_drawdown']:6.1%}  Sharpe {row['sharpe']:4.2f}  turnover {row['turnover']:4.2f}x",
            flush=True,
        )
        yield row


def run_grid(universe: str, fetcher: StudyFetcher) -> pd.DataFrame:
    books = [(top, BUFFER) for top in SIZES]
    rows: list[dict] = []
    if universe == PIT750:
        for name in FACTORS:
            for strategy in (name, f"{name}{CIRCUIT_SUFFIX}"):
                rows += grid_rows(strategy, universe, books, fetcher)
    elif universe == STATIC:
        for name in SHARPE_WINDOWS:
            rows += grid_rows(name, universe, [(10, BUFFER), (20, BUFFER)], fetcher)
    else:
        for name in FACTORS:
            no_buffer = [(10, 10), (20, 20)] if name in SHARPE_WINDOWS else []
            rows += grid_rows(name, universe, books + no_buffer, fetcher)
    return pd.DataFrame(rows)


def run_breakout(universe: str, fetcher: StudyFetcher) -> pd.DataFrame:
    books = [(slots, BUFFER) for slots in BREAKOUT_SLOTS]
    return pd.DataFrame(grid_rows(BREAKOUT, universe, books, fetcher))


def curve_gate(equity: pd.Series, schedule: str) -> pd.Series:
    """1 while the ungated curve is at or above its 200-day average.

    The state changes only on the last session of each `schedule` period, and it
    stays 1 until the average has a full window.
    """
    average = equity.rolling(CURVE_WINDOW, min_periods=CURVE_WINDOW).mean()
    gate = (~(equity < average)).astype(float)
    period = pd.DatetimeIndex(gate.index).to_period(SCHEDULES[schedule])
    period_end = np.append(period[1:] != period[:-1], False)
    return gate.where(period_end).ffill().fillna(1.0) if schedule != "daily" else gate


def idle_sessions(result: BacktestResult) -> pd.Series:
    """Return True for each session that starts and ends with no holdings."""
    calendar = pd.DatetimeIndex(result.equity_curve.index)
    change = np.zeros(len(calendar) + 1)
    for trade in result.trades:
        change[calendar.searchsorted(pd.Timestamp(trade.entry_date))] += 1
        change[calendar.searchsorted(pd.Timestamp(trade.exit_date))] -= 1
    empty = pd.Series(np.cumsum(change)[:-1] == 0, index=calendar)
    return empty & empty.shift(1, fill_value=False)


def with_idle_returns(
    equity: pd.Series, idle: pd.Series, returns: pd.Series, switch_cost: float = 0.0
) -> pd.Series:
    """Compound `returns` into the curve on idle sessions only.

    The engine sizes each entry from equity, so a cash return scales the later
    curve by the same factor, apart from whole-share rounding.
    """
    growth = 1.0 + returns.reindex(equity.index).fillna(0.0).where(idle, 0.0)
    starts = idle & ~idle.shift(1, fill_value=False)
    ends = idle & ~idle.shift(-1, fill_value=False)
    growth *= (1.0 - switch_cost) ** (starts.astype(int) + ends.astype(int))
    return equity * growth.cumprod()


def gold_returns(start: date, end: date) -> pd.Series:
    close = build_price_fetcher().fetch([GOLD], start, end)[GOLD]["close"]
    returns = close.astype(float).pct_change(fill_method=None)
    # yfinance GOLDBEES.NS has a bad print on 2019-12-19 and 2019-12-20.
    return returns.mask(returns.abs() > 0.5, 0.0)


def overlay_curves(
    strategy: str,
    universe: str,
    top: int,
    shadow: pd.Series,
    gold: pd.Series,
    fetcher: StudyFetcher,
) -> Iterator[tuple[str, pd.Series, int]]:
    """Yield (overlay, equity, gate changes) for each way to trade the curve gate."""
    live = shadow.index[CURVE_WINDOW]
    debt = pd.Series((1 + DEBT_YIELD) ** (1 / 252) - 1, index=shadow.index)
    yield "none", shadow, 0
    for schedule in SCHEDULES:
        fetcher.gate = curve_gate(shadow, schedule)
        switches = int(fetcher.gate.loc[live:].diff().abs().sum())
        prepared, config = prepare(
            make_request(strategy, universe, gated=True), fetcher
        )
        result = run_book(prepared, config, top)
        idle = idle_sessions(result)
        equity = result.equity_curve
        yield f"{schedule}_debt", with_idle_returns(equity, idle, debt), switches
        if schedule == "daily":
            in_gold = with_idle_returns(equity, idle, gold, GOLD_SWITCH_COST)
            yield "daily_gold", in_gold, switches


def run_curve(universe: str, fetcher: StudyFetcher) -> pd.DataFrame:
    rows: list[dict] = []
    gold = gold_returns(*WINDOWS[universe])
    for factor in CURVE_FACTORS:
        strategy = f"{factor}{CIRCUIT_SUFFIX if universe == PIT750 else ''}"
        fetcher.gate = None
        prepared, config = prepare(make_request(strategy, universe), fetcher)
        shadows = {top: run_book(prepared, config, top).equity_curve for top in SIZES}
        del prepared
        for top, shadow in shadows.items():
            live = shadow.index[CURVE_WINDOW]
            for overlay, equity, switches in overlay_curves(
                strategy, universe, top, shadow, gold, fetcher
            ):
                stats = curve_stats(equity.loc[live:])
                row = {
                    "universe": universe,
                    "strategy": strategy,
                    "N": top,
                    "overlay": overlay,
                    "start": live.date(),
                    **stats,
                    "calmar": stats["cagr"] / abs(stats["max_drawdown"]),
                    "switches": switches,
                }
                rows.append(row)
                print(
                    f"{universe:22s} {strategy:28s} N={top:<3d} {overlay:13s} "
                    f"CAGR {row['cagr']:6.1%}  MaxDD {row['max_drawdown']:6.1%}  "
                    f"switches {switches}",
                    flush=True,
                )
    fetcher.gate = None
    return pd.DataFrame(rows)


SECTIONS = {
    "grid": (run_grid, tuple(WINDOWS)),
    "breakout": (run_breakout, (PIT750,)),
    "curve200": (run_curve, ("nifty500_pit", PIT750)),
}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("section", nargs="?", default="all", choices=[*SECTIONS, "all"])
    parser.add_argument("--universe", choices=list(WINDOWS), help="default: all")
    parser.add_argument(
        "--out-dir", type=Path, default=ROOT / "reports" / "kushagra_momentum"
    )
    args = parser.parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    fetcher = StudyFetcher(BhavcopyPriceFetcher(build_price_fetcher()))
    for name in SECTIONS if args.section == "all" else (args.section,):
        run, universes = SECTIONS[name]
        for universe in universes:
            if args.universe in (None, universe):
                run(universe, fetcher).to_csv(
                    args.out_dir / f"{name}_{universe}.csv", index=False
                )


if __name__ == "__main__":
    main()
