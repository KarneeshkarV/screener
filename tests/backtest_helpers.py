from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from screener.backtester.core import _make_slot_state
from screener.backtester.costs import cost_model_from_config
from screener.backtester.day_loop import DayLoop, _force_close_open_slots
from screener.backtester.fills import FillModel
from screener.backtester.models import BacktestConfig, Trade
from screener.backtester.portfolio import Portfolio
from screener.backtester.workflow import BacktestRequest


def rolling_request(**overrides: Any) -> BacktestRequest:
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


@dataclass(frozen=True)
class SingleTickerResult:
    trades: tuple[Trade, ...]
    warning: str | None
    cash: float
    fees_paid: dict[str, float]

    @property
    def trade(self) -> Trade | None:
        return self.trades[-1] if self.trades else None


def simulate_single_ticker(
    bars: pd.DataFrame,
    signal_idx: int,
    cfg: BacktestConfig,
    exit_ast: Any = None,
    *,
    ticker: str = "TEST",
    rank: int = 1,
) -> SingleTickerResult:
    portfolio = Portfolio(
        cfg.initial_capital,
        slot_count=max(cfg.top, 1),
        cost_model=cost_model_from_config(cfg),
        compounding=cfg.compounding,
    )
    fill_model = FillModel(cfg, cost_model=portfolio.cost_model)
    entry_budget = portfolio.entry_budget()
    state, warning = _make_slot_state(
        ticker=ticker,
        bars=bars,
        signal_idx=signal_idx,
        cfg=cfg,
        exit_ast=exit_ast,
        rank=rank,
        fill_model=fill_model,
        entry_budget=entry_budget,
    )
    if state is None:
        return SingleTickerResult(
            trades=(),
            warning=warning,
            cash=portfolio.cash(),
            fees_paid=dict(portfolio.fees_paid),
        )

    portfolio.assign(ticker, state.rank, state.signal_date)
    portfolio.open(
        ticker=ticker,
        entry_date=state.entry_date,
        entry_price=state.entry_fill,
        budget=entry_budget,
        shares=state.entry_shares,
    )
    slot_states = {0: state}
    slot_bars = {0: bars}
    day_loop = DayLoop(
        portfolio=portfolio,
        cfg=cfg,
        slot_states=slot_states,
        slot_bars=slot_bars,
        fill_model=fill_model,
    )
    for day in bars.index[state.entry_idx + 1 :]:
        day_loop.process_exits_for_day(day)
    _force_close_open_slots(
        slot_states=slot_states,
        slot_bars=slot_bars,
        cfg=cfg,
        portfolio=portfolio,
        end_ts=bars.index[-1],
        fill_model=fill_model,
    )
    trades = tuple(portfolio.closed_trades())
    return SingleTickerResult(
        trades=trades,
        warning=None,
        cash=portfolio.cash(),
        fees_paid=dict(portfolio.fees_paid),
    )
