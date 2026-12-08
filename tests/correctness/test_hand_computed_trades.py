from __future__ import annotations

from datetime import date

import pytest

from screener.backtester.historical import run_backtest
from screener.backtester.models import BacktestConfig
from screener.backtester.portfolio import Portfolio
from tests.backtest_helpers import simulate_single_ticker
from tests.conftest import StubPriceFetcher
from tests.correctness.fixtures.explicit_bars import (
    bars_s1_buy_and_hold,
    bars_s2_stop_intrabar,
    bars_s3_target_intrabar,
    bars_s4_gap_down,
    bars_s5_gap_up,
    bars_s6_trailing_stop,
    bars_s7_partial_then_time,
    bars_s8_time_exit,
    bars_s9_commission_slippage,
    make_spy_bars,
)

TOL = 1e-6


def _cfg(**overrides) -> BacktestConfig:
    defaults = dict(
        market="us",
        as_of=date(2024, 1, 5),
        hold=100,
        top=1,
        entry_expr="close > 0",
        exit_expr=None,
        stop_loss=None,
        take_profit=None,
        trailing_stop=None,
        slippage_bps=0.0,
        commission_bps=0.0,
        initial_capital=100_000.0,
        benchmark="SPY",
        tickers=("TEST",),
        gap_fills=True,
    )
    defaults.update(overrides)
    return BacktestConfig(**defaults)


class TestS1BuyAndHold:
    def setup_method(self):
        self.bars = bars_s1_buy_and_hold()
        self.cfg = _cfg(hold=100, slippage_bps=0.0)

    def test_layer_a_entry_exit_dates(self):
        out = simulate_single_ticker(self.bars, signal_idx=3, cfg=self.cfg)
        t = out.trade
        assert t is not None
        assert t.entry_date == self.bars.index[4].date(), "signal+1 = entry bar 4"
        assert t.exit_date == self.bars.index[9].date(), "last bar is exit"
        assert t.exit_reason == "eod"

    def test_layer_a_fill_prices(self):
        out = simulate_single_ticker(self.bars, signal_idx=3, cfg=self.cfg)
        t = out.trade
        assert t.entry_price == pytest.approx(100.0, abs=TOL)
        assert t.exit_price == pytest.approx(115.0, abs=TOL)

    def test_layer_b_portfolio_mechanics(self):
        out = simulate_single_ticker(self.bars, signal_idx=3, cfg=self.cfg)
        tr = out.trade
        assert tr is not None
        assert tr.shares == pytest.approx(1000.0, abs=TOL)
        assert tr.entry_cost == pytest.approx(100_000.0, abs=TOL)
        assert tr.exit_value == pytest.approx(115_000.0, abs=TOL)
        assert tr.pnl == pytest.approx(15_000.0, abs=TOL)
        assert tr.return_pct == pytest.approx(0.15, abs=TOL)
        assert out.cash == pytest.approx(115_000.0, abs=TOL)


class TestS2StopIntrabar:
    def setup_method(self):
        self.bars = bars_s2_stop_intrabar()
        self.cfg = _cfg(hold=100, stop_loss=0.05, slippage_bps=0.0)

    def test_layer_a_exit_reason_and_date(self):
        out = simulate_single_ticker(self.bars, signal_idx=3, cfg=self.cfg)
        t = out.trade
        assert t is not None
        assert t.exit_reason == "stop"
        assert t.exit_date == self.bars.index[5].date()

    def test_layer_a_fill_prices(self):
        out = simulate_single_ticker(self.bars, signal_idx=3, cfg=self.cfg)
        t = out.trade
        assert t.entry_price == pytest.approx(100.0, abs=TOL)
        assert t.exit_price == pytest.approx(95.0, abs=TOL)

    def test_layer_b_portfolio_mechanics(self):
        out = simulate_single_ticker(self.bars, signal_idx=3, cfg=self.cfg)
        tr = out.trade
        assert tr is not None
        assert tr.shares == pytest.approx(1000.0, abs=TOL)
        assert tr.entry_cost == pytest.approx(100_000.0, abs=TOL)
        assert tr.exit_value == pytest.approx(95_000.0, abs=TOL)
        assert tr.pnl == pytest.approx(-5_000.0, abs=TOL)
        assert tr.return_pct == pytest.approx(-0.05, abs=TOL)


class TestS3TargetIntrabar:
    def setup_method(self):
        self.bars = bars_s3_target_intrabar()
        self.cfg = _cfg(hold=100, take_profit=0.10, slippage_bps=0.0)

    def test_layer_a_exit_reason_and_date(self):
        out = simulate_single_ticker(self.bars, signal_idx=3, cfg=self.cfg)
        t = out.trade
        assert t is not None
        assert t.exit_reason == "target"
        assert t.exit_date == self.bars.index[5].date()

    def test_layer_a_fill_prices(self):
        out = simulate_single_ticker(self.bars, signal_idx=3, cfg=self.cfg)
        t = out.trade
        assert t.entry_price == pytest.approx(100.0, abs=TOL)
        assert t.exit_price == pytest.approx(110.0, abs=TOL)

    def test_layer_b_portfolio_mechanics(self):
        out = simulate_single_ticker(self.bars, signal_idx=3, cfg=self.cfg)
        tr = out.trade
        assert tr is not None
        assert tr.shares == pytest.approx(1000.0, abs=TOL)
        assert tr.pnl == pytest.approx(10_000.0, abs=TOL)
        assert tr.return_pct == pytest.approx(0.10, abs=TOL)


class TestS4GapDown:
    def setup_method(self):
        self.bars = bars_s4_gap_down()

    def test_gap_fills_true_fill_at_open(self):
        cfg = _cfg(hold=100, stop_loss=0.05, gap_fills=True, slippage_bps=0.0)
        out = simulate_single_ticker(self.bars, signal_idx=3, cfg=cfg)
        t = out.trade
        assert t is not None
        assert t.exit_reason == "stop"
        assert t.exit_date == self.bars.index[5].date()
        assert t.exit_price == pytest.approx(90.0, abs=TOL)

    def test_gap_fills_false_fill_at_stop_ref(self):
        cfg = _cfg(hold=100, stop_loss=0.05, gap_fills=False, slippage_bps=0.0)
        out = simulate_single_ticker(self.bars, signal_idx=3, cfg=cfg)
        t = out.trade
        assert t is not None
        assert t.exit_reason == "stop"
        assert t.exit_price == pytest.approx(95.0, abs=TOL)

    def test_layer_b_gap_fills_true(self):
        cfg = _cfg(hold=100, stop_loss=0.05, gap_fills=True, slippage_bps=0.0)
        out = simulate_single_ticker(self.bars, signal_idx=3, cfg=cfg)
        tr = out.trade
        assert tr is not None
        assert tr.pnl == pytest.approx(-10_000.0, abs=TOL)
        assert tr.return_pct == pytest.approx(-0.10, abs=TOL)

    def test_layer_b_gap_fills_false(self):
        cfg = _cfg(hold=100, stop_loss=0.05, gap_fills=False, slippage_bps=0.0)
        out = simulate_single_ticker(self.bars, signal_idx=3, cfg=cfg)
        tr = out.trade
        assert tr is not None
        assert tr.pnl == pytest.approx(-5_000.0, abs=TOL)
        assert tr.return_pct == pytest.approx(-0.05, abs=TOL)


class TestS5GapUp:
    def setup_method(self):
        self.bars = bars_s5_gap_up()
        self.cfg = _cfg(hold=100, take_profit=0.10, gap_fills=True, slippage_bps=0.0)

    def test_layer_a_fill_at_open(self):
        out = simulate_single_ticker(self.bars, signal_idx=3, cfg=self.cfg)
        t = out.trade
        assert t is not None
        assert t.exit_reason == "target"
        assert t.exit_date == self.bars.index[5].date()
        assert t.exit_price == pytest.approx(115.0, abs=TOL)

    def test_layer_b_portfolio_mechanics(self):
        out = simulate_single_ticker(self.bars, signal_idx=3, cfg=self.cfg)
        tr = out.trade
        assert tr is not None
        assert tr.pnl == pytest.approx(15_000.0, abs=TOL)
        assert tr.return_pct == pytest.approx(0.15, abs=TOL)


class TestS6TrailingStop:
    def setup_method(self):
        self.bars = bars_s6_trailing_stop()
        self.cfg = _cfg(hold=100, trailing_stop=0.10, slippage_bps=0.0)

    def test_layer_a_peak_and_exit(self):
        out = simulate_single_ticker(self.bars, signal_idx=3, cfg=self.cfg)
        t = out.trade
        assert t is not None
        assert t.exit_reason == "trail"
        assert t.exit_date == self.bars.index[6].date()

    def test_layer_a_fill_at_trail_ref(self):
        out = simulate_single_ticker(self.bars, signal_idx=3, cfg=self.cfg)
        t = out.trade
        assert t.exit_price == pytest.approx(108.0, abs=TOL)

    def test_layer_b_portfolio_mechanics(self):
        out = simulate_single_ticker(self.bars, signal_idx=3, cfg=self.cfg)
        tr = out.trade
        assert tr is not None
        assert tr.shares == pytest.approx(1000.0, abs=TOL)
        assert tr.pnl == pytest.approx(8_000.0, abs=TOL)
        assert tr.return_pct == pytest.approx(0.08, abs=TOL)


class TestS7PartialThenTime:
    def setup_method(self):
        self.bars = bars_s7_partial_then_time()
        self.as_of = self.bars.index[3].date()
        spy = make_spy_bars(len(self.bars))
        self.fetcher = StubPriceFetcher({"TEST": self.bars, "SPY": spy})
        self.cfg = _cfg(
            as_of=self.as_of,
            hold=5,
            partial_exits=((0.10, 0.5),),
            slippage_bps=0.0,
            gap_fills=True,
        )

    def test_layer_a_two_trades_emitted(self):
        result = run_backtest(self.cfg, self.fetcher)
        trades = result.trades
        assert len(trades) == 2, (
            f"expected 2 trades (partial + time), got {len(trades)}"
        )

    def test_layer_a_partial_exit_reason_and_date(self):
        result = run_backtest(self.cfg, self.fetcher)
        partial = next(t for t in result.trades if t.exit_reason == "target")
        assert partial.exit_date == self.bars.index[5].date()
        assert partial.exit_price == pytest.approx(110.0, abs=TOL)

    def test_layer_a_time_exit_reason_and_date(self):
        result = run_backtest(self.cfg, self.fetcher)
        time_t = next(t for t in result.trades if t.exit_reason == "time")
        assert time_t.exit_date == self.bars.index[9].date()
        assert time_t.exit_price == pytest.approx(112.0, abs=TOL)

    def test_layer_b_partial_pnl(self):
        result = run_backtest(self.cfg, self.fetcher)
        partial = next(t for t in result.trades if t.exit_reason == "target")
        assert partial.shares == pytest.approx(500.0, abs=TOL)
        assert partial.entry_cost == pytest.approx(50_000.0, abs=TOL)
        assert partial.exit_value == pytest.approx(55_000.0, abs=TOL)
        assert partial.pnl == pytest.approx(5_000.0, abs=TOL)

    def test_layer_b_time_pnl(self):
        result = run_backtest(self.cfg, self.fetcher)
        time_t = next(t for t in result.trades if t.exit_reason == "time")
        assert time_t.shares == pytest.approx(500.0, abs=TOL)
        assert time_t.entry_cost == pytest.approx(50_000.0, abs=TOL)
        assert time_t.exit_value == pytest.approx(56_000.0, abs=TOL)
        assert time_t.pnl == pytest.approx(6_000.0, abs=TOL)

    def test_layer_b_final_cash(self):
        result = run_backtest(self.cfg, self.fetcher)
        assert result.equity_curve.iloc[-1] == pytest.approx(111_000.0, abs=TOL)


class TestS8TimeExit:
    def setup_method(self):
        self.bars = bars_s8_time_exit()
        self.cfg = _cfg(hold=3, slippage_bps=0.0)

    def test_layer_a_exit_reason_and_date(self):
        out = simulate_single_ticker(self.bars, signal_idx=3, cfg=self.cfg)
        t = out.trade
        assert t is not None
        assert t.exit_reason == "time"
        assert t.exit_date == self.bars.index[7].date()

    def test_layer_a_fill_price(self):
        out = simulate_single_ticker(self.bars, signal_idx=3, cfg=self.cfg)
        assert out.trade.exit_price == pytest.approx(105.0, abs=TOL)

    def test_layer_b_portfolio_mechanics(self):
        out = simulate_single_ticker(self.bars, signal_idx=3, cfg=self.cfg)
        tr = out.trade
        assert tr is not None
        assert tr.shares == pytest.approx(1000.0, abs=TOL)
        assert tr.entry_cost == pytest.approx(100_000.0, abs=TOL)
        assert tr.exit_value == pytest.approx(105_000.0, abs=TOL)
        assert tr.pnl == pytest.approx(5_000.0, abs=TOL)
        assert tr.return_pct == pytest.approx(0.05, abs=TOL)


class TestS9CommissionSlippage:
    ENTRY_REF = 100.5
    SLIPPAGE_BPS = 10.0
    ENTRY_FILL = 100.5 * 1.001
    SHARES = 100_000 / (100.5 * 1.001)
    TAKE_PROFIT = 0.185
    GAP_OPEN = 119.4
    EXIT_FILL = 119.4 * 0.999
    EXIT_VALUE = SHARES * (119.4 * 0.999)
    PNL = EXIT_VALUE - 100_000.0
    RETURN_PCT = PNL / 100_000.0

    def setup_method(self):
        self.bars = bars_s9_commission_slippage()
        self.cfg = _cfg(
            hold=100,
            take_profit=self.TAKE_PROFIT,
            slippage_bps=self.SLIPPAGE_BPS,
            gap_fills=True,
        )

    def test_layer_a_entry_fill_with_slippage(self):
        out = simulate_single_ticker(self.bars, signal_idx=3, cfg=self.cfg)
        t = out.trade
        assert t is not None
        assert t.entry_price == pytest.approx(self.ENTRY_FILL, abs=TOL)

    def test_layer_a_gap_fill_target(self):
        out = simulate_single_ticker(self.bars, signal_idx=3, cfg=self.cfg)
        t = out.trade
        assert t.exit_reason == "target"
        assert t.exit_date == self.bars.index[5].date()
        assert t.exit_price == pytest.approx(self.EXIT_FILL, abs=TOL)

    def test_layer_b_shares_match_plan(self):
        out = simulate_single_ticker(self.bars, signal_idx=3, cfg=self.cfg)
        tr = out.trade
        assert tr is not None
        assert tr.shares == pytest.approx(self.SHARES, abs=TOL)
        assert abs(tr.shares - 994.0308) < 0.0001

    def test_layer_b_pnl_match_plan(self):
        out = simulate_single_ticker(self.bars, signal_idx=3, cfg=self.cfg)
        tr = out.trade
        assert tr is not None
        assert tr.pnl == pytest.approx(self.PNL, abs=TOL)
        assert abs(tr.pnl - 18568.5956) < 0.001

    def test_layer_b_entry_cost_exact(self):
        out = simulate_single_ticker(self.bars, signal_idx=3, cfg=self.cfg)
        tr = out.trade
        assert tr is not None
        assert tr.entry_cost == pytest.approx(100_000.0, abs=TOL)


class TestS10SlotCeiling:
    INITIAL = 100_000.0
    SLOTS = 2
    FIRST_SLOT = 50_000.0
    GROWN_SLOT = 57_500.0
    REALIZED_AFTER_WIN = 115_000.0

    @staticmethod
    def _book(compounding: bool) -> Portfolio:
        portfolio = Portfolio(
            TestS10SlotCeiling.INITIAL,
            TestS10SlotCeiling.SLOTS,
            compounding=compounding,
        )
        for ticker, price in (("AAA", 100.0), ("BBB", 50.0)):
            portfolio.assign(ticker, rank=1, signal_date=date(2024, 1, 2))
            portfolio.open(
                ticker, date(2024, 1, 2), price, budget=portfolio.entry_budget()
            )
        portfolio.close("AAA", date(2024, 2, 1), 130.0, "time")
        return portfolio

    def test_slots_opened_at_the_same_moment_are_equal(self):
        portfolio = Portfolio(self.INITIAL, self.SLOTS)
        first = portfolio.entry_budget()
        portfolio.assign("AAA", rank=1, signal_date=date(2024, 1, 2))
        portfolio.open("AAA", date(2024, 1, 2), 100.0, budget=first)
        assert first == pytest.approx(self.FIRST_SLOT, abs=TOL)
        assert portfolio.entry_budget() == pytest.approx(self.FIRST_SLOT, abs=TOL)

    def test_realized_equity_is_initial_capital_plus_realized_pnl(self):
        portfolio = self._book(compounding=True)
        assert portfolio.realized_equity() == pytest.approx(
            self.REALIZED_AFTER_WIN, abs=TOL
        )
        assert portfolio.cash() == pytest.approx(65_000.0, abs=TOL)

    def test_compounded_ceiling_is_realized_equity_over_slots(self):
        portfolio = self._book(compounding=True)
        assert portfolio.current_slot_capital() == pytest.approx(
            self.GROWN_SLOT, abs=TOL
        )
        assert portfolio.entry_budget() == pytest.approx(self.GROWN_SLOT, abs=TOL)

    def test_frozen_ceiling_stays_at_day_one_and_leaves_cash_idle(self):
        portfolio = self._book(compounding=False)
        assert portfolio.realized_equity() == pytest.approx(
            self.REALIZED_AFTER_WIN, abs=TOL
        )
        assert portfolio.current_slot_capital() == pytest.approx(
            self.FIRST_SLOT, abs=TOL
        )
        assert portfolio.entry_budget() == pytest.approx(self.FIRST_SLOT, abs=TOL)
        assert portfolio.cash() - portfolio.entry_budget() == pytest.approx(
            15_000.0, abs=TOL
        )

    def test_refill_resizes_only_the_successor_slot(self):
        portfolio = self._book(compounding=True)
        portfolio.assign("CCC", rank=1, signal_date=date(2024, 2, 1))
        position = portfolio.open(
            "CCC", date(2024, 2, 1), 10.0, budget=portfolio.entry_budget()
        )
        assert position.shares == pytest.approx(5_750.0, abs=TOL)
        assert portfolio.cash() == pytest.approx(7_500.0, abs=TOL)
        assert portfolio.realized_equity() == pytest.approx(
            self.REALIZED_AFTER_WIN, abs=TOL
        )
        held = portfolio.get_position("BBB")
        assert held is not None
        assert held.shares * held.entry_fill == pytest.approx(self.FIRST_SLOT, abs=TOL)
