from __future__ import annotations

from datetime import date

import pandas as pd

from screener.backtester.data import (
    apply_splits_only_adjustment,
    warn_unadjustable_fmp_frames,
)
from screener.backtester.historical import run_backtest
from screener.backtester.models import BacktestConfig
from tests.conftest import StubPriceFetcher, make_bars


def _cfg(**overrides) -> BacktestConfig:
    defaults = dict(
        market="us",
        as_of=date(2024, 3, 1),
        hold=5,
        top=1,
        entry_expr="entry_signal > 0",
        exit_expr=None,
        stop_loss=None,
        take_profit=None,
        trailing_stop=None,
        slippage_bps=0.0,
        commission_bps=0.0,
        initial_capital=100_000.0,
        benchmark="SPY",
        strategy_name=None,
        tickers=("AAA",),
    )
    defaults.update(overrides)
    return BacktestConfig(**defaults)


def _split_frame(n: int = 30, split_at: int = 15, ratio: float = 2.0) -> pd.DataFrame:
    idx = pd.bdate_range("2024-01-01", periods=n)
    pre = 100.0 * ratio
    close = [pre] * split_at + [100.0] * (n - split_at)
    factor = [ratio] * split_at + [1.0] * (n - split_at)
    df = pd.DataFrame(
        {
            "open": close,
            "high": close,
            "low": close,
            "close": close,
            "volume": [1_000.0] * n,
            "dividend": [0.0] * n,
            "split_factor": factor,
            "entry_signal": [0.0] * n,
        },
        index=idx,
    )
    return df


def test_flat_price_split_has_no_phantom_drop():
    bars = _split_frame(n=30, split_at=15, ratio=2.0)
    bars.iat[2, bars.columns.get_loc("entry_signal")] = 1.0
    spy = make_bars(n=30, seed=99, open_base=400.0)
    fetcher = StubPriceFetcher({"AAA": bars, "SPY": spy})
    cfg = _cfg(
        as_of=bars.index[2].date(),
        hold=20,
        price_adjustment="splits_only",
    )
    result = run_backtest(cfg, fetcher)

    equity = result.equity_curve
    assert not equity.empty
    base = float(equity.iloc[0])
    assert (equity / base - 1.0).abs().max() < 1e-6, "phantom split drop in equity"
    assert equity.min() > base * 0.99


def test_apply_splits_only_adjustment_back_adjusts_and_fast_paths():
    bars = _split_frame(n=10, split_at=5, ratio=2.0)
    bars.iat[3, bars.columns.get_loc("dividend")] = 4.0
    adjusted = apply_splits_only_adjustment({"AAA": bars})["AAA"]
    assert adjusted["close"].tolist() == [100.0] * 10
    assert adjusted["dividend"].iloc[3] == 2.0
    assert adjusted["volume"].iloc[0] == 2_000.0
    assert adjusted["volume"].iloc[5] == 1_000.0

    flat = bars.copy()
    flat["split_factor"] = 1.0
    out = apply_splits_only_adjustment({"AAA": flat})["AAA"]
    assert out is flat


def test_dividend_pnl_and_equity_endpoint_agree_splits_only():
    bars = make_bars(n=20, seed=61, open_base=100.0)
    bars["entry_signal"] = 0.0
    bars.iat[4, bars.columns.get_loc("entry_signal")] = 1.0
    bars["dividend"] = 0.0
    div_per_share = 1.25
    bars.iat[7, bars.columns.get_loc("dividend")] = div_per_share
    spy = make_bars(n=20, seed=62, open_base=400.0)
    fetcher = StubPriceFetcher({"AAA": bars, "SPY": spy})
    cfg = _cfg(
        as_of=bars.index[4].date(),
        hold=6,
        price_adjustment="splits_only",
    )
    result = run_backtest(cfg, fetcher)

    assert result.trades
    trade = result.trades[0]
    shares = trade.shares

    assert abs(trade.dividend_income - shares * div_per_share) < 1e-9
    capital_pnl = trade.exit_value - trade.entry_cost
    assert abs(trade.pnl - (capital_pnl + shares * div_per_share)) < 1e-9

    endpoint = float(result.equity_curve.iloc[-1])
    total_pnl = sum(t.pnl for t in result.trades)
    assert abs(endpoint - (cfg.initial_capital + total_pnl)) < 1e-9


def test_full_mode_ignores_dividend_column():
    bars = make_bars(n=20, seed=61, open_base=100.0)
    bars["entry_signal"] = 0.0
    bars.iat[4, bars.columns.get_loc("entry_signal")] = 1.0
    spy = make_bars(n=20, seed=62, open_base=400.0)

    bars_with_div = bars.copy()
    bars_with_div["dividend"] = 0.0
    bars_with_div.iat[7, bars_with_div.columns.get_loc("dividend")] = 5.0

    cfg = _cfg(as_of=bars.index[4].date(), hold=6, price_adjustment="full")

    result_div = run_backtest(cfg, StubPriceFetcher({"AAA": bars_with_div, "SPY": spy}))
    result_plain = run_backtest(cfg, StubPriceFetcher({"AAA": bars, "SPY": spy}))

    assert result_div.trades
    assert all(t.dividend_income == 0.0 for t in result_div.trades)
    assert [t.pnl for t in result_div.trades] == [t.pnl for t in result_plain.trades]
    assert result_div.equity_curve.tolist() == result_plain.equity_curve.tolist()


def test_fmp_frame_passes_through_unadjusted_and_warns():
    idx = pd.bdate_range("2024-01-01", periods=10)
    close = [200.0] * 5 + [100.0] * 5
    frame = pd.DataFrame(
        {
            "open": close,
            "high": close,
            "low": close,
            "close": close,
            "volume": [1_000.0] * 10,
            "adj_close": [100.0] * 10,
        },
        index=idx,
    )
    out = warn_unadjustable_fmp_frames({"AAA": frame})["AAA"]
    assert "split_factor" not in out.columns
    assert out["close"].tolist() == close
    adjusted = apply_splits_only_adjustment({"AAA": out})["AAA"]
    assert adjusted["close"].tolist() == close


def test_dividend_step_in_adj_close_is_not_mistaken_for_a_split():
    idx = pd.bdate_range("2024-01-01", periods=8)
    close = [100.0] * 8
    adj_close = [98.5, 98.5, 99.0, 99.0, 99.5, 99.5, 100.0, 100.0]
    frame = pd.DataFrame(
        {
            "open": close,
            "high": close,
            "low": close,
            "close": close,
            "volume": [1_000.0] * 8,
            "adj_close": adj_close,
        },
        index=idx,
    )
    out = warn_unadjustable_fmp_frames({"AAA": frame})["AAA"]
    assert "split_factor" not in out.columns
    assert out["close"].tolist() == close
    adjusted = apply_splits_only_adjustment({"AAA": out})["AAA"]
    assert adjusted["close"].tolist() == close
