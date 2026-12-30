import argparse
import json

import numpy as np
import pandas as pd
import pytest

from scripts import run_blog_momentum, verify_blog_backtests
from scripts.blog_momentum_rules import (
    blog_momentum_columns,
    prepare_blog_trend_filters,
    prepare_chan_log_ma,
    prepare_chan_return_rank,
    prepare_chan_weighted_rank,
    register_blog_momentum_rules,
)
from scripts.blog_monthly_rules import prepare_blog_monthly
from screener.backtester import BacktestConfig, run_rolling_backtest
from screener.strategies.spec import (
    ExpressionStrategySpec,
    PrepareCtx,
    resolve_strategy_spec,
)
from tests.conftest import StubPriceFetcher


def test_chan_full_year_return_does_not_skip_recent_month():
    close = pd.Series(np.arange(1, 301, dtype=float))
    result = blog_momentum_columns(pd.DataFrame({"close": close}))
    assert np.isnan(result.loc[251, "chan_return_12m"])
    assert result.loc[252, "chan_return_12m"] == 252
    assert result.loc[299, "chan_return_12m"] == close[299] / close[47] - 1


def test_chan_weighted_momentum_formula():
    close = pd.Series(np.exp(np.arange(300) / 1000))
    result = blog_momentum_columns(pd.DataFrame({"close": close}))
    expected = (
        sum(
            weight * (close[299] / close[299 - window] - 1)
            for weight, window in ((12, 21), (4, 63), (2, 126), (1, 252))
        )
        / 19
    )
    assert np.isclose(result.loc[299, "chan_weighted_13612"], expected)


def test_chan_crossover_uses_log_prices():
    close = pd.Series(np.arange(1, 301, dtype=float))
    result = blog_momentum_columns(pd.DataFrame({"close": close}))
    expected = np.log(close).rolling(7).mean() - np.log(close).rolling(10).mean()
    pd.testing.assert_series_equal(
        result["chan_log_ma_7_10"], expected, check_names=False
    )


def test_blog_momentum_has_no_future_price_dependency():
    bars = pd.DataFrame({"close": np.exp(np.arange(400) / 1000)})
    original = blog_momentum_columns(bars)
    bars.loc[301:, "close"] *= 10
    changed = blog_momentum_columns(bars)
    pd.testing.assert_frame_equal(original.loc[:300], changed.loc[:300])


def test_blog_rules_prepare_identical_exits_for_us_and_india():
    from datetime import date
    from screener.backtester.data import build_price_fetcher

    index = pd.bdate_range("2020-01-02", periods=320)
    close = pd.Series(np.exp(np.arange(len(index)) / 1000), index=index)
    bars = pd.DataFrame(
        {
            "open": close,
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "volume": 1_000_000.0,
        },
        index=index,
    )
    us_ctx = PrepareCtx(
        market="us",
        benchmark="SPY",
        bars_by_tv={"SPY": bars},
        price_panel={"SPY": bars},
        tv_symbols=["SPY"],
        start=date(2020, 1, 2),
        end=date(2021, 12, 31),
        fetcher=build_price_fetcher(),
        warnings=[],
    )
    india_ctx = us_ctx.model_copy(update={"market": "india", "benchmark": "^NSEI"})

    for prepare in (
        prepare_blog_trend_filters,
        prepare_chan_return_rank,
        prepare_chan_weighted_rank,
        prepare_chan_log_ma,
        prepare_blog_monthly,
    ):
        pd.testing.assert_frame_equal(prepare(us_ctx)["SPY"], prepare(india_ctx)["SPY"])


@pytest.fixture
def registered_blog_rules():
    from screener.strategies.spec import registry

    before = set(registry.names())
    register_blog_momentum_rules()
    added = set(registry.names()) - before
    try:
        yield
    finally:
        for name in added:
            registry.remove(name)


def test_us_daily_blog_rule_exits_at_next_session_open(registered_blog_rules):
    spec = resolve_strategy_spec("unger_donchian5")
    assert isinstance(spec, ExpressionStrategySpec)

    index = pd.bdate_range("2022-01-03", periods=280)
    close = 100.0 + np.arange(len(index), dtype=float)
    open_ = close.copy()
    # Stay in an uptrend through bar 265, then break below the 5-day low on bar 266.
    close[266:] = 300.0
    open_[267] = 294.5
    close[267] = 301.0
    bars = pd.DataFrame(
        {
            "open": open_,
            "high": np.maximum(open_, close) + 0.1,
            "low": np.minimum(open_, close) - 0.1,
            "close": close,
            "volume": np.full(len(index), 1_000_000.0),
        },
        index=index,
    )
    cfg = BacktestConfig(
        market="us",
        as_of=index[260].date(),
        benchmark="SPY",
        tickers=("AAA",),
        strategy_name="unger_donchian5",
        entry_expr=spec.entry,
        exit_expr=spec.exit,
        hold=100,
        top=1,
        initial_capital=100_000.0,
        stop_loss=None,
        take_profit=None,
        trailing_stop=None,
        slippage_bps=0.0,
        commission_bps=0.0,
        cost_model="flat",
        min_price=None,
        min_avg_dollar_volume=None,
    )
    result = run_rolling_backtest(
        cfg,
        StubPriceFetcher({"AAA": bars, "SPY": bars}),
        start_date=index[260].date(),
        end_date=index[275].date(),
    )
    assert len(result.trades) == 1
    trade = result.trades[0]
    assert trade.exit_reason == "exit_expr"
    assert trade.exit_date == index[267].date()
    assert trade.exit_price == pytest.approx(294.5)


def test_us_monthly_blog_rule_exits_at_next_session_open(registered_blog_rules):
    spec = resolve_strategy_spec("alvarez_monthly_sma10")
    assert isinstance(spec, ExpressionStrategySpec)

    index = pd.bdate_range("2021-01-04", periods=450)
    close = np.linspace(100.0, 300.0, len(index))
    ends = pd.Series(index, index=index).groupby(index.to_period("M")).last()
    month_ends = pd.DatetimeIndex(ends.values)
    # Past the 350-bar lookback, enter on month_ends[17] and trigger exit on month_ends[18].
    entry_signal_day = month_ends[17]
    signal_day = month_ends[18]
    signal_pos = index.get_loc(signal_day)
    assert isinstance(signal_pos, int)
    next_open_day = index[signal_pos + 1]
    close[signal_pos:] = 80.0
    open_ = close.copy()
    open_[signal_pos + 1] = 77.25
    close[signal_pos + 1] = 82.0
    bars = pd.DataFrame(
        {
            "open": open_,
            "high": np.maximum(open_, close) + 0.5,
            "low": np.minimum(open_, close) - 0.5,
            "close": close,
            "volume": np.full(len(index), 1_000_000.0),
        },
        index=index,
    )
    cfg = BacktestConfig(
        market="us",
        as_of=entry_signal_day.date(),
        benchmark="SPY",
        tickers=("AAA",),
        strategy_name="alvarez_monthly_sma10",
        entry_expr=spec.entry,
        exit_expr=spec.exit,
        hold=100,
        top=1,
        initial_capital=100_000.0,
        stop_loss=None,
        take_profit=None,
        trailing_stop=None,
        slippage_bps=0.0,
        commission_bps=0.0,
        cost_model="flat",
        min_price=None,
        min_avg_dollar_volume=None,
    )
    result = run_rolling_backtest(
        cfg,
        StubPriceFetcher({"AAA": bars, "SPY": bars}),
        start_date=entry_signal_day.date(),
        end_date=index[signal_pos + 5].date(),
    )
    assert len(result.trades) == 1
    trade = result.trades[0]
    assert trade.exit_reason == "exit_expr"
    assert trade.exit_date == next_open_day.date()
    assert trade.exit_price == pytest.approx(77.25)


def test_frozen_blog_bars_replay_without_provider(tmp_path):
    from datetime import date
    from scripts.run_blog_momentum import FrozenStudyFetcher

    class OfflineProvider:
        def fetch(self, tickers, start, end):
            raise AssertionError("Frozen replay must not call a provider")

    frame = pd.DataFrame(
        {
            "open": [100.0, 101.0],
            "high": [100.0, 101.0],
            "low": [100.0, 101.0],
            "close": [100.0, 101.0],
            "volume": [10, 10],
        },
        index=pd.to_datetime(["2020-01-02", "2020-01-03"]),
    )
    frame.to_parquet(tmp_path / "SPY.parquet")
    frozen = FrozenStudyFetcher(OfflineProvider(), tmp_path)
    result = frozen.fetch(["SPY"], date(2020, 1, 3), date(2020, 1, 3))
    pd.testing.assert_frame_equal(result["SPY"], frame.iloc[1:])


def test_frozen_blog_bars_remove_zero_volume_placeholders(tmp_path):
    from datetime import date
    from scripts.run_blog_momentum import FrozenStudyFetcher

    class OfflineProvider:
        def fetch(self, tickers, start, end):
            raise AssertionError("Unexpected acquisition")

    frame = pd.DataFrame(
        {
            "open": [100.0, 101.0],
            "high": [100.0, 101.0],
            "low": [100.0, 101.0],
            "close": [100.0, 101.0],
            "volume": [0, 10],
        },
        index=pd.to_datetime(["2020-01-02", "2020-01-03"]),
    )
    frame.to_parquet(tmp_path / "SPY.parquet")
    result = FrozenStudyFetcher(OfflineProvider(), tmp_path).fetch(
        ["SPY"], date(2020, 1, 1), date(2020, 1, 3)
    )
    pd.testing.assert_frame_equal(result["SPY"], frame.iloc[1:])


def test_alvarez_confirmation_and_unger_slope_formulas():
    from datetime import date
    from screener.backtester.data import build_price_fetcher

    close = pd.Series(np.arange(1, 301, dtype=float))
    bars = pd.DataFrame({"close": close, "high": close + 1, "low": close - 1})
    ctx = PrepareCtx(
        market="india",
        benchmark="^NSEI",
        bars_by_tv={"TEST": bars},
        price_panel={"TEST": bars},
        tv_symbols=["TEST"],
        start=date(2020, 1, 1),
        end=date(2025, 12, 31),
        fetcher=build_price_fetcher(),
        warnings=[],
    )
    result = prepare_blog_trend_filters(ctx)["TEST"]
    assert result.loc[202, "alvarez_ma200_confirm3"] == 1
    assert result.loc[200, "alvarez_ma200_confirm3"] == 0
    expected_slope = close.rolling(200).mean().diff(50)
    pd.testing.assert_series_equal(
        result["unger_sma200_slope50"], expected_slope, check_names=False
    )
    expected_breakout = close - bars.high.rolling(5).max().shift(1)
    pd.testing.assert_series_equal(
        result["unger_donchian5"], expected_breakout, check_names=False
    )


def test_blog_momentum_invalid_prices_do_not_produce_rank():
    bars = pd.DataFrame({"close": np.ones(300)})
    bars.loc[299, "close"] = 0
    result = blog_momentum_columns(bars)
    assert np.isnan(result.loc[299, "chan_return_12m"])
    assert np.isnan(result.loc[299, "chan_weighted_13612"])


STUDY_SESSIONS = pd.bdate_range("2023-01-02", periods=300)


def _study_bars(quoted_sessions):
    close = 100 + np.arange(quoted_sessions) * 0.5
    return pd.DataFrame(
        {
            "open": close,
            "high": close + 0.5,
            "low": close - 0.5,
            "close": close,
            "volume": np.full(quoted_sessions, 1e6),
        },
        index=STUDY_SESSIONS[:quoted_sessions],
    )


@pytest.fixture
def blog_study(tmp_path, monkeypatch):
    study_dir = tmp_path / "reports/blog_momentum/offline"
    bars_dir = study_dir / "us_etfs_bars"
    bars_dir.mkdir(parents=True)
    monkeypatch.setattr(run_blog_momentum, "register_blog_momentum_rules", lambda: None)
    monkeypatch.setattr(run_blog_momentum, "build_price_fetcher", lambda: None)
    monkeypatch.setattr(run_blog_momentum, "ETF_SYMBOLS", {"us": ("AAA",)})
    monkeypatch.setattr(
        verify_blog_backtests, "__file__", str(tmp_path / "scripts/verify.py")
    )

    def run(missing_sessions):
        _study_bars(300).to_parquet(bars_dir / "SPY.parquet")
        _study_bars(300 - missing_sessions).to_parquet(bars_dir / "AAA.parquet")
        run_blog_momentum.run_blog_study(
            argparse.Namespace(
                start=STUDY_SESSIONS[270].date(),
                end=STUDY_SESSIONS[-1].date(),
                out_dir=str(study_dir),
                markets=["us"],
                assets=["etfs"],
                strategies=["momentum_12_1"],
            )
        )
        (row,) = json.loads((study_dir / "summary.json").read_text())
        return row, study_dir / row["cell"], bars_dir / "AAA.parquet"

    return run


@pytest.mark.parametrize(
    ("missing_sessions", "exit_reason"), [(1, "eod"), (3, "delisted"), (10, "delisted")]
)
def test_early_history_end_marks_blog_cell_provisional(
    blog_study, missing_sessions, exit_reason
):
    row, cell_dir, _ = blog_study(missing_sessions)
    trades = pd.read_csv(cell_dir / "trades.csv")
    assert trades.exit_reason.tolist() == [exit_reason]
    assert (row["status"], row["early_history_exits"]) == ("provisional", 1)
    assert "PROVISIONAL: 1 early" in (cell_dir / "warnings.json").read_text()
    (saved,) = json.loads((cell_dir / "early_history_exits.json").read_text())
    assert (saved["ticker"], saved["exit_reason"]) == ("AAA", exit_reason)


def test_full_history_blog_cell_is_completed(blog_study):
    row, cell_dir, _ = blog_study(0)
    assert pd.read_csv(cell_dir / "trades.csv").exit_reason.tolist() == ["eod"]
    assert (row["status"], row["early_history_exits"]) == ("completed", 0)
    assert not (cell_dir / "early_history_exits.json").exists()


@pytest.mark.parametrize("placeholder_sessions", [0, 10])
def test_blog_verifier_accepts_delisted_exit(blog_study, placeholder_sessions):
    row, _, bars_path = blog_study(10)
    bars = _study_bars(290 + placeholder_sessions)
    bars.loc[STUDY_SESSIONS[290] :, "volume"] = 0
    bars.to_parquet(bars_path)
    verify_blog_backtests.verify_blog_backtests()
    checks = json.loads((bars_path.parents[2] / "verification.json").read_text())
    assert [(check["cell"], check["trades"]) for check in checks] == [(row["cell"], 1)]


@pytest.mark.parametrize(
    ("missing_sessions", "fill"),
    [(10, "entry_date"), (0, "entry_date"), (0, "exit_date")],
)
@pytest.mark.parametrize("bar_missing", [True, False])
def test_blog_verifier_rejects_non_trading_fill(
    blog_study, missing_sessions, fill, bar_missing
):
    _, cell_dir, bars_path = blog_study(missing_sessions)
    fill_day = pd.Timestamp(pd.read_csv(cell_dir / "trades.csv")[fill].item())
    bars = pd.read_parquet(bars_path)
    if bar_missing:
        bars = bars.drop(index=fill_day)
    else:
        bars.loc[fill_day, "volume"] = 0
    bars.to_parquet(bars_path)
    with pytest.raises(
        KeyError if bar_missing else ValueError,
        match=str(fill_day.date()) if bar_missing else f"non-trading fill.*{fill}",
    ):
        verify_blog_backtests.verify_blog_backtests()
