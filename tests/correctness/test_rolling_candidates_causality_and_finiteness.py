from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from screener.backtester import BacktestConfig, run_backtest, run_rolling_backtest
from screener.backtester.rolling_candidates import (
    _build_rolling_candidate_matrices,
    _candidate_rows_for_day,
)
from tests.conftest import StubPriceFetcher


def _bars(
    index: pd.DatetimeIndex,
    *,
    price: float = 100.0,
    volume: float = 1_000.0,
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "open": price,
            "high": price + 1.0,
            "low": price - 1.0,
            "close": price,
            "volume": volume,
        },
        index=index,
    )


def _cfg(**overrides) -> BacktestConfig:
    defaults = dict(
        market="us",
        as_of=date(2024, 1, 2),
        hold=20,
        top=1,
        entry_expr="close > 0",
        exit_expr=None,
        stop_loss=None,
        take_profit=None,
        trailing_stop=None,
        slippage_bps=0.0,
        commission_bps=0.0,
        initial_capital=10_000.0,
        benchmark="SPY",
        tickers=("AAA", "BBB"),
        min_price=None,
        min_avg_dollar_volume=None,
    )
    defaults.update(overrides)
    return BacktestConfig(**defaults)


def test_dynamic_universe_daily_eligibility_ignores_future_resumption():
    idx = pd.bdate_range("2024-01-02", periods=10)

    def run(resumed: bool) -> list[tuple[str, date]]:
        a = _bars(idx[[0, 1, 2, 9] if resumed else [0, 1, 2]], volume=1_000.0)
        b = _bars(idx, volume=500.0)
        cfg = _cfg(
            as_of=idx[3].date(),
            dynamic_universe_size=1,
            dynamic_universe_lookback=2,
            dynamic_universe_rebalance="daily",
        )
        result = run_rolling_backtest(
            cfg,
            StubPriceFetcher({"AAA": a, "BBB": b, "SPY": _bars(idx)}),
            start_date=idx[3].date(),
            end_date=idx[-1].date(),
        )
        return [
            (t.ticker, t.entry_date)
            for t in result.trades
            if t.entry_date <= idx[5].date()
        ]

    assert run(False) == run(True) == [("BBB", idx[4].date())]


def test_dynamic_universe_monthly_anchor_ignores_future_resumption():
    idx = pd.bdate_range("2023-12-01", "2024-01-31")
    jan_first_session = idx[idx >= pd.Timestamp("2024-01-01")][0]
    mid_month = idx[idx >= pd.Timestamp("2024-01-15")][0]
    late_jan = idx[-2]

    dec_only = idx[idx < jan_first_session]
    with_future_bar = dec_only.append(pd.DatetimeIndex([late_jan]))

    def build_signals(a_idx: pd.DatetimeIndex, start_ts: pd.Timestamp) -> pd.DataFrame:
        bars = {
            "AAA": _bars(a_idx, volume=2_000.0),
            "BBB": _bars(idx, volume=500.0),
        }
        always = {tv: np.ones(len(df), dtype=bool) for tv, df in bars.items()}
        master = list(idx[idx >= start_ts])
        return _build_rolling_candidate_matrices(
            bars,
            always,
            {},
            master,
            0,
            dynamic_universe_size=1,
            dynamic_universe_lookback=2,
            dynamic_universe_rebalance="monthly",
        ).signal_mat

    sig_stopped = build_signals(dec_only, mid_month)
    sig_resumed = build_signals(with_future_bar, mid_month)
    sig_month_start = build_signals(with_future_bar, jan_first_session).loc[mid_month:]

    pd.testing.assert_frame_equal(sig_stopped, sig_resumed)
    pd.testing.assert_frame_equal(sig_resumed, sig_month_start)
    assert sig_resumed["BBB"].all()
    assert not sig_resumed["AAA"].any()


def test_dynamic_universe_stale_policy_is_past_only_for_daily_and_anchor():
    idx = pd.bdate_range("2023-12-20", "2024-01-25")
    jan_first = idx[idx >= pd.Timestamp("2024-01-01")][0]
    dec_last = idx[idx < jan_first][-1]
    dec_prev = idx[idx < jan_first][-2]
    mid_jan = idx[idx >= pd.Timestamp("2024-01-15")][0]
    late_jan = idx[-1]

    def anchor_mask(a_idx: pd.DatetimeIndex) -> pd.DataFrame:
        bars = {
            "AAA": _bars(a_idx, volume=2_000.0),
            "BBB": _bars(idx, volume=500.0),
        }
        always = {tv: np.ones(len(df), dtype=bool) for tv, df in bars.items()}
        return _build_rolling_candidate_matrices(
            bars,
            always,
            {},
            list(idx[idx >= mid_jan]),
            0,
            dynamic_universe_size=1,
            dynamic_universe_lookback=2,
            dynamic_universe_rebalance="monthly",
            max_stale_sessions=1,
        ).signal_mat

    # One session stale at Jan's anchor (last bar on dec_last): AAA wins the anchor seat
    # regardless of whether it later trades on late_jan.
    one_stale_stopped = anchor_mask(idx[idx <= dec_last])
    one_stale_resumed = anchor_mask(
        idx[idx <= dec_last].append(pd.DatetimeIndex([late_jan]))
    )
    assert not one_stale_stopped["BBB"].any()
    assert not one_stale_resumed["BBB"].any()

    # Two sessions stale at Jan's anchor (last bar on dec_prev): AAA is ineligible
    # even if it later resumes on late_jan, so BBB wins the anchor seat in both cases.
    two_stale_stopped = anchor_mask(idx[idx <= dec_prev])
    two_stale_resumed = anchor_mask(
        idx[idx <= dec_prev].append(pd.DatetimeIndex([late_jan]))
    )
    pd.testing.assert_frame_equal(two_stale_stopped, two_stale_resumed)
    assert two_stale_resumed["BBB"].all()


@pytest.mark.parametrize("bad_close", [float("inf"), float("-inf"), float("nan")])
def test_neither_engine_admits_nonfinite_close_without_filters(bad_close: float):
    idx = pd.bdate_range("2024-01-02", periods=8)
    a = _bars(idx)
    a["dollar_volume"] = 100_000.0
    a.iloc[0, a.columns.get_loc("close")] = bad_close
    cfg = _cfg(
        as_of=idx[0].date(),
        tickers=("AAA",),
        entry_expr="volume > 0",
        min_price=None,
        min_avg_dollar_volume=None,
    )
    fetcher = StubPriceFetcher({"AAA": a, "SPY": _bars(idx)})
    assert not run_backtest(cfg, fetcher).trades
    result = run_rolling_backtest(
        cfg,
        fetcher,
        start_date=idx[0].date(),
        end_date=idx[-1].date(),
    )
    assert not any(t.signal_date == idx[0].date() for t in result.trades)


@pytest.mark.parametrize(
    ("bad_col", "bad_val"),
    [
        ("close", float("inf")),
        ("close", float("-inf")),
        ("close", float("nan")),
        ("dollar_volume", float("inf")),
        ("dollar_volume", float("-inf")),
        ("dollar_volume", float("nan")),
        ("rank_score", float("inf")),
        ("rank_score", float("-inf")),
        ("rank_score", float("nan")),
    ],
)
@pytest.mark.parametrize("sector_neutral", [False, True])
def test_candidate_ranking_rejects_nonfinite_close_turnover_or_score(
    bad_col: str,
    bad_val: float,
    sector_neutral: bool,
):
    idx = pd.bdate_range("2024-01-02", periods=4)
    bad = _bars(idx, price=100.0, volume=1_000.0)
    bad["dollar_volume"] = 100_000.0
    bad["rank_score"] = 5.0
    bad.iloc[1, bad.columns.get_loc(bad_col)] = bad_val

    good_hi = _bars(idx, price=100.0, volume=1_000.0)
    good_hi["dollar_volume"] = 100_000.0
    good_hi["rank_score"] = 2.0

    good_lo = _bars(idx, price=100.0, volume=1_000.0)
    good_lo["dollar_volume"] = 100_000.0
    good_lo["rank_score"] = 1.0

    bars = {"BAD": bad, "HI": good_hi, "LO": good_lo}
    always = {tv: np.ones(len(idx), dtype=bool) for tv in bars}
    matrices = _build_rolling_candidate_matrices(
        bars,
        always,
        {},
        list(idx),
        0,
        sector_neutral=sector_neutral,
        sector_by_tv={"BAD": "TECH", "HI": "TECH", "LO": "TECH"},
        require_next_bar=False,
    )

    rows, _warnings = _candidate_rows_for_day(idx[1], matrices, exclude=set())
    assert [row["ticker"] for row in rows] == ["HI", "LO"]
    assert all(np.isfinite(row["setup_score"]) for row in rows)
    if sector_neutral:
        assert matrices.rank_score_mat is not None
        assert matrices.rank_score_mat.loc[idx[1], "HI"] == pytest.approx(1.0)
        assert matrices.rank_score_mat.loc[idx[1], "LO"] == pytest.approx(-1.0)


def test_dynamic_universe_lagged_adv_recovers_after_nonfinite_turnover():
    idx = pd.bdate_range("2024-01-02", periods=6)
    a = _bars(idx, price=100.0, volume=2_000.0)
    a.iloc[0, a.columns.get_loc("close")] = float("inf")
    b = _bars(idx, price=100.0, volume=500.0)

    bars = {"AAA": a, "BBB": b}
    always = {tv: np.ones(len(idx), dtype=bool) for tv in bars}
    matrices = _build_rolling_candidate_matrices(
        bars,
        always,
        {},
        list(idx),
        0,
        dynamic_universe_size=1,
        dynamic_universe_lookback=2,
        dynamic_universe_rebalance="daily",
        require_next_bar=False,
    )

    # On day 2, AAA's lagged 2-bar window covers bar 0 (inf), so AAA is excluded and BBB wins.
    assert not bool(matrices.signal_mat.loc[idx[2], "AAA"])
    assert bool(matrices.signal_mat.loc[idx[2], "BBB"])
    # On day 3, AAA's lagged 2-bar window covers bars 1 and 2 (both finite), so AAA recovers cleanly.
    assert bool(matrices.signal_mat.loc[idx[3], "AAA"])
    assert not bool(matrices.signal_mat.loc[idx[3], "BBB"])
