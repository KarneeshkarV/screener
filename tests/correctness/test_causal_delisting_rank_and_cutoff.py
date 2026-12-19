from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from screener.backtester import run_backtest, run_rolling_backtest
from screener.backtester.core import _SlotState
from screener.backtester.rolling_simulation import _mark_rank_exits
from tests.conftest import StubPriceFetcher
from tests.correctness.test_equity_execution_sizing_pr2 import _bars, _cfg, _run_engine


@pytest.mark.parametrize("engine", ["historical", "rolling"])
def test_delisting_observation_has_no_future_length_leakage(engine: str) -> None:
    def run(n: int):
        return _run_engine(
            engine,
            {"AAA": _bars(3), "BBB": _bars(n, volume=100)},
            hold=20,
            delisting_haircut=0.5,
        )

    short_res = run(5)
    long_res = run(6)

    assert short_res.equity_curve.iloc[:5].tolist() == (
        long_res.equity_curve.iloc[:5].tolist()
    )
    assert short_res.trades[0].exit_reason == "eod"
    assert short_res.trades[0].exit_date == date(2024, 1, 5)
    assert short_res.trades[0].pnl == pytest.approx(0.0)

    assert long_res.trades[0].exit_reason == "delisted"
    assert long_res.trades[0].exit_date == date(2024, 1, 8)
    assert long_res.trades[0].pnl == pytest.approx(-5000.0)
    assert long_res.equity_curve.iloc[5] == pytest.approx(5000.0)


@pytest.mark.parametrize("engine", ["historical", "rolling"])
def test_future_resumption_does_not_alter_delisting_or_rotation(engine: str) -> None:
    def run(resumed: bool):
        a = _bars(9).iloc[[0, 1, 2, 8] if resumed else [0, 1, 2]].copy()
        if resumed:
            a.iloc[-1, a.columns.get_loc("close")] = 500.0
        b = _bars(9, volume=500)
        r = _run_engine(engine, {"AAA": a, "BBB": b}, hold=20, delisting_haircut=0.25)
        early_trades = [
            (t.ticker, t.entry_date, t.exit_date, t.exit_reason, round(t.exit_price, 6))
            for t in r.trades
            if t.entry_date <= b.index[6].date()
        ]
        return early_trades

    no_resume = run(False)
    with_resume = run(True)
    assert no_resume == with_resume
    assert no_resume[0] == ("AAA", date(2024, 1, 2), date(2024, 1, 8), "delisted", 75.0)
    assert no_resume[1][0] == "BBB"
    assert no_resume[1][1] == date(2024, 1, 9)


@pytest.mark.parametrize("engine", ["historical", "rolling"])
@pytest.mark.parametrize("order_type", ["moo", "moc", "limit"])
def test_future_resumption_does_not_alter_pending_order_cancellation(
    engine: str, order_type: str
) -> None:
    def run(resumed: bool):
        a = _bars(9).iloc[[0, 8] if resumed else [0]].copy()
        b = _bars(9, volume=500).copy()
        if order_type == "limit":
            b["low"] = 90.0
        r = _run_engine(
            engine,
            {"AAA": a, "BBB": b},
            hold=20,
            entry_order_type=order_type,
            entry_limit_bps=500.0 if order_type == "limit" else 0.0,
        )
        return [(t.ticker, t.signal_date, t.entry_date) for t in r.trades]

    no_resume = run(False)
    with_resume = run(True)
    assert no_resume == with_resume
    assert no_resume == [("BBB", date(2024, 1, 4), date(2024, 1, 5))]


def test_missing_final_sessions_detected_via_benchmark_in_single_symbol_rolling() -> (
    None
):
    a = _bars(3)
    b = _bars(9)
    cfg = _cfg(hold=20, delisting_haircut=0.5)

    def run(tickers: tuple[str, ...]):
        r = run_rolling_backtest(
            cfg.validated_update({"tickers": tickers}),
            StubPriceFetcher({"AAA": a, "SPY": b, "BBB": _bars(9, volume=1)}),
            start_date=cfg.as_of,
            end_date=b.index[-1].date(),
        )
        return (
            str(r.equity_curve.index[-1].date()),
            r.trades[0].exit_date,
            r.trades[0].exit_reason,
            r.trades[0].pnl,
        )

    single = run(("AAA",))
    pair = run(("AAA", "BBB"))
    assert single == pair
    assert single == ("2024-01-11", date(2024, 1, 8), "delisted", -5000.0)


def test_missing_final_sessions_detected_via_benchmark_in_single_symbol_historical() -> (
    None
):
    a = _bars(3)
    b = _bars(9)
    cfg = _cfg(hold=20, delisting_haircut=0.5)

    def run(tickers: tuple[str, ...]):
        r = run_backtest(
            cfg.validated_update({"tickers": tickers}),
            StubPriceFetcher({"AAA": a, "SPY": b, "BBB": _bars(9, volume=1)}),
        )
        aaa = next(t for t in r.trades if t.ticker == "AAA")
        return (aaa.exit_date, aaa.exit_reason, aaa.pnl)

    single = run(("AAA",))
    pair = run(("AAA", "BBB"))
    assert single == pair
    assert single == (date(2024, 1, 8), "delisted", -5000.0)


def test_single_symbol_mid_window_halt_and_resumption_is_causal() -> None:
    bench = _bars(9)
    cfg = _cfg(hold=20, delisting_haircut=0.5, tickers=("AAA",))

    def run(resumed: bool):
        a = _bars(9).iloc[[0, 1, 2, 8] if resumed else [0, 1, 2]]
        r = run_rolling_backtest(
            cfg,
            StubPriceFetcher({"AAA": a, "SPY": bench}),
            start_date=cfg.as_of,
            end_date=bench.index[-1].date(),
        )
        return (r.trades[0].exit_date, r.trades[0].exit_reason, r.trades[0].pnl)

    assert run(False) == run(True) == (date(2024, 1, 8), "delisted", -5000.0)


def test_benchmark_calendar_preserves_empty_window_and_mid_window_ipo_semantics() -> (
    None
):
    bench = _bars(10)
    empty_cfg = _cfg(tickers=("AAA",), hold=20)
    empty_res = run_rolling_backtest(
        empty_cfg,
        StubPriceFetcher({"AAA": pd.DataFrame(), "SPY": bench}),
        start_date=bench.index[0].date(),
        end_date=bench.index[-1].date(),
    )
    assert empty_res.trades == []
    assert any(
        "no trading days with price data in rolling window" in w
        for w in empty_res.warnings
    )

    ipo_bars = _bars(5, start=bench.index[5].strftime("%Y-%m-%d"))
    ipo_res = run_rolling_backtest(
        empty_cfg,
        StubPriceFetcher({"AAA": ipo_bars, "SPY": bench}),
        start_date=bench.index[0].date(),
        end_date=bench.index[-1].date(),
    )
    assert ipo_res.equity_curve.index[0] == bench.index[5]
    assert ipo_res.equity_curve.index[-1] == bench.index[-1]


def test_intraday_single_symbol_with_daily_benchmark_keeps_session_bars_clean() -> None:
    intraday_idx = pd.date_range("2024-01-02 09:30", periods=4, freq="1h")
    stock = pd.DataFrame(
        {
            "open": 100.0,
            "high": 101.0,
            "low": 99.0,
            "close": 100.0,
            "volume": 10_000.0,
        },
        index=intraday_idx,
    )
    daily_bench = _bars(6, start="2024-01-02")
    cfg = _cfg(
        as_of=date(2024, 1, 2),
        interval="1h",
        tickers=("AAA",),
        hold=20,
        delisting_haircut=0.5,
    )
    res = run_rolling_backtest(
        cfg,
        StubPriceFetcher({"AAA": stock, "SPY": daily_bench}),
        start_date=date(2024, 1, 2),
        end_date=daily_bench.index[-1].date(),
    )
    # Midnight benchmark timestamp for Jan 2 must not be injected alongside intraday bars.
    assert pd.Timestamp("2024-01-02 00:00:00") not in res.equity_curve.index
    assert res.trades[0].exit_reason == "delisted"
    assert res.trades[0].pnl == pytest.approx(-5000.0)


def test_pending_rank_exit_is_preserved_across_zero_volume_bar() -> None:
    frame = _bars(7)
    frame.iloc[2, frame.columns.get_loc("volume")] = 0.0
    frame["signal"] = [1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    result = _run_engine(
        "rolling",
        {"AAA": frame},
        rank_exit_every=1,
        rank_universe_size=1,
        entry_expr="signal > 0",
        hold=20,
    )
    assert len(result.trades) >= 1
    assert result.trades[0].exit_reason == "rank"
    assert result.trades[0].exit_date == frame.index[3].date()


def test_mark_rank_exits_does_not_clear_already_pending_flag(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "screener.backtester.rolling_simulation._candidate_rows_for_day",
        lambda *args, **kwargs: ([{"ticker": "AAA"}], []),
    )
    state = _SlotState(
        ticker="AAA",
        entry_idx=1,
        entry_date=date(2024, 1, 2),
        entry_fill=100.0,
        signal_date=date(2024, 1, 1),
        rank=1,
        stop_ref=None,
        target_ref=None,
        hold_limit_idx=100,
        peak=100.0,
        exit_signal=None,
        rank_exit=True,
    )
    _mark_rank_exits(
        prev_day=pd.Timestamp("2024-01-03"),
        cfg=_cfg(rank_exit_every=1, rank_universe_size=1),
        candidate_matrices=None,  # type: ignore[arg-type]
        slot_states={0: state},
        warnings=[],
    )
    assert state.rank_exit is True


@pytest.mark.parametrize("unit", ["s", "ms", "us", "ns"])
def test_historical_session_cutoff_handles_coarser_timestamp_units(unit: str) -> None:
    baseline = _bars(10)
    coarser = baseline.copy()
    coarser.index = coarser.index.as_unit(unit)

    res_base = _run_engine("historical", {"AAA": baseline})
    res_unit = _run_engine("historical", {"AAA": coarser})

    assert res_unit.trades
    assert [(t.entry_date, t.exit_date, t.exit_reason) for t in res_unit.trades] == [
        (t.entry_date, t.exit_date, t.exit_reason) for t in res_base.trades
    ]


def test_historical_intraday_ms_cache_resolves_session_cutoff() -> None:
    idx = pd.date_range("2024-01-02 14:30", periods=10, freq="5min").as_unit("ms")
    frame = pd.DataFrame(
        {
            "open": np.full(10, 100.0),
            "high": np.full(10, 101.0),
            "low": np.full(10, 99.0),
            "close": np.full(10, 100.0),
            "volume": np.full(10, 10_000.0),
        },
        index=idx,
    )
    # Include a second day so the last bar on Jan 2 can enter on Jan 3.
    next_idx = pd.date_range("2024-01-03 14:30", periods=6, freq="5min").as_unit("ms")
    frame2 = pd.DataFrame(
        {
            "open": np.full(6, 100.0),
            "high": np.full(6, 101.0),
            "low": np.full(6, 99.0),
            "close": np.full(6, 100.0),
            "volume": np.full(6, 10_000.0),
        },
        index=next_idx,
    )
    combined = pd.concat([frame, frame2])
    cfg = _cfg(as_of=date(2024, 1, 2), interval="5m", tickers=("AAA",), hold=3)
    res = run_backtest(cfg, StubPriceFetcher({"AAA": combined, "SPY": combined}))
    assert len(res.trades) == 1
    assert res.trades[0].signal_date == idx[-1].to_pydatetime()
    assert res.trades[0].entry_date == next_idx[0].to_pydatetime()


@pytest.mark.parametrize("engine", ["historical", "rolling"])
def test_missing_quotes_do_not_use_future_resumption_with_partial_sale_and_rotation(
    engine,
):
    def replay(resume):
        a = _bars(17)
        a.iloc[2, 1] = 105.0
        a.iloc[3:, :4] = 130.0
        a = a.iloc[[0, 1, 2, 12, 13, 14, 15, 16] if resume else [0, 1, 2]]
        b = _bars(17, volume=500)
        c = _bars(17, volume=200).drop(b.index[5:8])
        return _run_engine(
            engine,
            {"AAA": a, "BBB": b, "CCC": c},
            hold=3,
            top=2,
            missing_quote_policy="freeze",
            partial_exits=((0.02, 0.5),),
        )

    never, returned = replay(False), replay(True)
    cutoff = never.equity_curve.index[12]
    pd.testing.assert_series_equal(
        never.equity_curve.iloc[:12], returned.equity_curve.iloc[:12]
    )

    def sales(result):
        return [t for t in result.trades if pd.Timestamp(t.exit_date) < cutoff]

    assert sales(never) == sales(returned)
    assert any(t.ticker == "AAA" and t.shares == 25 for t in sales(never))
    assert any(t.ticker == "BBB" for t in sales(never))
    assert never.unresolved_holdings[0].shares == 25
