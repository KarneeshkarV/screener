from datetime import date
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import scripts.kushagra_sharpe_momentum as study
from scripts.kushagra_sharpe_momentum import (
    StudyFetcher,
    curve_gate,
    idle_sessions,
    make_request,
    prepare,
    run_book,
    with_idle_returns,
)

DAYS = pd.bdate_range("2020-01-01", periods=560)
WINDOW = (DAYS[300].date(), DAYS[-1].date())


def _frame(drift: float, seed: int) -> pd.DataFrame:
    noise = np.random.default_rng(seed).normal(drift, 0.01, len(DAYS))
    close = pd.Series(100 * np.cumprod(1 + noise), index=DAYS)
    return pd.DataFrame(
        {
            "open": close,
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "volume": 1_000_000.0,
        }
    )


class FakePrices:
    def __init__(self) -> None:
        self.calls = 0

    def fetch(self, tickers, start: date, end: date) -> dict[str, pd.DataFrame]:
        self.calls += 1
        return {
            ticker: _frame(0.002 - 0.0005 * seed, seed)
            for seed, ticker in enumerate(tickers)
        }


@pytest.fixture
def fetcher(monkeypatch) -> StudyFetcher:
    monkeypatch.setitem(study.WINDOWS, study.STATIC, WINDOW)
    monkeypatch.setattr(study, "latest_nifty500", lambda: ["AAA.NS", "BBB.NS"])
    return StudyFetcher(FakePrices())


def test_fetcher_loads_once_and_adds_the_gate(fetcher):
    fetcher.fetch(["AAA.NS"], *WINDOW)
    fetcher.gate = pd.Series([0.0], index=DAYS[[10]])
    frame = fetcher.fetch(["AAA.NS"], *WINDOW)["AAA.NS"]
    assert fetcher.inner.calls == 1
    assert frame["curve_on"].iloc[:10].eq(1).all()
    assert frame["curve_on"].iloc[10:].eq(0).all()
    fetcher.gate = None
    assert "curve_on" not in fetcher.fetch(["AAA.NS"], *WINDOW)["AAA.NS"]


def test_engine_sells_at_the_open_after_the_gate_closes_and_buys_back(fetcher):
    gate = pd.Series(1.0, index=DAYS)
    gate.iloc[400:420] = 0.0
    fetcher.gate = gate
    prepared, config = prepare(
        make_request("sharpe_1y", study.STATIC, gated=True), fetcher
    )
    result = run_book(prepared, config, 2)
    exits = {str(trade.exit_date)[:10] for trade in result.trades[:2]}
    entries = {str(trade.entry_date)[:10] for trade in result.trades[2:4]}
    assert exits == {str(DAYS[401].date())}
    assert entries == {str(DAYS[421].date())}
    idle = idle_sessions(result)
    assert list(idle.index[idle]) == list(DAYS[402:421])


def test_open_gate_gives_the_ungated_result(fetcher):
    plain = run_book(*prepare(make_request("sharpe_1y", study.STATIC), fetcher), 1)
    fetcher.gate = pd.Series(1.0, index=DAYS)
    gated = run_book(
        *prepare(make_request("sharpe_1y", study.STATIC, gated=True), fetcher), 1
    )
    pd.testing.assert_series_equal(plain.equity_curve, gated.equity_curve)


def test_curve_gate_waits_for_the_window_and_uses_only_past_closes():
    equity = pd.Series(np.r_[np.linspace(100, 200, 250), np.full(60, 90.0)], DAYS[:310])
    gate = curve_gate(equity, "daily")
    assert gate.iloc[:250].eq(1).all()
    assert gate.iloc[250] == 0
    pd.testing.assert_series_equal(curve_gate(equity.iloc[:280], "daily"), gate[:280])


@pytest.mark.parametrize("schedule", ["weekly", "monthly"])
def test_slow_gate_changes_only_on_a_period_end(schedule):
    equity = pd.Series(np.r_[np.linspace(100, 200, 251), np.full(60, 90.0)], DAYS[:311])
    gate = curve_gate(equity, schedule)
    changed = gate.index[gate.diff().fillna(0) != 0]
    assert len(changed) == 1
    following = DAYS[DAYS.get_loc(changed[0]) + 1]
    code = study.SCHEDULES[schedule]
    assert changed[0].to_period(code) != following.to_period(code)
    assert gate.iloc[-1] == 0


def test_idle_returns_apply_only_to_full_cash_sessions():
    calendar = DAYS[:6]
    equity = pd.Series(100.0, index=calendar)
    trades = [
        SimpleNamespace(entry_date=calendar[0], exit_date=calendar[1]),
        SimpleNamespace(entry_date=calendar[4], exit_date=calendar[5]),
    ]
    idle = idle_sessions(SimpleNamespace(equity_curve=equity, trades=trades))
    assert idle.tolist() == [False, False, True, True, False, False]
    returns = pd.Series(0.10, index=calendar)
    curve = with_idle_returns(equity, idle, returns, switch_cost=0.01)
    assert curve.iloc[1] == 100.0
    assert curve.iloc[-1] == pytest.approx(100 * (1.10 * 0.99) ** 2)
