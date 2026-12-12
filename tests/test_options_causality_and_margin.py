from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

import pandas as pd
import pytest

from screener.options.backtest import merge_options_into_bars
from screener.options.bt_models import OptionsBacktestConfig
from screener.options.costs import FlatOptionCosts, IndiaOptionCosts
from screener.options.models import OptionChain, OptionContract
from screener.options.panels import enrich_panel_history, metrics_row
from screener.options.position_backtest import run_options_position_backtest
from tests.conftest import StubPriceFetcher, make_bars


def _WEEKDAY(d: date) -> bool:
    return d.weekday() < 5


def _run(cfg: OptionsBacktestConfig, **kwargs):
    kwargs.setdefault("trading_day", _WEEKDAY)
    return run_options_position_backtest(cfg, **kwargs)


def _contract(
    day: date,
    *,
    right: str = "call",
    strike: float = 1270.0,
    expiry: date = date(2026, 7, 28),
    last: float = 10.0,
    settle: float | None = None,
    lot_size: float | None = 500.0,
    oi: float = 100_000.0,
    volume: float = 1_000.0,
    underlying: str = "RELIANCE",
) -> OptionContract:
    return OptionContract(
        symbol=f"{underlying}{expiry:%d%b}{strike:g}{right[0].upper()}",
        underlying=underlying,
        expiry=expiry,
        strike=strike,
        right=right,
        oi=oi,
        volume=volume,
        iv=0.25,
        bid=None,
        ask=None,
        last=last,
        previous_close=last,
        settle=last if settle is None else settle,
        lot_size=lot_size,
        as_of=datetime.combine(day, datetime.min.time(), tzinfo=UTC),
        source="fixture",
    )


def _chain(
    day: date,
    *contracts: OptionContract,
    spot: float | None = 1275.0,
    underlying: str = "RELIANCE",
) -> OptionChain:
    return OptionChain(
        underlying=underlying,
        market="india",
        spot=spot,
        as_of=datetime.combine(day, datetime.min.time(), tzinfo=UTC),
        source="fixture",
        contracts=tuple(contracts),
    )


def _loader(schedule: dict[date, OptionChain | dict[str, OptionChain]]):
    def load(day: date, symbols: set[str]) -> dict[str, OptionChain]:
        entry = schedule.get(day)
        if entry is None:
            return {}
        if isinstance(entry, OptionChain):
            if symbols and entry.underlying not in {s.upper() for s in symbols}:
                return {}
            return {entry.underlying: entry}
        return {
            sym: chain
            for sym, chain in entry.items()
            if not symbols or sym.upper() in {s.upper() for s in symbols}
        }

    return load


def _bars(
    start: date,
    end: date,
    *,
    closes: dict[date, float] | None = None,
    default_close: float = 1275.0,
    raw_closes: dict[date, float] | None = None,
    warmup_days: int = 30,
) -> pd.DataFrame:
    idx = pd.bdate_range(start=start - timedelta(days=warmup_days), end=end)
    close = pd.Series(default_close, index=idx, dtype=float)
    if closes:
        for d, px in closes.items():
            ts = pd.Timestamp(d)
            if ts in close.index:
                close.loc[ts] = px
    df = pd.DataFrame(
        {
            "open": close.shift(1).fillna(close.iloc[0]),
            "high": close + 5.0,
            "low": close - 5.0,
            "close": close,
            "volume": 1_000_000.0,
        },
        index=idx,
    )
    if raw_closes is not None:
        raw = pd.Series(default_close, index=idx, dtype=float)
        for d, px in raw_closes.items():
            ts = pd.Timestamp(d)
            if ts in raw.index:
                raw.loc[ts] = px
        df["raw_close"] = raw
    return df


def test_intraday_bar_cannot_see_same_day_eod_options_snapshot_but_next_day_can():
    index = pd.DatetimeIndex(
        [
            "2025-01-02 09:30",
            "2025-01-02 15:30",
            "2025-01-03 09:30",
            "2025-01-03 15:30",
            "2025-01-06 09:30",
        ]
    )
    bars = make_bars(start="2025-01-02", n=len(index))
    bars.index = index
    panel = pd.DataFrame([{"as_of": "2025-01-02", "SYMBOL": "AAPL", "pcr": 0.65}])

    joined = merge_options_into_bars(
        {"NASDAQ:AAPL": bars}, market="us", fields={"pcr"}, panel=panel
    ).bars_by_tv["NASDAQ:AAPL"]

    assert pd.isna(joined.loc[pd.Timestamp("2025-01-02 09:30"), "pcr"])
    assert pd.isna(joined.loc[pd.Timestamp("2025-01-02 15:30"), "pcr"])
    assert joined.loc[pd.Timestamp("2025-01-03 09:30"), "pcr"] == pytest.approx(0.65)
    assert joined.loc[pd.Timestamp("2025-01-03 15:30"), "pcr"] == pytest.approx(0.65)
    assert pd.isna(joined.loc[pd.Timestamp("2025-01-06 09:30"), "pcr"])


def test_intraday_time_bearing_published_at_respects_timestamp_ordering():
    ts_pub = datetime(2025, 1, 2, 16, 0, tzinfo=UTC)
    chain = OptionChain(
        underlying="AAPL",
        market="us",
        spot=100.0,
        as_of=ts_pub,
        source="cboe",
        contracts=(
            OptionContract(
                symbol="AAPL250117C100",
                underlying="AAPL",
                expiry=date(2025, 1, 17),
                strike=100.0,
                right="call",
                oi=100.0,
                volume=10.0,
                last=5.0,
                as_of=ts_pub,
                source="cboe",
            ),
            OptionContract(
                symbol="AAPL250117P100",
                underlying="AAPL",
                expiry=date(2025, 1, 17),
                strike=100.0,
                right="put",
                oi=80.0,
                volume=8.0,
                last=4.0,
                as_of=ts_pub,
                source="cboe",
            ),
        ),
    )
    row = metrics_row(chain)
    assert row["as_of"] == pd.Timestamp("2025-01-02")
    assert row["published_at"] == pd.Timestamp(ts_pub)
    panel = enrich_panel_history(pd.DataFrame([row]))
    assert panel.iloc[0]["published_at"] == pd.Timestamp(ts_pub)

    index = pd.DatetimeIndex(
        [
            "2025-01-02 15:00:00+00:00",
            "2025-01-02 16:00:00+00:00",
            "2025-01-02 17:00:00+00:00",
        ]
    )
    bars = make_bars(start="2025-01-02", n=len(index))
    bars.index = index
    joined = merge_options_into_bars(
        {"NASDAQ:AAPL": bars}, market="us", fields={"pcr"}, panel=panel
    ).bars_by_tv["NASDAQ:AAPL"]

    assert pd.isna(joined.iloc[0]["pcr"])
    assert joined.iloc[1]["pcr"] == pytest.approx(0.8)
    assert joined.iloc[2]["pcr"] == pytest.approx(0.8)


def test_single_day_snapshot_does_not_ffill_across_60_days_by_default():
    bars = make_bars(start="2025-01-02", n=61)
    panel = pd.DataFrame([{"as_of": bars.index[0], "SYMBOL": "AAPL", "pcr": 0.72}])

    exact = merge_options_into_bars(
        {"NASDAQ:AAPL": bars}, market="us", fields={"pcr"}, panel=panel
    ).bars_by_tv["NASDAQ:AAPL"]
    assert exact["pcr"].iloc[0] == pytest.approx(0.72)
    assert exact["pcr"].iloc[1:].isna().all()

    bounded = merge_options_into_bars(
        {"NASDAQ:AAPL": bars},
        market="us",
        fields={"pcr"},
        panel=panel,
        max_ffill_days=5,
    ).bars_by_tv["NASDAQ:AAPL"]
    within = bounded.index <= (bars.index[0] + pd.Timedelta(days=5))
    assert bounded.loc[within, "pcr"].notna().all()
    assert bounded.loc[~within, "pcr"].isna().all()

    with pytest.raises(ValueError, match="max_ffill_days"):
        merge_options_into_bars(
            {"NASDAQ:AAPL": bars},
            market="us",
            fields={"pcr"},
            panel=panel,
            max_ffill_days=-1,
        )


def test_insufficient_buying_power_rejects_long_call_and_unfunded_spreads():
    d0, d1, d2 = date(2026, 7, 6), date(2026, 7, 7), date(2026, 7, 8)
    bars = _bars(d0, d2)
    fetcher = StubPriceFetcher({"RELIANCE.NS": bars})

    long_schedule = {
        d1: _chain(d1, _contract(d1, right="call", strike=1270.0, last=10.0)),
        d2: _chain(d2, _contract(d2, right="call", strike=1270.0, last=15.0)),
    }
    long_cfg = OptionsBacktestConfig(
        tickers=("RELIANCE",),
        start=d0,
        end=d2,
        structure="long_call",
        entry_expr="true",
        initial_capital=100.0,
    )
    long_res = _run(
        long_cfg, chain_loader=_loader(long_schedule), price_fetcher=fetcher
    )
    assert long_res.trades == []
    assert any("insufficient buying power" in w for w in long_res.warnings)
    assert long_res.equity_curve.iloc[-1] == pytest.approx(100.0)

    spread_schedule = {
        d1: _chain(
            d1,
            _contract(d1, right="put", strike=100.0, last=6.0),
            _contract(d1, right="put", strike=95.0, last=2.0),
            spot=100.0,
        ),
        d2: _chain(
            d2,
            _contract(d2, right="put", strike=100.0, last=3.0),
            _contract(d2, right="put", strike=95.0, last=1.0),
            spot=100.0,
        ),
    }
    spread_cfg = OptionsBacktestConfig(
        tickers=("RELIANCE",),
        start=d0,
        end=d2,
        structure="bull_put_credit",
        strike_rule="atm",
        width_pct=0.05,
        entry_expr="true",
        initial_capital=100.0,
    )
    spread_res = _run(
        spread_cfg, chain_loader=_loader(spread_schedule), price_fetcher=fetcher
    )
    assert spread_res.trades == []
    assert any("insufficient buying power" in w for w in spread_res.warnings)

    short_cfg = OptionsBacktestConfig(
        tickers=("RELIANCE",),
        start=d0,
        end=d2,
        structure="short_call",
        entry_expr="true",
        initial_capital=10_000.0,
    )
    short_res = _run(
        short_cfg, chain_loader=_loader(long_schedule), price_fetcher=fetcher
    )
    assert short_res.trades == []
    assert any("insufficient buying power" in w for w in short_res.warnings)


def test_exit_expr_queues_for_next_day_and_missing_chain_defers_exit():
    d0, d1, d2, d3, d4 = (
        date(2026, 7, 6),
        date(2026, 7, 7),
        date(2026, 7, 8),
        date(2026, 7, 9),
        date(2026, 7, 10),
    )
    bars = _bars(
        d0,
        d4,
        closes={d0: 1275.0, d1: 1260.0, d2: 1200.0, d3: 1260.0, d4: 1260.0},
    )
    fetcher = StubPriceFetcher({"RELIANCE.NS": bars})

    live_schedule = {
        d1: _chain(d1, _contract(d1, last=10.0)),
        d2: _chain(d2, _contract(d2, last=8.0)),
        d3: _chain(d3, _contract(d3, last=12.0)),
        d4: _chain(d4, _contract(d4, last=14.0)),
    }
    cfg = OptionsBacktestConfig(
        tickers=("RELIANCE",),
        start=d0,
        end=d4,
        structure="long_call",
        entry_expr="close > 1270",
        exit_expr="close < 1250",
        exit_dte=1,
    )
    res = _run(cfg, chain_loader=_loader(live_schedule), price_fetcher=fetcher)
    assert len(res.trades) == 1
    trade = res.trades[0]
    assert trade.entry_date == d1
    assert trade.exit_date == d3
    assert trade.exit_reason == "exit_expr"
    assert trade.details["exit_signal_date"] == d2.isoformat()
    assert trade.legs[0].exit_price == pytest.approx(12.0)

    missing_exit_day = {
        d1: _chain(d1, _contract(d1, last=10.0)),
        d2: _chain(d2, _contract(d2, last=8.0)),
        d4: _chain(d4, _contract(d4, last=14.0)),
    }
    deferred = _run(cfg, chain_loader=_loader(missing_exit_day), price_fetcher=fetcher)
    assert len(deferred.trades) == 1
    d_trade = deferred.trades[0]
    assert d_trade.entry_date == d1
    assert d_trade.exit_date == d4
    assert d_trade.exit_reason == "exit_expr"
    assert d_trade.legs[0].exit_price == pytest.approx(14.0)
    assert d_trade.details.get("exit_delayed") is True
    assert any("deferred" in w for w in deferred.warnings)


def test_missing_lot_size_skips_entry_instead_of_defaulting_to_one():
    d0, d1, d2 = date(2026, 7, 6), date(2026, 7, 7), date(2026, 7, 8)
    schedule = {
        d1: _chain(d1, _contract(d1, last=10.0, lot_size=None)),
        d2: _chain(d2, _contract(d2, last=15.0, lot_size=None)),
    }
    cfg = OptionsBacktestConfig(
        tickers=("RELIANCE",),
        start=d0,
        end=d2,
        structure="long_call",
        entry_expr="true",
    )
    res = _run(
        cfg,
        chain_loader=_loader(schedule),
        price_fetcher=StubPriceFetcher({"RELIANCE.NS": _bars(d0, d2)}),
    )
    assert res.trades == []
    assert any("lot_size" in w for w in res.warnings)


def test_credit_spread_return_pct_uses_max_loss_and_otm_expiry_pays_zero_commission():
    d0, d1, expiry = date(2026, 7, 8), date(2026, 7, 9), date(2026, 7, 10)
    schedule = {
        d1: _chain(
            d1,
            _contract(
                d1, right="put", strike=100.0, expiry=expiry, last=6.0, lot_size=500.0
            ),
            _contract(
                d1, right="put", strike=95.0, expiry=expiry, last=2.0, lot_size=500.0
            ),
            spot=100.0,
        ),
        expiry: _chain(
            expiry,
            _contract(
                expiry,
                right="put",
                strike=100.0,
                expiry=expiry,
                last=0.1,
                settle=0.0,
                lot_size=500.0,
            ),
            _contract(
                expiry,
                right="put",
                strike=95.0,
                expiry=expiry,
                last=0.05,
                settle=0.0,
                lot_size=500.0,
            ),
            spot=105.0,
        ),
    }
    cfg = OptionsBacktestConfig(
        tickers=("RELIANCE",),
        start=d0,
        end=expiry,
        structure="bull_put_credit",
        strike_rule="atm",
        width_pct=0.05,
        entry_expr="true",
        exit_dte=0,
        commission_per_order=20.0,
        initial_capital=10_000.0,
    )
    res = _run(
        cfg,
        chain_loader=_loader(schedule),
        price_fetcher=StubPriceFetcher({"RELIANCE.NS": _bars(d0, expiry)}),
    )
    assert len(res.trades) == 1
    trade = res.trades[0]
    assert trade.exit_reason == "expiry"
    assert trade.details["entry_costs"] == pytest.approx(40.0)
    assert trade.details["exit_costs"] == pytest.approx(0.0)
    assert trade.details["capital_at_risk"] == pytest.approx(500.0)
    assert trade.pnl == pytest.approx(2000.0 - 40.0)
    assert trade.return_pct == pytest.approx((1960.0 / 500.0) * 100.0)


def test_india_option_costs_breakdown_and_backtest_integration():
    model = IndiaOptionCosts(brokerage_per_order=20.0)

    buy_bd = model.leg_cost_breakdown(action="buy", premium_notional=5_000.0)
    assert buy_bd["brokerage"] == pytest.approx(20.0)
    assert buy_bd["stt"] == pytest.approx(0.0)
    assert buy_bd["exchange_txn"] == pytest.approx(5_000.0 * 0.0003503)
    assert buy_bd["sebi"] == pytest.approx(5_000.0 * 0.000001)
    assert buy_bd["stamp_duty"] == pytest.approx(5_000.0 * 0.00003)
    assert buy_bd["gst"] == pytest.approx(
        0.18 * (20.0 + buy_bd["exchange_txn"] + buy_bd["sebi"])
    )

    sell_bd = model.leg_cost_breakdown(action="sell", premium_notional=6_000.0)
    assert sell_bd["stt"] == pytest.approx(6_000.0 * 0.001)
    assert sell_bd["stamp_duty"] == pytest.approx(0.0)
    assert sell_bd["gst"] == pytest.approx(
        0.18 * (20.0 + sell_bd["exchange_txn"] + sell_bd["sebi"])
    )

    ex_bd = model.leg_cost_breakdown(
        action="sell",
        premium_notional=10_000.0,
        at_expiry=True,
        is_long_holder=True,
        intrinsic_notional=10_000.0,
    )
    assert ex_bd["stt"] == pytest.approx(10_000.0 * 0.00125)
    assert ex_bd["gst"] == pytest.approx(0.18 * 20.0)

    otm_bd = model.leg_cost_breakdown(
        action="sell",
        premium_notional=0.0,
        at_expiry=True,
        is_long_holder=True,
        intrinsic_notional=0.0,
    )
    assert sum(otm_bd.values()) == pytest.approx(0.0)

    flat = FlatOptionCosts(commission_per_order=20.0)
    assert flat.leg_cost(action="sell", premium_notional=0.0, at_expiry=True) == 0.0

    d0, d1, expiry = date(2026, 7, 8), date(2026, 7, 9), date(2026, 7, 10)
    schedule = {
        d1: _chain(
            d1, _contract(d1, right="call", strike=1270.0, expiry=expiry, last=10.0)
        ),
        expiry: _chain(
            expiry,
            _contract(
                expiry,
                right="call",
                strike=1270.0,
                expiry=expiry,
                last=20.0,
                settle=20.0,
            ),
            spot=1290.0,
        ),
    }
    cfg = OptionsBacktestConfig(
        tickers=("RELIANCE",),
        start=d0,
        end=expiry,
        structure="long_call",
        entry_expr="true",
        exit_dte=0,
        commission_per_order=20.0,
        cost_model="india_options",
    )
    res = _run(
        cfg,
        chain_loader=_loader(schedule),
        price_fetcher=StubPriceFetcher({"RELIANCE.NS": _bars(d0, expiry)}),
    )
    assert len(res.trades) == 1
    trade = res.trades[0]
    assert trade.details["entry_costs"] == pytest.approx(sum(buy_bd.values()))
    assert trade.details["exit_costs"] == pytest.approx(sum(ex_bd.values()))
    assert trade.pnl == pytest.approx(
        10_000.0 - 5_000.0 - sum(buy_bd.values()) - sum(ex_bd.values())
    )


def test_200_bar_indicator_warmup_fetches_sufficient_lookback():
    d0, d1, d2 = date(2026, 7, 6), date(2026, 7, 7), date(2026, 7, 8)
    idx = pd.bdate_range(start=d0 - timedelta(days=650), end=d2)
    closes = pd.Series([1000.0 + i for i in range(len(idx))], index=idx, dtype=float)
    frame = pd.DataFrame(
        {
            "open": closes,
            "high": closes + 2.0,
            "low": closes - 2.0,
            "close": closes,
            "volume": 1_000_000.0,
        },
        index=idx,
    )
    requested_starts: list[date] = []

    class RecordingFetcher(StubPriceFetcher):
        def fetch(self, tickers, start: date, end: date):
            requested_starts.append(start)
            return super().fetch(tickers, start, end)

    schedule = {
        d1: _chain(d1, _contract(d1, last=10.0)),
        d2: _chain(d2, _contract(d2, last=15.0)),
    }
    cfg = OptionsBacktestConfig(
        tickers=("RELIANCE",),
        start=d0,
        end=d2,
        structure="long_call",
        entry_expr="close > sma(close, 200)",
        target_pct=20.0,
    )
    res = _run(
        cfg,
        chain_loader=_loader(schedule),
        price_fetcher=RecordingFetcher({"RELIANCE.NS": frame}),
    )
    assert requested_starts
    assert (d0 - requested_starts[0]).days >= 600
    assert len(res.trades) == 1
    assert res.trades[0].entry_date == d1


def test_unadjusted_raw_close_used_for_intrinsic_fallback():
    expiry, d0, d1 = date(2026, 7, 10), date(2026, 7, 8), date(2026, 7, 9)
    schedule = {
        d1: _chain(
            d1,
            _contract(d1, right="call", strike=1270.0, expiry=expiry, last=10.0),
        ),
        expiry: _chain(
            expiry,
            OptionContract(
                symbol="RELIANCE10JUL1270C",
                underlying="RELIANCE",
                expiry=expiry,
                strike=1270.0,
                right="call",
                oi=100_000.0,
                volume=1_000.0,
                last=11.0,
                settle=None,
                lot_size=500.0,
                as_of=datetime.combine(expiry, datetime.min.time(), tzinfo=UTC),
                source="fixture",
            ),
            spot=None,
        ),
    }
    bars = _bars(
        d0,
        expiry,
        closes={expiry: 640.0},
        raw_closes={expiry: 1290.0},
    )
    cfg = OptionsBacktestConfig(
        tickers=("RELIANCE",),
        start=d0,
        end=expiry,
        structure="long_call",
        entry_expr="true",
        exit_dte=0,
    )
    res = _run(
        cfg,
        chain_loader=_loader(schedule),
        price_fetcher=StubPriceFetcher({"RELIANCE.NS": bars}),
    )
    assert len(res.trades) == 1
    assert res.trades[0].legs[0].exit_price == pytest.approx(20.0)
    assert res.trades[0].pnl == pytest.approx(5_000.0)


def test_short_margin_proxy_reserves_and_releases_buying_power():
    d0, d1, d2, d3 = (
        date(2026, 7, 6),
        date(2026, 7, 7),
        date(2026, 7, 8),
        date(2026, 7, 9),
    )
    bars = _bars(d0, d3, default_close=100.0)
    fetcher = StubPriceFetcher({"RELIANCE.NS": bars, "TCS.NS": bars})
    schedule = {
        d1: {
            "RELIANCE": _chain(
                d1,
                _contract(d1, right="put", strike=100.0, last=4.0, lot_size=500.0),
                spot=100.0,
                underlying="RELIANCE",
            ),
            "TCS": _chain(
                d1,
                OptionContract(
                    symbol="TCS26JUL100P",
                    underlying="TCS",
                    expiry=date(2026, 7, 28),
                    strike=100.0,
                    right="put",
                    oi=100_000.0,
                    volume=1_000.0,
                    last=4.0,
                    settle=4.0,
                    lot_size=500.0,
                    as_of=datetime.combine(d1, datetime.min.time(), tzinfo=UTC),
                    source="fixture",
                ),
                spot=100.0,
                underlying="TCS",
            ),
        },
        d2: {
            "RELIANCE": _chain(
                d2,
                _contract(d2, right="put", strike=100.0, last=2.0, lot_size=500.0),
                spot=100.0,
                underlying="RELIANCE",
            ),
            "TCS": _chain(
                d2,
                OptionContract(
                    symbol="TCS26JUL100P",
                    underlying="TCS",
                    expiry=date(2026, 7, 28),
                    strike=100.0,
                    right="put",
                    oi=100_000.0,
                    volume=1_000.0,
                    last=2.0,
                    settle=2.0,
                    lot_size=500.0,
                    as_of=datetime.combine(d2, datetime.min.time(), tzinfo=UTC),
                    source="fixture",
                ),
                spot=100.0,
                underlying="TCS",
            ),
        },
        d3: {
            "RELIANCE": _chain(
                d3,
                _contract(d3, right="put", strike=100.0, last=1.0, lot_size=500.0),
                spot=100.0,
                underlying="RELIANCE",
            ),
            "TCS": _chain(
                d3,
                OptionContract(
                    symbol="TCS26JUL100P",
                    underlying="TCS",
                    expiry=date(2026, 7, 28),
                    strike=100.0,
                    right="put",
                    oi=100_000.0,
                    volume=1_000.0,
                    last=1.0,
                    settle=1.0,
                    lot_size=500.0,
                    as_of=datetime.combine(d3, datetime.min.time(), tzinfo=UTC),
                    source="fixture",
                ),
                spot=100.0,
                underlying="TCS",
            ),
        },
    }
    cfg = OptionsBacktestConfig(
        tickers=("RELIANCE", "TCS"),
        start=d0,
        end=d3,
        structure="short_put",
        entry_expr="true",
        max_hold=1,
        exit_dte=0,
        short_margin_pct=0.15,
        initial_capital=12_000.0,
    )
    res = _run(cfg, chain_loader=_loader(schedule), price_fetcher=fetcher)
    assert any("TCS" in w and "insufficient buying power" in w for w in res.warnings)
    rel_trades = [t for t in res.trades if t.symbol == "RELIANCE"]
    assert rel_trades
    assert rel_trades[0].details["capital_at_risk"] == pytest.approx(9_500.0)
    assert rel_trades[0].pnl == pytest.approx(1_000.0)
    assert rel_trades[0].return_pct == pytest.approx((1_000.0 / 9_500.0) * 100.0)


def test_auto_adjust_false_fetcher_preserves_raw_close_and_adjusts_signal_bars():
    expiry, d0, d1 = date(2026, 7, 10), date(2026, 7, 8), date(2026, 7, 9)
    bars = _bars(d0, expiry, default_close=1290.0)
    bars["adj_close"] = 645.0

    class RawFetcher(StubPriceFetcher):
        auto_adjust = False

    schedule = {
        d1: _chain(
            d1,
            _contract(d1, right="call", strike=1270.0, expiry=expiry, last=10.0),
        ),
        expiry: _chain(
            expiry,
            OptionContract(
                symbol="RELIANCE10JUL1270C",
                underlying="RELIANCE",
                expiry=expiry,
                strike=1270.0,
                right="call",
                oi=100_000.0,
                volume=1_000.0,
                last=11.0,
                settle=None,
                lot_size=500.0,
                as_of=datetime.combine(expiry, datetime.min.time(), tzinfo=UTC),
                source="fixture",
            ),
            spot=None,
        ),
    }
    cfg = OptionsBacktestConfig(
        tickers=("RELIANCE",),
        start=d0,
        end=expiry,
        structure="long_call",
        entry_expr="close < 700",
        exit_dte=0,
    )
    res = _run(
        cfg,
        chain_loader=_loader(schedule),
        price_fetcher=RawFetcher({"RELIANCE.NS": bars}),
    )
    assert len(res.trades) == 1
    assert res.trades[0].legs[0].exit_price == pytest.approx(20.0)


def test_intraday_post_close_published_at_is_visible_on_next_session():
    idx = pd.DatetimeIndex(
        [
            "2026-07-01 09:15:00+05:30",
            "2026-07-01 15:15:00+05:30",
            "2026-07-02 09:15:00+05:30",
            "2026-07-02 15:15:00+05:30",
            "2026-07-03 09:15:00+05:30",
        ]
    )
    bars = pd.DataFrame(
        {
            "open": 100.0,
            "high": 101.0,
            "low": 99.0,
            "close": 100.0,
            "volume": 1000.0,
        },
        index=idx,
    )
    panel = pd.DataFrame(
        [
            {
                "as_of": "2026-07-01",
                "published_at": "2026-07-01T16:00:00+05:30",
                "SYMBOL": "RELIANCE",
                "pcr": 1.35,
            }
        ]
    )
    res = merge_options_into_bars(
        {"NSE:RELIANCE": bars},
        market="india",
        fields={"pcr"},
        panel=panel,
        max_ffill_days=0,
    )
    joined = res.bars_by_tv["NSE:RELIANCE"]["pcr"]
    assert pd.isna(joined.iloc[0])
    assert pd.isna(joined.iloc[1])
    assert joined.iloc[2] == pytest.approx(1.35)
    assert joined.iloc[3] == pytest.approx(1.35)
    assert pd.isna(joined.iloc[4])

    idx_delayed = pd.DatetimeIndex(
        [
            "2026-07-01 09:15:00+05:30",
            "2026-07-02 09:15:00+05:30",
            "2026-07-03 09:15:00+05:30",
            "2026-07-06 09:15:00+05:30",
        ]
    )
    bars_delayed = pd.DataFrame(
        {
            "open": 100.0,
            "high": 101.0,
            "low": 99.0,
            "close": 100.0,
            "volume": 1000.0,
        },
        index=idx_delayed,
    )
    delayed_date_only = pd.DataFrame(
        [
            {
                "as_of": "2026-07-01",
                "published_at": "2026-07-03",
                "SYMBOL": "RELIANCE",
                "pcr": 1.55,
            }
        ]
    )
    res_delayed = merge_options_into_bars(
        {"NSE:RELIANCE": bars_delayed},
        market="india",
        fields={"pcr"},
        panel=delayed_date_only,
        max_ffill_days=0,
    ).bars_by_tv["NSE:RELIANCE"]["pcr"]
    assert pd.isna(res_delayed.iloc[0])
    assert pd.isna(res_delayed.iloc[1])
    assert pd.isna(res_delayed.iloc[2])
    assert res_delayed.iloc[3] == pytest.approx(1.55)


def test_daily_moc_lags_date_only_options_snapshot_by_one_session():
    idx = pd.to_datetime(["2026-07-01", "2026-07-02", "2026-07-03"])
    bars = pd.DataFrame(
        {
            "open": 100.0,
            "high": 101.0,
            "low": 99.0,
            "close": 100.0,
            "volume": 1000.0,
        },
        index=idx,
    )
    panel = pd.DataFrame([{"as_of": "2026-07-01", "SYMBOL": "RELIANCE", "pcr": 1.25}])
    res = merge_options_into_bars(
        {"NSE:RELIANCE": bars},
        market="india",
        fields={"pcr"},
        panel=panel,
        max_ffill_days=0,
        lag_daily_eod=True,
    )
    joined = res.bars_by_tv["NSE:RELIANCE"]["pcr"]
    assert pd.isna(joined.iloc[0])
    assert joined.iloc[1] == pytest.approx(1.25)
    assert pd.isna(joined.iloc[2])

    post_close_panel = pd.DataFrame(
        [
            {
                "as_of": "2026-07-01",
                "published_at": "2026-07-01T16:00:00+05:30",
                "SYMBOL": "RELIANCE",
                "pcr": 1.25,
            }
        ]
    )
    post_close = merge_options_into_bars(
        {"NSE:RELIANCE": bars},
        market="india",
        fields={"pcr"},
        panel=post_close_panel,
        max_ffill_days=0,
        lag_daily_eod=True,
    ).bars_by_tv["NSE:RELIANCE"]["pcr"]
    assert pd.isna(post_close.iloc[0])
    assert post_close.iloc[1] == pytest.approx(1.25)
    assert pd.isna(post_close.iloc[2])

    pre_close_panel = pd.DataFrame(
        [
            {
                "as_of": "2026-07-01",
                "published_at": "2026-07-01T14:00:00+05:30",
                "SYMBOL": "RELIANCE",
                "pcr": 1.15,
            }
        ]
    )
    pre_close = merge_options_into_bars(
        {"NSE:RELIANCE": bars},
        market="india",
        fields={"pcr"},
        panel=pre_close_panel,
        max_ffill_days=0,
        lag_daily_eod=True,
    ).bars_by_tv["NSE:RELIANCE"]["pcr"]
    assert pre_close.iloc[0] == pytest.approx(1.15)
    assert pd.isna(pre_close.iloc[1])
    assert pd.isna(pre_close.iloc[2])

    delayed_panel = pd.DataFrame(
        [
            {
                "as_of": "2026-07-01",
                "published_at": "2026-07-03T10:00:00+05:30",
                "SYMBOL": "RELIANCE",
                "pcr": 1.45,
            }
        ]
    )
    delayed = merge_options_into_bars(
        {"NSE:RELIANCE": bars},
        market="india",
        fields={"pcr"},
        panel=delayed_panel,
        max_ffill_days=0,
        lag_daily_eod=True,
    ).bars_by_tv["NSE:RELIANCE"]["pcr"]
    assert pd.isna(delayed.iloc[0])
    assert pd.isna(delayed.iloc[1])
    assert delayed.iloc[2] == pytest.approx(1.45)

    us_post_close_panel = pd.DataFrame(
        [
            {
                "as_of": "2026-07-01",
                "published_at": "2026-07-01T16:00:00-04:00",
                "SYMBOL": "AAPL",
                "pcr": 0.85,
            }
        ]
    )
    us_post_close = merge_options_into_bars(
        {"NASDAQ:AAPL": bars},
        market="us",
        fields={"pcr"},
        panel=us_post_close_panel,
        max_ffill_days=0,
        lag_daily_eod=True,
    ).bars_by_tv["NASDAQ:AAPL"]["pcr"]
    assert pd.isna(us_post_close.iloc[0])
    assert us_post_close.iloc[1] == pytest.approx(0.85)
    assert pd.isna(us_post_close.iloc[2])


@pytest.mark.parametrize("source", ["raw", "normalized", "v4_cache"])
def test_reconstruct_raw_close_reverses_in_window_splits_for_intrinsic_fallback(
    source,
):
    expiry, d0, d1, d_split = (
        date(2026, 7, 10),
        date(2026, 7, 8),
        date(2026, 7, 9),
        date(2026, 7, 13),
    )
    bars = _bars(d0, d_split, default_close=650.0)
    bars["stock_splits"] = 0.0
    bars.loc[pd.Timestamp(d_split), "stock_splits"] = 2.0
    bars["split_factor"] = 1.0
    if source != "raw":
        from screener.backtester.price_frames import normalize_price_frame

        bars = normalize_price_frame(
            bars, defer_split_reconstruction=source == "v4_cache"
        )

    class RawFetcher(StubPriceFetcher):
        auto_adjust = False

    schedule = {
        d1: _chain(
            d1,
            _contract(d1, right="call", strike=1280.0, expiry=expiry, last=10.0),
        ),
        expiry: _chain(
            expiry,
            OptionContract(
                symbol="RELIANCE10JUL1280C",
                underlying="RELIANCE",
                expiry=expiry,
                strike=1280.0,
                right="call",
                oi=100_000.0,
                volume=1_000.0,
                last=15.0,
                settle=None,
                lot_size=500.0,
                as_of=datetime.combine(expiry, datetime.min.time(), tzinfo=UTC),
                source="fixture",
            ),
            spot=None,
        ),
    }
    cfg = OptionsBacktestConfig(
        tickers=("RELIANCE",),
        start=d0,
        end=d_split,
        structure="long_call",
        entry_expr="true",
        exit_dte=0,
    )
    res = _run(
        cfg,
        chain_loader=_loader(schedule),
        price_fetcher=RawFetcher({"RELIANCE.NS": bars}),
    )
    assert len(res.trades) == 1
    assert res.trades[0].legs[0].exit_price == pytest.approx(20.0)


def test_underwater_short_reduces_available_buying_power():
    d0, d1, d2, d3 = (
        date(2026, 7, 6),
        date(2026, 7, 7),
        date(2026, 7, 8),
        date(2026, 7, 9),
    )
    expiry = date(2026, 7, 30)
    schedule = {
        d1: {
            "RELIANCE": _chain(
                d1,
                _contract(
                    d1,
                    right="put",
                    strike=100.0,
                    expiry=expiry,
                    last=2.0,
                    lot_size=100.0,
                ),
                spot=100.0,
            ),
        },
        d2: {
            "RELIANCE": _chain(
                d2,
                _contract(
                    d2,
                    right="put",
                    strike=100.0,
                    expiry=expiry,
                    last=120.0,
                    lot_size=100.0,
                ),
                spot=50.0,
            ),
            "TCS": _chain(
                d2,
                _contract(
                    d2,
                    right="put",
                    strike=100.0,
                    expiry=expiry,
                    last=5.0,
                    lot_size=100.0,
                    underlying="TCS",
                ),
                spot=100.0,
                underlying="TCS",
            ),
        },
        d3: {
            "RELIANCE": _chain(
                d3,
                _contract(
                    d3,
                    right="put",
                    strike=100.0,
                    expiry=expiry,
                    last=120.0,
                    lot_size=100.0,
                ),
                spot=50.0,
            ),
            "TCS": _chain(
                d3,
                _contract(
                    d3,
                    right="put",
                    strike=100.0,
                    expiry=expiry,
                    last=5.0,
                    lot_size=100.0,
                    underlying="TCS",
                ),
                spot=100.0,
                underlying="TCS",
            ),
        },
    }
    bars_rel = _bars(d0, d3, default_close=100.0)
    bars_tcs = _bars(d0, d3, default_close=50.0, closes={d2: 200.0})
    fetcher = StubPriceFetcher({"RELIANCE.NS": bars_rel, "TCS.NS": bars_tcs})
    cfg = OptionsBacktestConfig(
        tickers=("RELIANCE", "TCS"),
        start=d0,
        end=d3,
        structure="short_put",
        entry_expr="close >= 100",
        exit_dte=0,
        short_margin_pct=0.15,
        initial_capital=10_000.0,
    )
    res = _run(cfg, chain_loader=_loader(schedule), price_fetcher=fetcher)
    assert any("TCS" in w and "insufficient buying power" in w for w in res.warnings)
    assert all(t.symbol == "RELIANCE" for t in res.trades)


def test_carried_expiry_exit_charges_zero_exercise_stt_and_commission():
    d0, d1, expiry = date(2026, 7, 8), date(2026, 7, 9), date(2026, 7, 10)
    bars = _bars(d0, d1, default_close=100.0)
    schedule = {
        d1: _chain(
            d1,
            _contract(
                d1, right="call", strike=100.0, expiry=expiry, last=10.0, lot_size=500.0
            ),
            spot=100.0,
        ),
    }
    cfg = OptionsBacktestConfig(
        tickers=("RELIANCE",),
        start=d0,
        end=expiry,
        structure="long_call",
        entry_expr="true",
        exit_dte=0,
        cost_model="india_options",
        commission_per_order=20.0,
    )
    res = _run(
        cfg,
        chain_loader=_loader(schedule),
        price_fetcher=StubPriceFetcher({"RELIANCE.NS": bars}),
    )
    assert len(res.trades) == 1
    assert res.trades[0].details.get("exit_mark") == "carried"
    assert res.trades[0].details["exit_costs"] == pytest.approx(0.0)


def test_entry_buying_power_uses_same_day_marks_of_open_shorts():
    d0, d1, d2 = date(2026, 7, 6), date(2026, 7, 7), date(2026, 7, 8)
    expiry = date(2026, 7, 30)
    # Day 1: RELIANCE short call opens at 2 for 100 units (capital 5000).
    # Day 1 close: TCS signals. Day 2: RELIANCE call jumps to 60 (MTM loss 5800 -> negative equity).
    # Buying power must reflect day 2 marks BEFORE TCS can open.
    schedule = {
        d1: {
            "RELIANCE": _chain(
                d1,
                _contract(
                    d1,
                    right="call",
                    strike=100.0,
                    expiry=expiry,
                    last=2.0,
                    lot_size=100.0,
                ),
                spot=100.0,
            ),
        },
        d2: {
            "RELIANCE": _chain(
                d2,
                _contract(
                    d2,
                    right="call",
                    strike=100.0,
                    expiry=expiry,
                    last=60.0,
                    lot_size=100.0,
                ),
                spot=160.0,
            ),
            "TCS": _chain(
                d2,
                _contract(
                    d2,
                    right="call",
                    strike=100.0,
                    expiry=expiry,
                    last=2.0,
                    lot_size=100.0,
                    underlying="TCS",
                ),
                spot=100.0,
                underlying="TCS",
            ),
        },
    }
    bars_rel = _bars(d0, d2, default_close=100.0)
    bars_tcs = _bars(d0, d2, default_close=50.0, closes={d1: 200.0})
    fetcher = StubPriceFetcher({"RELIANCE.NS": bars_rel, "TCS.NS": bars_tcs})
    cfg = OptionsBacktestConfig(
        tickers=("RELIANCE", "TCS"),
        start=d0,
        end=d2,
        structure="short_call",
        entry_expr="close >= 100",
        exit_dte=0,
        short_margin_pct=0.15,
        initial_capital=5_000.0,
    )
    res = _run(cfg, chain_loader=_loader(schedule), price_fetcher=fetcher)
    assert any("TCS" in w and "insufficient buying power" in w for w in res.warnings)
    assert all(t.symbol == "RELIANCE" for t in res.trades)


def test_raw_close_reconstruction_independent_of_backtest_end_date():
    d0, d1, expiry, d_split = (
        date(2024, 7, 8),
        date(2024, 7, 9),
        date(2024, 7, 10),
        date(2024, 7, 15),
    )
    bars = _bars(d0, d_split, default_close=650.0)
    bars["stock_splits"] = 0.0
    bars.loc[pd.Timestamp(d_split), "stock_splits"] = 2.0
    bars["split_factor"] = 1.0

    class RawFetcher(StubPriceFetcher):
        auto_adjust = False

    schedule = {
        d1: _chain(
            d1,
            _contract(d1, right="call", strike=1270.0, expiry=expiry, last=10.0),
        ),
        expiry: _chain(
            expiry,
            OptionContract(
                symbol="RELIANCE10JUL1270C",
                underlying="RELIANCE",
                expiry=expiry,
                strike=1270.0,
                right="call",
                oi=100_000.0,
                volume=1_000.0,
                last=15.0,
                settle=None,
                lot_size=500.0,
                as_of=datetime.combine(expiry, datetime.min.time(), tzinfo=UTC),
                source="fixture",
            ),
            spot=None,
        ),
    }
    fetcher = RawFetcher({"RELIANCE.NS": bars})
    res_end_expiry = _run(
        OptionsBacktestConfig(
            tickers=("RELIANCE",),
            start=d0,
            end=expiry,
            structure="long_call",
            entry_expr="true",
            exit_dte=0,
        ),
        chain_loader=_loader(schedule),
        price_fetcher=fetcher,
    )
    res_end_after_split = _run(
        OptionsBacktestConfig(
            tickers=("RELIANCE",),
            start=d0,
            end=d_split,
            structure="long_call",
            entry_expr="true",
            exit_dte=0,
        ),
        chain_loader=_loader(schedule),
        price_fetcher=fetcher,
    )
    assert res_end_expiry.trades[0].legs[0].exit_price == pytest.approx(30.0)
    assert res_end_after_split.trades[0].legs[0].exit_price == pytest.approx(30.0)
    assert res_end_expiry.trades[0].pnl == pytest.approx(
        res_end_after_split.trades[0].pnl
    )


def test_stale_final_session_retains_position_in_mtm_without_end_trade():
    d0, d1, d2 = date(2026, 7, 6), date(2026, 7, 7), date(2026, 7, 8)
    expiry = date(2026, 7, 30)
    schedule = {
        d1: _chain(
            d1,
            _contract(
                d1, right="call", strike=100.0, expiry=expiry, last=10.0, lot_size=100.0
            ),
            spot=100.0,
        ),
    }
    cfg = OptionsBacktestConfig(
        tickers=("RELIANCE",),
        start=d0,
        end=d2,
        structure="long_call",
        entry_expr="true",
        max_hold=1,
        exit_dte=0,
        slippage_pct=0.05,
        commission_per_order=20.0,
        initial_capital=50_000.0,
    )
    res = _run(
        cfg,
        chain_loader=_loader(schedule),
        price_fetcher=StubPriceFetcher({"RELIANCE.NS": _bars(d0, d2)}),
    )
    assert res.trades == []
    assert any("retained in terminal MTM equity" in w for w in res.warnings)
    # Entry paid 100 * 10.5 + 20 = 1070; carried EOD mark = 100 * 10.0 = 1000.
    # No exit slippage or exit commission charged.
    assert float(res.equity_curve.iloc[-1]) == pytest.approx(50_000.0 - 70.0)


def test_partial_carried_expiry_charges_only_verified_settled_legs():
    d0, d1, expiry = date(2026, 7, 8), date(2026, 7, 9), date(2026, 7, 10)
    # Bull call spread: long 100C (settled at 10.0), short 105C (missing at expiry, no spot/close).
    # Long leg incurs IndiaOptionCosts(brokerage=20) on intrinsic 1000: 20 + 1.25 + 3.60 = 24.85.
    # Carried short leg incurs 0 exit cost.
    bars = _bars(d0, d1, default_close=100.0)
    schedule = {
        d1: _chain(
            d1,
            _contract(
                d1, right="call", strike=100.0, expiry=expiry, last=6.0, lot_size=100.0
            ),
            _contract(
                d1, right="call", strike=105.0, expiry=expiry, last=2.0, lot_size=100.0
            ),
            spot=100.0,
        ),
        expiry: _chain(
            expiry,
            _contract(
                expiry,
                right="call",
                strike=100.0,
                expiry=expiry,
                last=10.0,
                settle=10.0,
                lot_size=100.0,
            ),
            spot=None,
        ),
    }
    cfg = OptionsBacktestConfig(
        tickers=("RELIANCE",),
        start=d0,
        end=expiry,
        structure="bull_call_spread",
        strike_rule="atm",
        width_pct=0.05,
        entry_expr="true",
        exit_dte=0,
        cost_model="india_options",
        commission_per_order=20.0,
    )
    res = _run(
        cfg,
        chain_loader=_loader(schedule),
        price_fetcher=StubPriceFetcher({"RELIANCE.NS": bars}),
    )
    assert len(res.trades) == 1
    assert res.trades[0].details.get("exit_mark") == "carried"
    assert res.trades[0].details["exit_costs"] == pytest.approx(24.85)
