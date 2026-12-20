from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from screener.strategies.plugins.momentum_12_1 import (
    momentum_12_1_score,
    risk_adjusted_momentum,
)
from scripts.kushagra_sharpe_momentum import (
    DELIST_MISSING_SESSIONS,
    ETF_SWITCH_COST,
    INITIAL_CAPITAL,
    GoldSeries,
    PricePanel,
    build_curve_gate,
    build_membership_mask,
    compute_circuit_hits,
    compute_m12_1_factors,
    compute_sharpe_factors,
    rebalance_signal_indices,
    run_gurjot_backtest,
    run_rank_buffer_backtest,
)


def _make_panel(
    closes_by_entity: dict[str, np.ndarray],
    *,
    start: str = "2020-01-01",
    opens_by_entity: dict[str, np.ndarray] | None = None,
    highs_by_entity: dict[str, np.ndarray] | None = None,
    lows_by_entity: dict[str, np.ndarray] | None = None,
    volumes_by_entity: dict[str, np.ndarray] | None = None,
) -> PricePanel:
    entities = sorted(closes_by_entity.keys())
    n_days = len(next(iter(closes_by_entity.values())))
    calendar = pd.bdate_range(start, periods=n_days)
    shape = (n_days, len(entities))

    close = np.full(shape, np.nan, dtype=np.float64)
    open_ = np.full(shape, np.nan, dtype=np.float64)
    high = np.full(shape, np.nan, dtype=np.float64)
    low = np.full(shape, np.nan, dtype=np.float64)
    volume = np.full(shape, 100_000.0, dtype=np.float64)

    for j, ent in enumerate(entities):
        c = np.asarray(closes_by_entity[ent], dtype=np.float64)
        close[:, j] = c
        open_[:, j] = (
            np.asarray(opens_by_entity[ent], dtype=np.float64)
            if opens_by_entity and ent in opens_by_entity
            else c
        )
        high[:, j] = (
            np.asarray(highs_by_entity[ent], dtype=np.float64)
            if highs_by_entity and ent in highs_by_entity
            else c
        )
        low[:, j] = (
            np.asarray(lows_by_entity[ent], dtype=np.float64)
            if lows_by_entity and ent in lows_by_entity
            else c
        )
        if volumes_by_entity and ent in volumes_by_entity:
            volume[:, j] = np.asarray(volumes_by_entity[ent], dtype=np.float64)

    return PricePanel(
        calendar=calendar,
        entities=entities,
        entity_to_idx={e: i for i, e in enumerate(entities)},
        open_=open_,
        high=high,
        low=low,
        close=close,
        raw_close=close.copy(),
        volume=volume,
        dollar_volume=close * volume,
    )


def test_sharpe_factors_are_causal_and_match_m12_1_recipe() -> None:
    rng = np.random.default_rng(7)
    n_days = 360
    r_a = rng.normal(0.001, 0.015, n_days)
    r_b = rng.normal(0.0005, 0.02, n_days)
    c_a = 100.0 * np.cumprod(1.0 + r_a)
    c_b = 100.0 * np.cumprod(1.0 + r_b)

    panel_base = _make_panel({"AAA": c_a, "BBB": c_b})
    fac_base = compute_sharpe_factors(panel_base)
    m121_base = compute_m12_1_factors(panel_base)

    c_a_shock = c_a.copy()
    c_a_shock[301:] *= 5.0
    panel_shock = _make_panel({"AAA": c_a_shock, "BBB": c_b})
    fac_shock = compute_sharpe_factors(panel_shock)
    m121_shock = compute_m12_1_factors(panel_shock)

    for key in ("sharpe_1y", "sharpe_avg_12_9_6_3", "sharpe_12_1"):
        np.testing.assert_allclose(
            fac_base[key][:301], fac_shock[key][:301], equal_nan=True
        )
    np.testing.assert_allclose(
        m121_base["momentum_12_1"][:301],
        m121_shock["momentum_12_1"][:301],
        equal_nan=True,
    )

    expected = momentum_12_1_score(
        pd.Series(c_a, index=panel_base.calendar),
        pd.Series(panel_base.volume[:, 0], index=panel_base.calendar),
    ).to_numpy()
    np.testing.assert_allclose(
        m121_base["momentum_12_1"][260:, 0], expected[260:], rtol=1e-12, atol=1e-12
    )


def test_m12_1_parity_with_missing_bars_and_zero_volume() -> None:
    rng = np.random.default_rng(19)
    n_days = 360
    c_20 = 100.0 * np.cumprod(1.0 + rng.normal(0.001, 0.015, n_days))
    c_60 = 100.0 * np.cumprod(1.0 + rng.normal(0.001, 0.015, n_days))
    c_zv = 100.0 * np.cumprod(1.0 + rng.normal(0.001, 0.015, n_days))

    c_20[50:70] = np.nan
    c_60[40:100] = np.nan
    v_zv = np.full(n_days, 100_000.0)
    v_zv[200:215] = 0.0

    panel = _make_panel(
        {"GAP20": c_20, "GAP60": c_60, "ZVOL": c_zv},
        volumes_by_entity={"ZVOL": v_zv},
    )
    facs = compute_m12_1_factors(panel)

    for j, name in enumerate(panel.entities):
        valid = np.isfinite(panel.close[:, j]) & (panel.close[:, j] > 0)
        idx = panel.calendar[valid]
        c_ser = pd.Series(panel.close[valid, j], index=idx, dtype=float)
        v_ser = pd.Series(panel.volume[valid, j], index=idx, dtype=float)
        exp_mom = momentum_12_1_score(c_ser, v_ser).to_numpy(dtype=float)
        _, _, exp_ra = risk_adjusted_momentum(c_ser, v_ser)
        exp_trend = (
            momentum_12_1_score(c_ser, v_ser)
            .where(c_ser > c_ser.rolling(200, min_periods=200).mean())
            .to_numpy(dtype=float)
        )
        np.testing.assert_allclose(
            facs["momentum_12_1"][valid, j], exp_mom, equal_nan=True, err_msg=name
        )
        np.testing.assert_allclose(
            facs["momentum_12_1_riskadj"][valid, j],
            exp_ra.to_numpy(dtype=float),
            equal_nan=True,
            err_msg=name,
        )
        np.testing.assert_allclose(
            facs["momentum_12_1_trend"][valid, j],
            exp_trend,
            equal_nan=True,
            err_msg=name,
        )
        assert np.isnan(facs["momentum_12_1"][~valid, j]).all()


def test_membership_mask_is_point_in_time() -> None:
    cal = pd.bdate_range("2020-01-01", periods=10)
    idx = {"AAA": 0, "BBB": 1}
    snaps = [
        (cal[5], {"BBB"}),
        (cal[2], {"AAA"}),
    ]
    mask = build_membership_mask(cal, idx, snaps)
    assert not mask[:2].any()
    assert mask[2:5, 0].all() and not mask[2:5, 1].any()
    assert not mask[5:, 0].any() and mask[5:, 1].all()


def test_buffer_vs_no_buffer_vs_grace_1m_exit_rules() -> None:
    cal = pd.bdate_range("2020-01-02", periods=95)
    prices = {name: np.full(len(cal), 100.0) for name in ("AAA", "BBB", "CCC")}
    panel = _make_panel(prices, start="2020-01-02")
    membership = np.ones((len(cal), 3), dtype=bool)
    scores = np.zeros((len(cal), 3), dtype=np.float64)

    jan_end = cal < pd.Timestamp("2020-02-01")
    feb_end = (cal >= pd.Timestamp("2020-02-01")) & (cal < pd.Timestamp("2020-03-01"))
    mar_onward = cal >= pd.Timestamp("2020-03-01")
    scores[jan_end] = [3.0, 2.0, 1.0]
    scores[feb_end] = [2.0, 3.0, 1.0]
    scores[mar_onward] = [2.0, 3.0, 1.0]

    start_d = str(cal[cal >= pd.Timestamp("2020-02-01")][0].date())
    end_d = str(cal[-1].date())

    _, _, tr_nobuf = run_rank_buffer_backtest(
        panel=panel,
        membership=membership,
        scores=scores,
        start_date=start_d,
        end_date=end_d,
        top_n=1,
        worst_rank_m=1,
        exit_mode="buffer",
        cost_model_name="gross",
        slippage_bps=0.0,
    )
    _, _, tr_buf = run_rank_buffer_backtest(
        panel=panel,
        membership=membership,
        scores=scores,
        start_date=start_d,
        end_date=end_d,
        top_n=1,
        worst_rank_m=2,
        exit_mode="buffer",
        cost_model_name="gross",
        slippage_bps=0.0,
    )
    _, _, tr_grace = run_rank_buffer_backtest(
        panel=panel,
        membership=membership,
        scores=scores,
        start_date=start_d,
        end_date=end_d,
        top_n=1,
        worst_rank_m=2,
        exit_mode="grace_1m",
        cost_model_name="gross",
        slippage_bps=0.0,
    )

    closed_nobuf = [t for t in tr_nobuf if t["closed"]]
    closed_buf = [t for t in tr_buf if t["closed"]]
    closed_grace = [t for t in tr_grace if t["closed"]]

    assert len(closed_nobuf) == 1 and closed_nobuf[0]["entity"] == "AAA"
    assert closed_nobuf[0]["exit_reason"] == "rank_exit"
    assert closed_nobuf[0]["exit_date"].startswith("2020-03-")

    assert len(closed_buf) == 0

    assert len(closed_grace) == 1 and closed_grace[0]["entity"] == "AAA"
    assert closed_grace[0]["exit_reason"] == "grace_exit"
    assert closed_grace[0]["exit_date"].startswith("2020-04-")


def test_delisting_liquidation_and_india_costs() -> None:
    cal = pd.bdate_range("2020-01-02", periods=55)
    c_a = np.full(len(cal), 100.0)
    c_a[35:] = np.nan
    c_b = np.full(len(cal), 100.0)
    panel = _make_panel({"AAA": c_a, "BBB": c_b}, start="2020-01-02")
    membership = np.ones((len(cal), 2), dtype=bool)
    scores = np.tile([2.0, 1.0], (len(cal), 1))
    start_d = str(cal[cal >= pd.Timestamp("2020-02-01")][0].date())
    end_d = str(cal[-1].date())

    met_gross, eq_gross, tr_gross = run_rank_buffer_backtest(
        panel=panel,
        membership=membership,
        scores=scores,
        start_date=start_d,
        end_date=end_d,
        top_n=1,
        worst_rank_m=2,
        cost_model_name="gross",
        slippage_bps=0.0,
    )
    met_net, eq_net, tr_net = run_rank_buffer_backtest(
        panel=panel,
        membership=membership,
        scores=scores,
        start_date=start_d,
        end_date=end_d,
        top_n=1,
        worst_rank_m=2,
        cost_model_name="india",
        slippage_bps=10.0,
    )

    assert met_gross["delisted_exits"] == 1
    assert met_net["delisted_exits"] == 1
    assert any(t["exit_reason"] == "delisted" and t["entity"] == "AAA" for t in tr_net)
    assert (eq_net > 0).all()
    assert eq_net.iloc[-1] < eq_gross.iloc[-1]
    assert met_net["total_costs"] > 0


def test_circuit_hits_counts_band_locks() -> None:
    c = np.array([100.0, 105.0, 110.25, 110.0, 104.5], dtype=np.float64)
    h = np.array([100.0, 105.0, 110.25, 112.0, 109.0], dtype=np.float64)
    lo = np.array([100.0, 101.0, 106.0, 109.0, 104.5], dtype=np.float64)
    panel = _make_panel(
        {"AAA": c}, highs_by_entity={"AAA": h}, lows_by_entity={"AAA": lo}
    )
    hits = compute_circuit_hits(panel, window=10)[:, 0]
    assert list(hits) == [0.0, 1.0, 2.0, 2.0, 3.0]


def test_curve_gate_hysteresis_and_gold_open_to_open_execution() -> None:
    cal = pd.bdate_range("2020-01-01", periods=70)
    vals = np.full(len(cal), 100.0)
    vals[25:45] = np.linspace(96.0, 76.0, 20)
    vals[45:] = 105.0
    gate_strict = build_curve_gate(pd.Series(vals, index=cal), cal, window=5, band=0.0)
    gate_band = build_curve_gate(pd.Series(vals, index=cal), cal, window=5, band=0.02)
    assert not gate_strict[25:45].any()
    assert not gate_band[25:45].any()
    assert gate_band[46]

    prices = {"AAA": np.full(len(cal), 100.0)}
    panel = _make_panel(prices, start="2020-01-01")
    membership = np.ones((len(cal), 1), dtype=bool)
    scores = np.ones((len(cal), 1), dtype=np.float64)

    g_open = np.full(len(cal), 50.0)
    g_close = np.full(len(cal), 50.0)
    g_open[40:] = 100.0
    g_close[40:] = 100.0
    gold = GoldSeries(open_=g_open, close=g_close)

    met_cash, eq_cash, _ = run_rank_buffer_backtest(
        panel=panel,
        membership=membership,
        scores=scores,
        start_date=str(cal[10].date()),
        end_date=str(cal[-1].date()),
        top_n=1,
        worst_rank_m=1,
        cost_model_name="gross",
        slippage_bps=0.0,
        gate_signal=gate_strict,
        gate_freq="daily",
        defensive_mode="cash",
    )
    met_gold, eq_gold, _ = run_rank_buffer_backtest(
        panel=panel,
        membership=membership,
        scores=scores,
        start_date=str(cal[10].date()),
        end_date=str(cal[-1].date()),
        top_n=1,
        worst_rank_m=1,
        cost_model_name="gross",
        slippage_bps=0.0,
        gate_signal=gate_strict,
        gate_freq="daily",
        defensive_mode="gold",
        gold_series=gold,
    )
    assert met_cash["switches"] == 2
    assert met_gold["switches"] == 2
    assert eq_gold.iloc[-1] > eq_cash.iloc[-1] * 1.9

    with pytest.raises(ValueError, match="gold_series"):
        run_rank_buffer_backtest(
            panel=panel,
            membership=membership,
            scores=scores,
            start_date=str(cal[10].date()),
            end_date=str(cal[-1].date()),
            top_n=1,
            worst_rank_m=1,
            defensive_mode="gold",
        )


def test_risk_off_month_end_does_not_churn_gold() -> None:
    cal = pd.bdate_range("2020-01-01", periods=70)
    vals = np.full(len(cal), 100.0)
    vals[25:45] = np.linspace(96.0, 76.0, 20)
    vals[45:] = 105.0
    gate = build_curve_gate(pd.Series(vals, index=cal), cal, window=5, band=0.0)

    panel = _make_panel({"AAA": np.full(len(cal), 100.0)}, start="2020-01-01")
    membership = np.ones((len(cal), 1), dtype=bool)
    scores = np.ones((len(cal), 1), dtype=np.float64)
    g_open = np.full(len(cal), 50.0)
    g_close = np.full(len(cal), 50.0)
    g_open[40:] = 100.0
    g_close[40:] = 100.0
    gold = GoldSeries(open_=g_open, close=g_close)

    met_gold, _, _ = run_rank_buffer_backtest(
        panel=panel,
        membership=membership,
        scores=scores,
        start_date=str(cal[10].date()),
        end_date=str(cal[-1].date()),
        top_n=1,
        worst_rank_m=1,
        cost_model_name="gross",
        slippage_bps=0.0,
        gate_signal=gate,
        gate_freq="daily",
        defensive_mode="gold",
        gold_series=gold,
    )
    entry_fee = INITIAL_CAPITAL * ETF_SWITCH_COST
    exit_fee = INITIAL_CAPITAL * (1.0 - ETF_SWITCH_COST) * 2.0 * ETF_SWITCH_COST
    assert met_gold["total_costs"] == pytest.approx(entry_fee + exit_fee, rel=1e-6)


def test_gurjot_52wh_entry_and_weekly_40w_ema_exit() -> None:
    n_days = 300
    c = np.empty(n_days, dtype=np.float64)
    c[:270] = np.linspace(100.0, 220.0, 270)
    c[270:] = np.linspace(140.0, 100.0, n_days - 270)
    panel = _make_panel({"AAA": c}, start="2020-01-01")
    membership = np.ones((n_days, 1), dtype=bool)
    tiebreak = np.ones((n_days, 1), dtype=np.float64)

    met, eq, trades = run_gurjot_backtest(
        panel=panel,
        membership=membership,
        tiebreak_score=tiebreak,
        start_date=str(panel.calendar[255].date()),
        end_date=str(panel.calendar[-1].date()),
        max_slots=1,
        cost_model_name="gross",
        slippage_bps=0.0,
    )
    closed = [t for t in trades if t["closed"]]
    assert met["trades"] == 1
    assert closed[0]["entity"] == "AAA"
    assert closed[0]["exit_reason"] == "below_40w_ema"
    assert (eq > 0).all()


def test_rebalance_signal_indices_monthly_and_weekly() -> None:
    cal = pd.bdate_range("2020-01-01", "2020-04-30")
    monthly = rebalance_signal_indices(
        cal, pd.Timestamp("2020-02-01"), pd.Timestamp("2020-04-30"), "monthly"
    )
    monthly_no_seed = rebalance_signal_indices(
        cal,
        pd.Timestamp("2020-02-01"),
        pd.Timestamp("2020-04-30"),
        "monthly",
        seed_before_start=False,
    )
    weekly = rebalance_signal_indices(
        cal, pd.Timestamp("2020-02-01"), pd.Timestamp("2020-04-30"), "weekly"
    )
    assert [cal[i] for i in monthly] == [
        pd.Timestamp("2020-01-31"),
        pd.Timestamp("2020-02-28"),
        pd.Timestamp("2020-03-31"),
    ]
    assert [cal[i] for i in monthly_no_seed] == [
        pd.Timestamp("2020-02-28"),
        pd.Timestamp("2020-03-31"),
    ]
    assert len(weekly) > len(monthly)


def test_delisting_prefix_invariance_is_causal() -> None:
    cal = pd.bdate_range("2020-01-02", periods=65)
    c_cont = np.full(len(cal), 100.0)
    c_delist = c_cont.copy()
    c_delist[35:] = np.nan

    p_cont = _make_panel({"AAA": c_cont, "BBB": c_cont}, start="2020-01-02")
    p_delist = _make_panel({"AAA": c_delist, "BBB": c_cont}, start="2020-01-02")
    membership = np.ones((len(cal), 2), dtype=bool)
    scores = np.tile([2.0, 1.0], (len(cal), 1))
    start_d = str(cal[cal >= pd.Timestamp("2020-02-01")][0].date())
    end_d = str(cal[-1].date())

    _, eq_cont, _ = run_rank_buffer_backtest(
        panel=p_cont,
        membership=membership,
        scores=scores,
        start_date=start_d,
        end_date=end_d,
        top_n=1,
        worst_rank_m=2,
        cost_model_name="india",
        slippage_bps=10.0,
    )
    met_del, eq_del, _ = run_rank_buffer_backtest(
        panel=p_delist,
        membership=membership,
        scores=scores,
        start_date=start_d,
        end_date=end_d,
        top_n=1,
        worst_rank_m=2,
        cost_model_name="india",
        slippage_bps=10.0,
    )
    cutoff = cal[34]
    np.testing.assert_allclose(
        eq_cont.loc[:cutoff].to_numpy(), eq_del.loc[:cutoff].to_numpy()
    )
    assert met_del["delisted_exits"] == 1
    assert DELIST_MISSING_SESSIONS == 20

    n_g = 300
    g_cont = np.linspace(100.0, 220.0, n_g)
    g_del = g_cont.copy()
    g_del[270:] = np.nan
    pg_cont = _make_panel({"AAA": g_cont}, start="2020-01-01")
    pg_del = _make_panel({"AAA": g_del}, start="2020-01-01")
    g_mem = np.ones((n_g, 1), dtype=bool)
    g_tb = np.ones((n_g, 1), dtype=np.float64)
    _, eq_gc, _ = run_gurjot_backtest(
        panel=pg_cont,
        membership=g_mem,
        tiebreak_score=g_tb,
        start_date=str(pg_cont.calendar[255].date()),
        end_date=str(pg_cont.calendar[-1].date()),
        max_slots=1,
        cost_model_name="india",
        slippage_bps=10.0,
    )
    met_gd, eq_gd, _ = run_gurjot_backtest(
        panel=pg_del,
        membership=g_mem,
        tiebreak_score=g_tb,
        start_date=str(pg_del.calendar[255].date()),
        end_date=str(pg_del.calendar[-1].date()),
        max_slots=1,
        cost_model_name="india",
        slippage_bps=10.0,
    )
    g_cut = pg_cont.calendar[269]
    np.testing.assert_allclose(
        eq_gc.loc[:g_cut].to_numpy(), eq_gd.loc[:g_cut].to_numpy()
    )
    assert met_gd["delisted_exits"] == 1


def test_next_open_selection_ignores_execution_day_volume() -> None:
    cal = pd.bdate_range("2020-01-02", periods=50)
    prices = {"AAA": np.full(len(cal), 100.0), "BBB": np.full(len(cal), 100.0)}
    exec_idx = int(cal.searchsorted(pd.Timestamp("2020-02-01"), side="left"))

    v_pos = np.full(len(cal), 100_000.0)
    v_zero_exec = v_pos.copy()
    v_zero_exec[exec_idx] = 0.0

    p_pos = _make_panel(prices, start="2020-01-02", volumes_by_entity={"AAA": v_pos})
    p_zero = _make_panel(
        prices, start="2020-01-02", volumes_by_entity={"AAA": v_zero_exec}
    )
    membership = np.ones((len(cal), 2), dtype=bool)
    scores = np.tile([2.0, 1.0], (len(cal), 1))
    start_d = str(cal[exec_idx].date())
    end_d = str(cal[-1].date())

    _, _, tr_pos = run_rank_buffer_backtest(
        panel=p_pos,
        membership=membership,
        scores=scores,
        start_date=start_d,
        end_date=end_d,
        top_n=1,
        worst_rank_m=2,
        cost_model_name="gross",
        slippage_bps=0.0,
    )
    _, _, tr_zero = run_rank_buffer_backtest(
        panel=p_zero,
        membership=membership,
        scores=scores,
        start_date=start_d,
        end_date=end_d,
        top_n=1,
        worst_rank_m=2,
        cost_model_name="gross",
        slippage_bps=0.0,
    )
    assert [t["entity"] for t in tr_pos] == ["AAA"]
    assert [t["entity"] for t in tr_zero] == ["AAA"]

    n_g = 270
    g_prices = {
        "AAA": np.linspace(100.0, 200.0, n_g),
        "BBB": np.linspace(100.0, 200.0, n_g),
    }
    gv_zero = np.full(n_g, 100_000.0)
    gv_zero[255] = 0.0
    pg_zero = _make_panel(
        g_prices, start="2020-01-01", volumes_by_entity={"AAA": gv_zero}
    )
    g_tb = np.tile([2.0, 1.0], (n_g, 1))
    _, _, g_tr = run_gurjot_backtest(
        panel=pg_zero,
        membership=np.ones((n_g, 2), dtype=bool),
        tiebreak_score=g_tb,
        start_date=str(pg_zero.calendar[255].date()),
        end_date=str(pg_zero.calendar[-1].date()),
        max_slots=1,
        cost_model_name="gross",
        slippage_bps=0.0,
    )
    assert [t["entity"] for t in g_tr] == ["AAA"]


def test_trade_ledger_reconciles_with_equity_across_rebalance_trims() -> None:
    cal = pd.bdate_range("2020-01-02", periods=65)
    feb_idx = int(cal.searchsorted(pd.Timestamp("2020-02-01"), side="left"))
    mar_idx = int(cal.searchsorted(pd.Timestamp("2020-03-01"), side="left"))

    c_a = np.full(len(cal), 100.0)
    c_a[feb_idx + 5 :] = 200.0
    c_b = np.full(len(cal), 100.0)
    panel = _make_panel({"AAA": c_a, "BBB": c_b}, start="2020-01-02")
    membership = np.ones((len(cal), 2), dtype=bool)
    scores = np.tile([2.0, 1.0], (len(cal), 1))

    _, eq, trades = run_rank_buffer_backtest(
        panel=panel,
        membership=membership,
        scores=scores,
        start_date=str(cal[feb_idx].date()),
        end_date=str(cal[mar_idx + 5].date()),
        top_n=2,
        worst_rank_m=2,
        rebalance_kept=True,
        cost_model_name="gross",
        slippage_bps=0.0,
    )
    equity_gain = float(eq.iloc[-1] - INITIAL_CAPITAL)
    ledger_pnl = sum(float(t["pnl"]) for t in trades)
    assert equity_gain == pytest.approx(5_000_000.0, rel=1e-6)
    assert ledger_pnl == pytest.approx(equity_gain, rel=1e-6)

    g_cal = pd.bdate_range("2020-01-02", periods=310)
    dec_idx = int(g_cal.searchsorted(pd.Timestamp("2020-12-20"), side="left"))
    ga = np.linspace(100.0, 150.0, len(g_cal))
    ga[dec_idx + 2 :] = 300.0
    gb = np.linspace(100.0, 150.0, len(g_cal))
    gb[dec_idx + 2 :] = 150.0
    g_panel = _make_panel({"AAA": ga, "BBB": gb}, start="2020-01-02")
    _, g_eq, g_trades = run_gurjot_backtest(
        panel=g_panel,
        membership=np.ones((len(g_cal), 2), dtype=bool),
        tiebreak_score=np.tile([2.0, 1.0], (len(g_cal), 1)),
        start_date=str(g_cal[dec_idx].date()),
        end_date=str(g_cal[-1].date()),
        max_slots=2,
        annual_rebalance=True,
        cost_model_name="gross",
        slippage_bps=0.0,
    )
    assert sum(float(t["pnl"]) for t in g_trades) == pytest.approx(
        float(g_eq.iloc[-1] - INITIAL_CAPITAL), rel=1e-6
    )


def test_metrics_include_initial_execution_costs_and_first_day_return() -> None:
    cal = pd.bdate_range("2020-01-02", periods=45)
    feb_idx = int(cal.searchsorted(pd.Timestamp("2020-02-01"), side="left"))
    panel = _make_panel({"AAA": np.full(len(cal), 100.0)}, start="2020-01-02")
    membership = np.ones((len(cal), 1), dtype=bool)
    scores = np.ones((len(cal), 1), dtype=np.float64)

    met, eq, _ = run_rank_buffer_backtest(
        panel=panel,
        membership=membership,
        scores=scores,
        start_date=str(cal[feb_idx].date()),
        end_date=str(cal[-1].date()),
        top_n=1,
        worst_rank_m=1,
        cost_model_name="india",
        slippage_bps=10.0,
    )
    expected_ret = float(eq.iloc[-1] / INITIAL_CAPITAL - 1.0)
    assert expected_ret < -0.002
    assert met["total_return"] == pytest.approx(expected_ret, rel=1e-9)
    assert met["max_drawdown"] == pytest.approx(expected_ret, rel=1e-9)
    assert met["cagr"] < 0.0
    assert met["yearly_returns"]["2020"] == pytest.approx(expected_ret, rel=1e-9)
    assert met["vol_annual"] > 0.0

    g_cal = pd.bdate_range("2020-01-02", periods=270)
    g_panel = _make_panel({"AAA": np.full(len(g_cal), 100.0)}, start="2020-01-02")
    g_met, g_eq, _ = run_gurjot_backtest(
        panel=g_panel,
        membership=np.ones((len(g_cal), 1), dtype=bool),
        tiebreak_score=np.ones((len(g_cal), 1), dtype=np.float64),
        start_date=str(g_cal[255].date()),
        end_date=str(g_cal[-1].date()),
        max_slots=1,
        cost_model_name="india",
        slippage_bps=10.0,
    )
    g_expected = float(g_eq.iloc[-1] / INITIAL_CAPITAL - 1.0)
    assert g_expected < -0.002
    assert g_met["total_return"] == pytest.approx(g_expected, rel=1e-9)
    assert g_met["max_drawdown"] == pytest.approx(g_expected, rel=1e-9)
    assert g_met["cagr"] < 0.0
