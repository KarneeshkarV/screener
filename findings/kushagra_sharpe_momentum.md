# India Sharpe momentum, 52-week-high breakout and 200-DMA curve study

## Scope and sources

This study backtests the India equity momentum rules from the X thread at <https://x.com/gurjota/status/2132460499023413637> and the replies <https://x.com/kushagra_26/status/2132539111491932643>, <https://x.com/kushagra_26/status/2132552018296439054> and <https://x.com/kushagra_26/status/2132892858399232385>.
It compares them with `momentum_12_1` and `momentum_12_1_riskadj` for `N` = 5, 10, 15, 20 and 30 positions.
It also tests a 200-day moving average (200-DMA) overlay on the equity curve of each portfolio.
This is research, not investment advice.

## Conclusions

- On Nifty 500 PIT, `momentum_12_1` has the highest median CAGR at every `N`, but the ranges overlap and both Sharpe rankings have smaller or similar drawdowns.
- On the circuit-filtered Top-750, both Sharpe rankings beat `momentum_12_1` on Sharpe ratio and on drawdown at every `N`.
- The day of the rank check alone moves CAGR by up to 17 points at `N` = 5, so do not rely on one backtest of a small portfolio.
- The 200-DMA overlay is drawdown insurance: with cash in debt it usually costs CAGR, and a monthly check is too slow.

## Method

All runs use the rolling engine (`screener.backtester`) and registered strategies.
The new strategies are in `screener/strategies/plugins/sharpe_momentum.py`: `sharpe_1y`, `sharpe_avg_12_9_6_3`, `high_52w_ema_40w`, and `_cf3` variants of the four rankings.
A `_cf3` variant rejects a stock with more than 3 circuit-lock days in the last 126 sessions.

- Signals use the close, and orders fill at the next open.
- Costs are the `india` cost model plus 10 bps of slippage on each side.
- Each new position gets 1/`N` of current equity in whole shares, and the engine does not trim positions that it keeps.
- A holding is sold when its rank is worse than `M` = 50 at a rank check, which occurs every 21 sessions.
- An empty slot is filled at the next open and does not wait for the next rank check.
- A holding with no quote for 3 sessions is closed as delisted.
- Income taxes are excluded.

Universes:

- `nifty500_pit`: historical Nifty 500 snapshots, `2018-10-05` to `2026-09-30`.
  The snapshots have four gaps of more than 180 days (the largest is 648 days), so changes inside those gaps are not visible.
- `india_turnover750_pit`: monthly top 750 NSE stocks by lagged turnover, `2014-02-01` to `2026-11-06`.
  It is a proxy, because NSE launched the official Total Market 750 index in 2021.
- `nifty500_static`: the last Nifty 500 snapshot applied to the full period, to measure survivorship bias.

Rank-check sensitivity: each grid book also runs with a check every 17, 19, 23 and 25 sessions.
"Median CAGR" and the range in parentheses cover those four runs and the 21-session run.

## Reproduction

```bash
uv run python -m scripts.kushagra_sharpe_momentum all
```

The sections `grid`, `breakout` and `curve200` run separately, and `--universe` selects one universe.
CSV files go to `reports/kushagra_momentum/`.

## 1. Sharpe rankings, rank buffer and survivorship bias

The `M` = 50 buffer helps `sharpe_avg_12_9_6_3`: at `N` = 10 it lifts median CAGR from 22.8% to 28.0% and cuts turnover from 5.98x to 2.65x.
It does not clearly help `sharpe_1y`, where the median CAGR is 28.1% without the buffer and 27.4% with it.
The survivorship-biased universe adds 6 to 11 points of median CAGR.

| Universe | Strategy | `N` | `M` | CAGR | Median CAGR | MaxDD | Sharpe | Turnover |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `nifty500_pit` | `sharpe_1y` | 10 | 10 | 31.6% | 28.1% | -38.4% | 1.30 | 4.40x |
| `nifty500_pit` | `sharpe_1y` | 10 | 50 | 26.4% | 27.4% | -36.6% | 1.14 | 1.68x |
| `nifty500_pit` | `sharpe_1y` | 20 | 20 | 27.2% | 25.1% | -35.3% | 1.21 | 3.80x |
| `nifty500_pit` | `sharpe_1y` | 20 | 50 | 24.3% | 24.3% | -39.1% | 1.13 | 1.89x |
| `nifty500_pit` | `sharpe_avg_12_9_6_3` | 10 | 10 | 22.8% | 22.8% | -44.9% | 0.96 | 5.98x |
| `nifty500_pit` | `sharpe_avg_12_9_6_3` | 10 | 50 | 31.5% | 28.0% | -36.3% | 1.27 | 2.65x |
| `nifty500_pit` | `sharpe_avg_12_9_6_3` | 20 | 20 | 19.7% | 20.5% | -39.2% | 0.93 | 5.22x |
| `nifty500_pit` | `sharpe_avg_12_9_6_3` | 20 | 50 | 24.8% | 25.1% | -34.1% | 1.13 | 2.93x |
| `nifty500_static` | `sharpe_1y` | 10 | 50 | 35.6% | 34.5% | -34.4% | 1.41 | 1.56x |
| `nifty500_static` | `sharpe_1y` | 20 | 50 | 32.3% | 32.3% | -35.2% | 1.38 | 1.77x |
| `nifty500_static` | `sharpe_avg_12_9_6_3` | 10 | 50 | 37.1% | 34.4% | -41.4% | 1.40 | 2.55x |
| `nifty500_static` | `sharpe_avg_12_9_6_3` | 20 | 50 | 35.6% | 35.6% | -29.9% | 1.48 | 2.79x |

## 2. 52-week high entry with a 40-week EMA exit

This rule buys a close at a 52-week high and sells after a weekly close below the 40-week EMA, on `india_turnover750_pit`.
If there are more signals than slots, the stock with the higher 20-day turnover is bought first.
Small portfolios fill up early and miss later signals, so the rule needs about 50 slots.

| `N` | CAGR | MaxDD | Sharpe | Calmar | Turnover | Trades |
|---:|---:|---:|---:|---:|---:|---:|
| 10 | 14.7% | -56.4% | 0.76 | 0.26 | 1.34x | 194 |
| 20 | 18.1% | -46.9% | 0.96 | 0.39 | 1.32x | 386 |
| 50 | 23.6% | -36.7% | 1.26 | 0.64 | 1.29x | 918 |
| 100 | 23.8% | -35.1% | 1.30 | 0.68 | 1.27x | 1,804 |

## 3. Comparison with `momentum_12_1` by portfolio size

Each cell shows CAGR / MaxDD / Sharpe for the 21-session check, then the median CAGR and its range.

### `nifty500_pit`

The lead of `momentum_12_1` in median CAGR is 1.5 to 4.5 points.
On the 21-session check alone, `sharpe_avg_12_9_6_3` has the higher CAGR at `N` = 5 and 10.

| `N` | `momentum_12_1` | `momentum_12_1_riskadj` | `sharpe_1y` | `sharpe_avg_12_9_6_3` |
|---:|---|---|---|---|
| 5 | 34.9% / -44.9% / 1.14<br>32.5% (25.3% to 41.4%) | 25.0% / -53.3% / 0.94<br>31.8% (25.0% to 37.9%) | 24.9% / -42.3% / 0.99<br>27.9% (24.9% to 35.9%) | 35.5% / -46.9% / 1.26<br>29.3% (23.2% to 35.5%) |
| 10 | 30.0% / -46.9% / 1.13<br>31.4% (30.0% to 36.2%) | 23.9% / -40.9% / 1.02<br>26.9% (23.9% to 31.7%) | 26.4% / -36.6% / 1.14<br>27.4% (26.1% to 28.7%) | 31.5% / -36.3% / 1.27<br>28.0% (24.6% to 31.5%) |
| 15 | 28.8% / -45.4% / 1.12<br>28.8% (25.9% to 31.6%) | 25.1% / -40.3% / 1.10<br>26.5% (24.7% to 28.1%) | 26.6% / -36.0% / 1.20<br>26.6% (24.7% to 28.8%) | 27.7% / -35.1% / 1.21<br>27.3% (23.0% to 28.8%) |
| 20 | 25.1% / -43.7% / 1.03<br>27.7% (25.1% to 30.6%) | 22.4% / -41.3% / 1.02<br>25.7% (22.2% to 27.4%) | 24.3% / -39.1% / 1.13<br>24.3% (24.1% to 26.1%) | 24.8% / -34.1% / 1.13<br>25.1% (24.2% to 28.8%) |
| 30 | 26.9% / -41.4% / 1.15<br>27.2% (26.8% to 28.0%) | 24.9% / -39.7% / 1.15<br>24.9% (24.0% to 25.8%) | 26.5% / -37.3% / 1.24<br>25.3% (23.8% to 27.3%) | 25.3% / -34.3% / 1.19<br>25.2% (22.9% to 25.4%) |

### `india_turnover750_pit`, circuit-filtered

`sharpe_1y_cf3` has a drawdown that is 13 to 27 points smaller than `momentum_12_1_cf3`.
For `sharpe_avg_12_9_6_3_cf3` the difference is 12 to 24 points.
`momentum_12_1_riskadj_cf3` closes most of that gap.

| `N` | `momentum_12_1_cf3` | `momentum_12_1_riskadj_cf3` | `sharpe_1y_cf3` | `sharpe_avg_12_9_6_3_cf3` |
|---:|---|---|---|---|
| 5 | 24.8% / -71.3% / 0.84<br>25.7% (24.0% to 30.1%) | 31.7% / -44.8% / 1.08<br>29.6% (25.2% to 31.7%) | 27.0% / -50.7% / 1.00<br>27.4% (26.7% to 31.6%) | 30.8% / -54.2% / 1.06<br>36.7% (30.8% to 38.7%) |
| 10 | 29.5% / -65.0% / 1.08<br>27.6% (23.1% to 31.1%) | 28.9% / -42.0% / 1.12<br>30.9% (27.6% to 33.8%) | 33.9% / -38.0% / 1.34<br>32.1% (27.5% to 33.9%) | 31.5% / -46.7% / 1.21<br>34.6% (31.4% to 39.2%) |
| 15 | 29.2% / -59.9% / 1.12<br>29.2% (27.5% to 32.6%) | 29.0% / -44.3% / 1.18<br>30.6% (29.0% to 32.7%) | 30.6% / -42.6% / 1.28<br>30.6% (29.4% to 34.2%) | 31.5% / -36.0% / 1.27<br>33.1% (31.5% to 34.8%) |
| 20 | 27.5% / -57.4% / 1.07<br>27.9% (26.7% to 32.0%) | 31.0% / -45.2% / 1.27<br>30.7% (29.9% to 32.0%) | 30.9% / -44.2% / 1.32<br>30.9% (29.1% to 31.6%) | 28.0% / -39.2% / 1.19<br>32.5% (28.0% to 33.2%) |
| 30 | 30.9% / -54.3% / 1.20<br>30.9% (29.4% to 33.0%) | 31.8% / -42.2% / 1.34<br>30.8% (30.4% to 33.2%) | 33.6% / -35.6% / 1.44<br>32.7% (32.1% to 33.6%) | 29.6% / -42.1% / 1.28<br>29.6% (28.6% to 32.6%) |

### `india_turnover750_pit`, no circuit filter

These books hold stocks that often lock at a circuit limit, so real fills would be worse.
A second run that blocks buys at a locked open changes CAGR by less than 2 points (column `cagr_no_lock_buys` in the CSV files).

| `N` | `momentum_12_1` | `momentum_12_1_riskadj` | `sharpe_1y` | `sharpe_avg_12_9_6_3` |
|---:|---|---|---|---|
| 5 | 35.1% / -74.4% / 1.05<br>21.7% (18.4% to 35.1%) | 30.6% / -64.8% / 0.98<br>30.1% (29.4% to 33.2%) | 31.9% / -70.1% / 1.05<br>28.7% (21.0% to 31.9%) | 41.3% / -56.9% / 1.29<br>42.1% (37.7% to 45.0%) |
| 10 | 33.5% / -66.3% / 1.12<br>33.5% (32.3% to 34.6%) | 38.0% / -54.9% / 1.31<br>37.9% (33.4% to 38.8%) | 34.4% / -56.3% / 1.25<br>32.7% (30.8% to 40.5%) | 40.6% / -50.8% / 1.38<br>41.4% (39.8% to 44.7%) |
| 15 | 33.0% / -58.6% / 1.17<br>33.0% (31.7% to 33.7%) | 36.3% / -50.9% / 1.33<br>33.6% (31.9% to 36.9%) | 34.6% / -52.8% / 1.30<br>32.6% (31.9% to 34.9%) | 40.1% / -42.9% / 1.45<br>40.1% (38.5% to 41.0%) |
| 20 | 32.7% / -60.0% / 1.20<br>33.8% (32.7% to 34.4%) | 34.8% / -50.4% / 1.33<br>33.5% (30.8% to 35.5%) | 33.9% / -47.9% / 1.33<br>33.9% (31.6% to 34.6%) | 37.8% / -41.8% / 1.43<br>37.4% (34.8% to 37.8%) |
| 30 | 32.8% / -57.5% / 1.23<br>32.4% (30.1% to 34.0%) | 35.7% / -46.7% / 1.40<br>34.7% (33.9% to 35.7%) | 35.1% / -46.3% / 1.41<br>32.6% (31.6% to 35.1%) | 34.6% / -45.0% / 1.40<br>34.3% (33.6% to 34.9%) |

## 4. 200-DMA overlay on the portfolio equity curve

The overlay compares the ungated equity curve with its 200-day average.
Below the average, the engine sells all holdings at the next open and blocks new entries.
Idle money earns 6% a year in debt, or the `GOLDBEES.NS` return with 12 bps for each switch.
The statistics start after the first 200 sessions, on `2019-07-29` for `nifty500_pit` and on `2014-12-02` for `india_turnover750_pit`.

| Overlay | Higher CAGR | Smaller MaxDD | Higher Calmar | Median CAGR change | Median MaxDD change |
|---|---:|---:|---:|---:|---:|
| Monthly, debt | 1 of 30 | 19 of 30 | 6 of 30 | -8.6 points | +1.2 points |
| Weekly, debt | 3 of 30 | 29 of 30 | 22 of 30 | -4.1 points | +12.7 points |
| Daily, debt | 4 of 30 | 29 of 30 | 22 of 30 | -4.8 points | +11.0 points |
| Daily, gold | 22 of 30 | 29 of 30 | 29 of 30 | +1.4 points | +12.4 points |

The gold result comes largely from the strong gold market in this period, so it is not proof of timing skill.
Each overlay result is one path with one rank-check schedule, so differences of a few points between cells are not reliable.

CAGR / MaxDD (Calmar) for each book:

### `nifty500_pit`

| Strategy | `N` | No overlay | Monthly, debt | Weekly, debt | Daily, debt | Daily, gold |
|---|---:|---|---|---|---|---|
| `momentum_12_1` | 5 | 37.0% / -44.9% (0.82) | 34.3% / -28.3% (1.21) | 35.5% / -26.5% (1.34) | 30.6% / -26.3% (1.16) | 35.9% / -28.3% (1.27) |
| `momentum_12_1` | 10 | 32.4% / -46.9% (0.69) | 14.3% / -47.1% (0.30) | 25.4% / -34.3% (0.74) | 27.3% / -27.4% (1.00) | 32.0% / -30.4% (1.05) |
| `momentum_12_1` | 15 | 31.5% / -45.4% (0.69) | 14.3% / -44.8% (0.32) | 22.4% / -42.6% (0.53) | 19.5% / -40.4% (0.48) | 28.2% / -32.1% (0.88) |
| `momentum_12_1` | 20 | 27.3% / -43.7% (0.63) | 15.3% / -43.6% (0.35) | 19.1% / -48.0% (0.40) | 24.3% / -35.7% (0.68) | 34.4% / -24.6% (1.40) |
| `momentum_12_1` | 30 | 29.9% / -41.4% (0.72) | 18.2% / -41.4% (0.44) | 24.4% / -29.7% (0.82) | 25.5% / -30.3% (0.84) | 29.5% / -40.2% (0.73) |
| `sharpe_1y` | 5 | 28.3% / -42.3% (0.67) | 17.5% / -38.2% (0.46) | 30.3% / -28.1% (1.08) | 32.4% / -31.4% (1.03) | 44.7% / -26.9% (1.66) |
| `sharpe_1y` | 10 | 28.2% / -36.6% (0.77) | 17.7% / -36.6% (0.48) | 26.1% / -29.7% (0.88) | 31.4% / -21.2% (1.48) | 41.8% / -24.4% (1.71) |
| `sharpe_1y` | 15 | 29.1% / -36.0% (0.81) | 18.0% / -39.6% (0.46) | 26.9% / -23.2% (1.16) | 23.2% / -25.3% (0.92) | 27.8% / -32.5% (0.86) |
| `sharpe_1y` | 20 | 26.9% / -39.1% (0.69) | 16.7% / -38.5% (0.43) | 20.6% / -26.8% (0.77) | 22.2% / -25.3% (0.88) | 29.2% / -26.4% (1.11) |
| `sharpe_1y` | 30 | 29.1% / -37.3% (0.78) | 18.1% / -37.9% (0.48) | 19.4% / -29.2% (0.67) | 19.5% / -27.9% (0.70) | 26.1% / -30.8% (0.85) |
| `sharpe_avg_12_9_6_3` | 5 | 36.2% / -46.9% (0.77) | 21.7% / -40.6% (0.53) | 23.3% / -30.7% (0.76) | 30.9% / -31.6% (0.98) | 44.5% / -36.2% (1.23) |
| `sharpe_avg_12_9_6_3` | 10 | 35.5% / -36.3% (0.98) | 25.9% / -37.3% (0.70) | 28.1% / -22.2% (1.27) | 25.7% / -31.0% (0.83) | 36.1% / -28.2% (1.28) |
| `sharpe_avg_12_9_6_3` | 15 | 31.6% / -35.1% (0.90) | 26.3% / -31.1% (0.84) | 30.0% / -24.3% (1.23) | 27.2% / -29.0% (0.94) | 37.7% / -30.8% (1.22) |
| `sharpe_avg_12_9_6_3` | 20 | 27.8% / -34.1% (0.82) | 24.3% / -32.2% (0.75) | 24.8% / -27.1% (0.92) | 19.7% / -25.8% (0.76) | 29.5% / -29.3% (1.01) |
| `sharpe_avg_12_9_6_3` | 30 | 28.1% / -34.3% (0.82) | 20.3% / -34.9% (0.58) | 21.0% / -26.2% (0.80) | 20.7% / -25.1% (0.83) | 31.2% / -28.8% (1.08) |

### `india_turnover750_pit`, circuit-filtered

| Strategy | `N` | No overlay | Monthly, debt | Weekly, debt | Daily, debt | Daily, gold |
|---|---:|---|---|---|---|---|
| `momentum_12_1_cf3` | 5 | 19.8% / -71.3% (0.28) | 32.9% / -32.8% (1.00) | 30.9% / -38.6% (0.80) | 24.8% / -39.8% (0.62) | 31.0% / -33.5% (0.93) |
| `momentum_12_1_cf3` | 10 | 23.9% / -65.0% (0.37) | 22.1% / -46.2% (0.48) | 25.4% / -39.8% (0.64) | 23.5% / -37.6% (0.62) | 26.2% / -39.6% (0.66) |
| `momentum_12_1_cf3` | 15 | 23.4% / -59.9% (0.39) | 18.2% / -44.5% (0.41) | 19.8% / -34.9% (0.57) | 21.0% / -30.5% (0.69) | 24.5% / -35.1% (0.70) |
| `momentum_12_1_cf3` | 20 | 21.7% / -57.4% (0.38) | 16.9% / -43.9% (0.39) | 20.1% / -32.4% (0.62) | 21.0% / -31.6% (0.66) | 24.3% / -35.5% (0.68) |
| `momentum_12_1_cf3` | 30 | 25.1% / -54.3% (0.46) | 17.6% / -39.6% (0.44) | 20.9% / -31.5% (0.66) | 24.2% / -23.4% (1.04) | 28.5% / -26.6% (1.07) |
| `sharpe_1y_cf3` | 5 | 26.4% / -50.7% (0.52) | 15.6% / -44.4% (0.35) | 12.7% / -40.0% (0.32) | 17.8% / -29.4% (0.60) | 23.0% / -36.9% (0.62) |
| `sharpe_1y_cf3` | 10 | 29.9% / -38.0% (0.79) | 20.5% / -45.7% (0.45) | 20.1% / -36.0% (0.56) | 18.8% / -44.5% (0.42) | 25.2% / -38.5% (0.65) |
| `sharpe_1y_cf3` | 15 | 26.2% / -42.6% (0.61) | 18.2% / -46.3% (0.39) | 23.0% / -27.6% (0.83) | 22.7% / -35.0% (0.65) | 28.1% / -34.8% (0.81) |
| `sharpe_1y_cf3` | 20 | 26.2% / -44.2% (0.59) | 19.0% / -40.2% (0.47) | 22.1% / -30.4% (0.73) | 21.6% / -34.5% (0.63) | 26.3% / -31.6% (0.83) |
| `sharpe_1y_cf3` | 30 | 28.5% / -35.6% (0.80) | 16.6% / -47.0% (0.35) | 24.8% / -26.3% (0.94) | 22.7% / -32.0% (0.71) | 29.2% / -31.9% (0.92) |
| `sharpe_avg_12_9_6_3_cf3` | 5 | 28.1% / -54.2% (0.52) | 24.0% / -40.0% (0.60) | 22.7% / -37.3% (0.61) | 31.3% / -23.7% (1.32) | 37.2% / -27.4% (1.36) |
| `sharpe_avg_12_9_6_3_cf3` | 10 | 27.8% / -46.7% (0.59) | 19.6% / -38.3% (0.51) | 21.9% / -29.8% (0.74) | 26.2% / -26.2% (1.00) | 32.0% / -29.2% (1.10) |
| `sharpe_avg_12_9_6_3_cf3` | 15 | 27.4% / -36.0% (0.76) | 19.2% / -32.2% (0.60) | 18.7% / -32.3% (0.58) | 20.2% / -32.4% (0.62) | 27.7% / -30.4% (0.91) |
| `sharpe_avg_12_9_6_3_cf3` | 20 | 23.3% / -39.2% (0.59) | 14.4% / -40.6% (0.35) | 19.6% / -32.5% (0.60) | 16.3% / -30.2% (0.54) | 23.4% / -30.6% (0.76) |
| `sharpe_avg_12_9_6_3_cf3` | 30 | 24.1% / -42.1% (0.57) | 17.2% / -42.0% (0.41) | 21.8% / -28.4% (0.77) | 19.2% / -30.1% (0.64) | 25.0% / -38.7% (0.65) |
