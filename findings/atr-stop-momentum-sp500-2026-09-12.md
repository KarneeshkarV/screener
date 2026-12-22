# On the S&P 500 a wide ATR stop is about neutral, and a tight stop still hurts

Date: windows end 2026-09-12. Rerun 2026-12-22 on main at `666397d`.
Scope: 960 rolling backtests, 0 failures.
Universe: `sp500`, point-in-time membership (611 candidate symbols, 11073 membership windows, Wikipedia revision snapshots).
Benchmark: `SPY`.
Reproduce with `uv run python scripts/run_momentum_atr_stop_sweep.py --market us`.

This version replaces the run of 2026-11-08 on `2ff190e`.
The main changed statement: the old text gave `atr_3` to `atr_4` a gain of +0.10 to +0.11 Sharpe at 5 years.
The rerun gives +0.00 to +0.02, because the 5-year median with no stop is now 0.854, not 0.746.

FMP returned rate-limit errors early in this rerun, and `bb_breakout` first ran without 39 symbols.
Those 64 runs were discarded and done again.
In the final set, all 960 runs miss the same two symbols, `PARA` and `SATS`.
**Check the warnings of each run after a rate-limit error: the sweep does not count missing symbols as a failure.**

This is the same sweep as [the Nifty 500 study](atr-stop-momentum-nifty500-2026-09-12.md), on the US market.
Same 15 strategies, same 16 arms, same four windows, same `hold=20`, `top=10`, `equal_slot` sizing, zero costs.
Only the universe and the benchmark change.
The cross-market comparison is at the end.

## One symbol is excluded: `PARA`

FMP serves corrupt history for `PARA`.
After Paramount delisted, FMP gave the ticker to "Parabolic Technologies, Inc.".
Its bars before 2025 are near $1,000,000 with volume 1 and repeated 10x one-day jumps.
FMP's live API serves the same data, so a cache refresh does not fix it.
On the first run this put +904% trades into every momentum strategy: `ha_momentum` showed a 60% 5-year CAGR at 165% volatility.

The sweep script drops `PARA` for `--market us` by serving it no bars.
The engine then lists it with the other vendor gaps in each run's warnings (`PARA, SATS`), so the exclusion is visible.
The highest annual volatility in all 960 runs is 57% (`momentum_12_1_trend`, 1 year, +114% CAGR).
In the earlier run the 1-year `momentum_12_1` result was checked: its best trades were `MU`, `SNDK`, `STX` and `WDC` in the 2026 memory rally.
The trades were not inspected again in this rerun.

A scan at the time of the first run flagged 79 other symbols with the same jump pattern.
Only `SBNY` is in the S&P 500 candidate list, and its jumps are the real 2023 collapse, so it stays in.
The other 78 are outside this universe.
Fixing the provider is out of scope here.

## The answer

**Tight stops hurt, as on Nifty 500. Wide ATR stops (3x to 4x) are about neutral.**
51 of 60 cells in the delta table are negative.
The 9 positive cells are all wide stops: `atr_3`, `atr_3.5`, `atr_4`, `pct_15` and `pct_20`.

| Arm | Cells where it beats `no_stop` (of 60) |
|---|---|
| `atr_3` | 35 |
| `atr_4` | 33 |
| `pct_20` | 31 |
| `atr_3.5` | 29 |
| `pct_15` | 26 |
| `atr_2.5` | 25 |
| `atr_2` | 20 |
| `pct_12` | 19 |
| `pct_10` | 16 |
| `atr_1.5` | 15 |
| `pct_04` | 15 |
| `pct_06` | 11 |
| `atr_1` | 8 |
| `pct_08` | 8 |
| `atr_0.5` | 7 |

`no_stop` is the most frequent best arm (12 of 60 cells), then `atr_4` (11) and `atr_3` (7).
`atr_4` beats `no_stop` on mean Sharpe for 10 of the 15 strategies.

### Sharpe against the no-stop control

Delta in median Sharpe, arm minus `no_stop`:

| arm | 1y | 2y | 3y | 5y |
|---|---|---|---|---|
| atr_0.5 | -0.594 | -0.519 | -0.217 | -0.155 |
| atr_1 | -0.402 | -0.401 | -0.239 | -0.145 |
| atr_1.5 | -0.276 | -0.241 | -0.243 | -0.127 |
| atr_2 | -0.269 | -0.201 | -0.211 | -0.063 |
| atr_2.5 | -0.137 | -0.150 | -0.173 | -0.083 |
| atr_3 | +0.072 | -0.021 | -0.110 | +0.002 |
| atr_3.5 | +0.058 | -0.027 | -0.052 | +0.013 |
| atr_4 | +0.129 | +0.052 | -0.004 | +0.020 |
| pct_04 | -0.260 | -0.354 | -0.157 | -0.091 |
| pct_06 | -0.225 | -0.348 | -0.183 | -0.218 |
| pct_08 | -0.389 | -0.221 | -0.229 | -0.179 |
| pct_10 | -0.164 | -0.277 | -0.162 | -0.167 |
| pct_12 | -0.101 | -0.066 | -0.123 | -0.169 |
| pct_15 | -0.008 | +0.031 | -0.033 | -0.113 |
| pct_20 | -0.038 | -0.034 | -0.011 | +0.029 |

The 3-year column is negative for every arm.
At 5 years only `atr_3`, `atr_3.5`, `atr_4` and `pct_20` are positive, by 0.03 at most.
The larger gains of the wide ATR stops are in the 1-year column.

### Against the benchmark

SPY over these windows: +17.5% (1y), +18.3%/yr (2y), +21.1%/yr (3y), +12.9%/yr (5y).
Median annualised alpha:

| arm | 1y | 2y | 3y | 5y |
|---|---|---|---|---|
| no_stop | +0.116 | +0.166 | +0.083 | +0.085 |
| atr_4 | +0.143 | +0.187 | +0.126 | +0.093 |
| pct_20 | +0.119 | +0.189 | +0.105 | +0.097 |
| atr_2 | +0.089 | +0.095 | +0.057 | +0.076 |
| atr_0.5 | +0.023 | +0.047 | +0.050 | +0.046 |

Median 5-year CAGR: 18.2% with `no_stop`, 18.8% with `atr_4`, 19.0% with `pct_20`.
Share of strategies that beat SPY on CAGR at 5y: 67% with `no_stop`, `atr_3`, `atr_4` and `pct_20`, and 40% with `atr_0.5`.

## Drawdown: stops do not deepen it on the US

Median max drawdown, relative to no stop (negative is worse):

| arm | 1y | 2y | 3y | 5y |
|---|---|---|---|---|
| atr_0.5 | -0.035 | +0.049 | +0.028 | +0.032 |
| atr_1 | -0.018 | +0.022 | -0.005 | -0.000 |
| atr_2 | -0.033 | +0.038 | +0.011 | +0.019 |
| atr_3 | +0.000 | +0.045 | +0.039 | +0.026 |
| atr_4 | +0.027 | +0.035 | +0.014 | +0.003 |
| pct_04 | +0.019 | +0.070 | +0.047 | +0.047 |
| pct_20 | +0.005 | +0.017 | +0.028 | +0.007 |

Over all 15 stop arms, deeper cells per window: 4 at 1y, 0 at 2y, 1 at 3y, 1 at 5y.
The deeper cells are small (at most 3.5 points, and flat at 5y).
This is the opposite of Nifty 500, where 12 of 15 arms are deeper at 5 years and all 15 at 3 years.

| 5-year median | no_stop | atr_0.5 | atr_2 | atr_4 |
|---|---|---|---|---|
| beta | 0.842 | 0.624 | 0.755 | 0.798 |
| annual vol | 0.226 | 0.187 | 0.208 | 0.226 |
| max drawdown | -0.286 | -0.254 | -0.267 | -0.284 |
| CAGR | 0.182 | 0.120 | 0.166 | 0.188 |

On the US, a tight stop cuts the worst case a little together with the average risk (3.2 points at 0.5x ATR), and costs 6.2 points of median CAGR.
The churn is still there (5-year median trades: 602 unstopped, 2095 at 0.5x ATR, 663 at 4x), but it does not show up as a deeper drawdown.

## ATR versus a fixed stop: on the US, ATR wins

Ranked by mean of the median Sharpe over the four windows, with the median share of trades the stop closed:

| arm | fires | 1y | 2y | 3y | 5y | mean |
|---|---|---|---|---|---|---|
| atr_4 | 14% | 1.366 | 1.241 | 1.173 | 0.874 | 1.163 |
| **no_stop** | 0% | 1.236 | 1.188 | 1.176 | 0.854 | 1.114 |
| atr_3.5 | 20% | 1.294 | 1.161 | 1.125 | 0.867 | 1.112 |
| pct_20 | 3% | 1.199 | 1.154 | 1.165 | 0.883 | 1.100 |
| atr_3 | 26% | 1.309 | 1.167 | 1.066 | 0.856 | 1.099 |
| pct_15 | 9% | 1.228 | 1.220 | 1.143 | 0.741 | 1.083 |
| pct_12 | 15% | 1.135 | 1.123 | 1.053 | 0.684 | 0.999 |
| atr_2.5 | 35% | 1.099 | 1.039 | 1.004 | 0.771 | 0.978 |
| atr_2 | 45% | 0.968 | 0.988 | 0.965 | 0.790 | 0.928 |
| pct_10 | 23% | 1.072 | 0.911 | 1.014 | 0.687 | 0.921 |
| pct_04 | 59% | 0.976 | 0.834 | 1.020 | 0.763 | 0.898 |
| atr_1.5 | 56% | 0.960 | 0.948 | 0.933 | 0.727 | 0.892 |
| pct_06 | 43% | 1.011 | 0.841 | 0.994 | 0.636 | 0.870 |
| pct_08 | 32% | 0.847 | 0.968 | 0.947 | 0.674 | 0.859 |
| atr_1 | 69% | 0.834 | 0.787 | 0.937 | 0.708 | 0.817 |
| atr_0.5 | 84% | 0.642 | 0.670 | 0.959 | 0.698 | 0.742 |

### Matched on firing rate

| fixed | fires | matched ATR | fires | Sharpe fixed | Sharpe ATR | gap | ATR wins (of 60 cells) |
|---|---|---|---|---|---|---|---|
| pct_04 | 0.59 | atr_1.5 | 0.56 | 0.898 | 0.892 | -0.006 | 40 |
| pct_06 | 0.43 | atr_2 | 0.45 | 0.870 | 0.928 | +0.057 | 33 |
| pct_08 | 0.32 | atr_2.5 | 0.35 | 0.859 | 0.978 | +0.119 | 48 |
| pct_10 | 0.23 | atr_3 | 0.26 | 0.921 | 1.099 | +0.178 | 47 |
| pct_12 | 0.15 | atr_4 | 0.14 | 0.999 | 1.163 | +0.164 | 49 |
| pct_15 | 0.09 | atr_4 | 0.14 | 1.083 | 1.163 | +0.080 | 40 |
| pct_20 | 0.03 | atr_4 | 0.14 | 1.100 | 1.163 | +0.063 | 33 |

ATR wins 6 of 7 pairs on the mean, and 290 of 420 matched cells (69%).
Mean absolute gap between a matched pair: 0.096 Sharpe.
Gap from no stop to the average stop arm: 0.150.
On Nifty 500 the mechanism matters about five times less than the choice to stop at all.
On the S&P 500 it matters about two thirds as much.

### Firing rate still explains most of it

```
corr(firing rate, Sharpe) = -0.855        R^2 = 0.731
  ATR arms only:   -0.988
  fixed arms only: -0.818

residual once firing rate is accounted for:
  ATR   +0.038
  fixed -0.044
```

Firing rate explains 73% of the variance across arms.
The relation is monotone for ATR, but not for the fixed stops, where 8% is the worst level.
The family label adds 0.082 Sharpe on top, against 0.009 on Nifty 500.
The fit gives 1.126 for a stop that never fires, and the measured no-stop result is 1.114, close to the trend.

Dispersion of Sharpe across the 15 strategies: `no_stop` 0.32, `atr_3` 0.31, `atr_3.5` 0.32, `atr_4` 0.29, `pct_15` 0.30, `pct_20` 0.30.
Wide stops of both kinds compress it very little, so this does not support ATR in particular.

## Which strategy, then

Unstopped, ranked by mean Sharpe over the four windows:

| strategy | 1y | 2y | 3y | 5y | mean | worst |
|---|---|---|---|---|---|---|
| bb_breakout | 1.263 | 1.640 | 1.579 | 0.751 | 1.308 | 0.75 |
| momentum_12_1_trend | 1.623 | 1.270 | 1.188 | 0.950 | 1.258 | 0.95 |
| rs_momentum_regime | 1.236 | 1.347 | 1.271 | 1.080 | 1.234 | 1.08 |
| momentum_12_1_riskadj | 1.489 | 1.162 | 1.317 | 0.962 | 1.233 | 0.96 |
| momentum_12_1 | 1.531 | 1.292 | 1.163 | 0.944 | 1.232 | 0.94 |
| supertrend_flip | 1.335 | 1.191 | 1.178 | 1.035 | 1.185 | 1.03 |
| momentum_12_1_ema10 | 1.251 | 1.188 | 1.302 | 0.931 | 1.168 | 0.93 |
| ema_trend | 1.407 | 1.141 | 1.026 | 0.854 | 1.107 | 0.85 |
| rs_breakout | 0.979 | 1.435 | 1.277 | 0.662 | 1.088 | 0.66 |
| breakout | 0.789 | 1.313 | 1.097 | 0.947 | 1.036 | 0.79 |
| mom_lowvol_combo | 0.990 | 0.995 | 1.176 | 0.546 | 0.927 | 0.55 |
| donchian_breakout | 1.114 | 0.704 | 1.027 | 0.794 | 0.910 | 0.70 |
| supertrend_rsi | 0.639 | 0.815 | 0.676 | 0.452 | 0.645 | 0.45 |
| ha_momentum | 0.457 | 0.834 | 0.630 | 0.656 | 0.644 | 0.46 |
| supertrend | 0.512 | -0.542 | 0.181 | 0.361 | 0.128 | -0.54 |

Five-year detail for the leaders by Sharpe, against SPY at 12.9%/yr:

| strategy | Sharpe | CAGR | alpha | beta | max DD | profit factor |
|---|---|---|---|---|---|---|
| rs_momentum_regime | 1.080 | 26.7% | +14.5% | 0.97 | -28.5% | 1.53 |
| supertrend_flip | 1.035 | 24.7% | +12.4% | 0.98 | -26.4% | 1.49 |
| momentum_12_1_riskadj | 0.962 | 29.1% | +17.3% | 1.07 | -35.5% | 1.83 |
| momentum_12_1_trend | 0.950 | 33.3% | +18.9% | 1.36 | -35.7% | 1.73 |
| breakout | 0.947 | 18.8% | +8.5% | 0.82 | -30.0% | 1.61 |

`rs_momentum_regime` is the most stable: best 5-year Sharpe and the best worst-window Sharpe.
`bb_breakout` has the best mean, but its 5-year Sharpe (0.751) is only tenth of 15, so it is a recent-window result.
The `momentum_12_1` family takes four of the top seven places, at a beta above 1.
The gaps across the top nine (1.09 to 1.31) are too small to trust the order.

## Cross-market comparison

Both columns are from the rerun of 2026-12-22.

| | Nifty 500 | S&P 500 |
|---|---|---|
| Negative delta cells (of 60) | 51 | 51 |
| Best arm by mean Sharpe | `no_stop` (+0.069 over `atr_4`) | `atr_4` (+0.049 over `no_stop`) |
| `atr_4` beats `no_stop` (cells of 60) | 23 | 33 |
| Stop arms with deeper 3y / 5y drawdown (of 15) | 15 / 12 | 1 / 1 |
| corr(firing rate, Sharpe) | -0.952 | -0.855 |
| ATR wins matched cells | 53% | 69% |
| Matched gap / stop-vs-no-stop gap | 0.045 / 0.224 | 0.096 / 0.150 |
| Tightest stop (0.5x ATR): hit rate, share of trades closed | 14%, 86% | 15%, 84% |

What holds in both markets:

- Firing rate is the main variable, and the relation is monotone for the ATR arms.
- Tight stops (0.5x to 2.5x ATR, 4% to 12% fixed) are worse than no stop on mean Sharpe.
- Every arm is below no stop at 3 years.

What does not hold:

- On Nifty 500 most stops deepen the drawdown.
  On the S&P 500 they do not.
- On Nifty 500 ATR and fixed are a coin flip.
  On the S&P 500 ATR wins 6 of 7 matched pairs.
- On Nifty 500 `atr_4` costs 0.069 mean Sharpe.
  On the S&P 500 it adds 0.049, most of it from the 1-year window.

Strategy ranks do not carry over (Spearman 0.20 on mean Sharpe):

| strategy | Nifty 500 rank | S&P 500 rank |
|---|---|---|
| ha_momentum | 1 | 14 |
| momentum_12_1_ema10 | 2 | 7 |
| momentum_12_1 | 3 | 5 |
| momentum_12_1_riskadj | 4 | 4 |
| breakout | 5 | 10 |
| momentum_12_1_trend | 6 | 2 |
| ema_trend | 7 | 8 |
| mom_lowvol_combo | 8 | 11 |
| bb_breakout | 9 | 1 |
| supertrend_rsi | 10 | 13 |
| rs_momentum_regime | 11 | 3 |
| rs_breakout | 12 | 9 |
| supertrend_flip | 13 | 6 |
| donchian_breakout | 14 | 12 |
| supertrend | 15 | 15 |

Only the `momentum_12_1` family is in the top seven in both markets.
`supertrend` is last in both.
`ha_momentum`, the Nifty 500 leader, is second from last on the US, and `supertrend_flip`, which loses a little money over 5 years on Nifty 500, is sixth on the US.
Do not carry a strategy choice from one market to the other without a run.

## Caveats

**`atr_4` is the best of 15 arms on one dataset.**
Its +0.049 mean Sharpe edge is selection-biased, and the windows are nested, so the 60 cells are not independent.
By window the edge is +0.129, +0.052, -0.004 and +0.020 (1, 2, 3 and 5 years), so it is almost absent in the longer windows.
Read it as "a wide ATR stop does not hurt on the US", not as a gain.

**Costs were zero.**
`atr_4` adds about 10% more trades at 5 years (663 against 602), so costs would take part of a small edge.
The tight arms multiply trades by up to 3.5x and would lose more.

**`PARA` is excluded and `SATS` has no FMP history.**
Both appear in each run's warnings.

## Recommendation

Keep the stop off by default for momentum in both markets.
On the US, if a stop is required, use a wide ATR stop (3x to 4x, window 14).
It costs little or nothing, and it beats the fixed stops that fire at a similar rate.
Do not use a tight stop of either kind in either market.

The next experiment is the same as for Nifty 500: a trailing ATR stop, and `--sizing atr_risk` with the stop on.
