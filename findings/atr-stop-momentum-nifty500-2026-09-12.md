# Stops that fire make momentum worse on Nifty 500, and ATR versus fixed barely matters

Date: windows end 2026-09-12. Rerun 2026-12-22 on main at `666397d`.
Scope: 960 rolling backtests, 0 failures.
Universe: `nifty500_pit`, point-in-time membership (794 candidate symbols, 6507 membership windows).
Prices: FMP, fetched again for this run.
Reproduce with `uv run python scripts/run_momentum_atr_stop_sweep.py`.

The same sweep on the S&P 500 is in [atr-stop-momentum-sp500-2026-09-12.md](atr-stop-momentum-sp500-2026-09-12.md).

This version replaces the run of 2026-11-06 on `2ff190e`.
Main changed fills, delisting handling and nominal NSE prices after that run (#245-#252), and the prices were fetched again.
Three statements changed:

- The old text said that `breakout` had a 27.5% CAGR at 5 years, the highest of the group.
  That does not reproduce: the rerun gives 11.9%, with a Sharpe of 0.658.
  The cause was not isolated.
- `pct_20` no longer ties `no_stop` on mean Sharpe.
  It is 0.082 behind.
- Stops deepen the median drawdown clearly only at 3 years.
  At 5 years the differences are 2.5 points or less.

The main conclusion did not change: no stop is the best arm.
The old versions are in git history.

## What was tested

Every momentum-family strategy in the registry (15 of them) against an ATR stop grid and a fixed stop grid, over nested trailing windows.

| Axis | Values |
|---|---|
| Strategies | `bb_breakout`, `breakout`, `donchian_breakout`, `ema_trend`, `ha_momentum`, `mom_lowvol_combo`, `momentum_12_1`, `momentum_12_1_ema10`, `momentum_12_1_riskadj`, `momentum_12_1_trend`, `rs_breakout`, `rs_momentum_regime`, `supertrend`, `supertrend_flip`, `supertrend_rsi` |
| ATR arms | `--stop-atr` at 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0 (window 14) |
| Fixed arms | `--stop-loss` at 4%, 6%, 8%, 10%, 12%, 15%, 20% |
| Control | `no_stop` |
| Windows | 1, 2, 3, 5 years, all ending 2026-09-12 |

Fixed: `hold=20`, `top=10`, `equal_slot` sizing, benchmark `^NSEI`, daily bars.

Windows are nested, so the 1-year sits inside the 5-year.
Read them as "did this hold up as the window shortened", not as four independent samples.

## The answer

**No stop wins.**
`no_stop` is the most frequent best arm, in 13 of 60 strategy x window cells.
The next are `atr_3.5` with 11 and `pct_20` with 10.
No stop arm beats `no_stop` in half of the cells:

| Arm | Cells where it beats `no_stop` (of 60) |
|---|---|
| `atr_3.5` | 27 |
| `pct_20` | 25 |
| `atr_3` | 23 |
| `atr_4` | 23 |
| `atr_2.5` | 19 |
| `pct_10` | 19 |
| `pct_15` | 17 |
| `pct_06` | 16 |
| `pct_12` | 15 |
| `atr_2` | 11 |
| `pct_04` | 10 |
| `pct_08` | 10 |
| `atr_0.5` | 7 |
| `atr_1.5` | 5 |
| `atr_1` | 4 |

Median Sharpe, all 15 strategies:

| arm | 1y | 2y | 3y | 5y |
|---|---|---|---|---|
| no_stop | 0.233 | -0.244 | 0.704 | 0.680 |
| pct_20 | 0.259 | -0.427 | 0.564 | 0.647 |
| atr_4 | 0.239 | -0.212 | 0.460 | 0.609 |
| atr_3.5 | 0.210 | -0.335 | 0.362 | 0.551 |
| pct_08 | 0.130 | -0.448 | 0.316 | 0.464 |
| atr_0.5 | -0.455 | -0.649 | 0.037 | 0.344 |

`no_stop` has the best median Sharpe at 3 and 5 years.
At 2 years `atr_4` is ahead by 0.032, and at 1 year several arms are ahead, with `pct_10` best (0.431).
The tight end is very bad: at 0.5x ATR the median hit rate falls from about 50% to 14%, because the stop is inside the daily noise of a Nifty 500 name.
It closes 86% of trades.

### Sharpe against the no-stop control

Delta in median Sharpe, arm minus `no_stop`.
**51 of 60 cells are negative.**
8 of the 9 positive cells are in the 1-year column, and the other is `atr_4` at 2 years.
At 3 and 5 years all 30 cells are negative.

| arm | 1y | 2y | 3y | 5y |
|---|---|---|---|---|
| atr_0.5 | -0.688 | -0.405 | -0.668 | -0.336 |
| atr_1 | -0.215 | -0.486 | -0.630 | -0.366 |
| atr_1.5 | -0.265 | -0.251 | -0.604 | -0.299 |
| atr_2 | -0.212 | -0.100 | -0.417 | -0.192 |
| atr_2.5 | +0.063 | -0.147 | -0.344 | -0.335 |
| atr_3 | +0.020 | -0.153 | -0.438 | -0.122 |
| atr_3.5 | -0.023 | -0.090 | -0.342 | -0.129 |
| atr_4 | +0.006 | +0.032 | -0.245 | -0.071 |
| pct_04 | -0.191 | -0.220 | -0.439 | -0.317 |
| pct_06 | +0.087 | -0.244 | -0.543 | -0.272 |
| pct_08 | -0.103 | -0.204 | -0.388 | -0.216 |
| pct_10 | +0.198 | -0.173 | -0.385 | -0.148 |
| pct_12 | +0.183 | -0.205 | -0.336 | -0.209 |
| pct_15 | +0.052 | -0.120 | -0.274 | -0.217 |
| pct_20 | +0.026 | -0.183 | -0.141 | -0.033 |

Averaged over the four windows, `no_stop` scores +0.343, `atr_4` +0.274 and `pct_20` +0.261.
Cells with Sharpe > 1.0: `no_stop` 5 of 60, best stop arms (`atr_2.5`, `atr_3.5`, `pct_10`) 3 of 60.

### Against the benchmark

^NSEI over these windows: -6.8% (1y), -4.0%/yr (2y), +5.3%/yr (3y), +6.2%/yr (5y).
Median annualised alpha:

| arm | 1y | 2y | 3y | 5y |
|---|---|---|---|---|
| no_stop | +0.113 | -0.008 | +0.083 | +0.074 |
| pct_20 | +0.114 | -0.040 | +0.060 | +0.057 |
| pct_15 | +0.129 | -0.037 | +0.027 | +0.033 |
| atr_3.5 | +0.114 | -0.026 | +0.014 | +0.045 |
| atr_4 | +0.114 | -0.006 | +0.037 | +0.057 |
| atr_2 | +0.073 | -0.025 | -0.000 | +0.027 |

At 3 and 5 years `no_stop` has the highest alpha, by about 2 points over the next arm.
The benchmark is a price index and the stocks are total return, so every alpha here is overstated by the dividend yield of the index.
Share of strategies that beat the index on CAGR at 5y: 80% with `no_stop`, 73% with `pct_20`, 67% with `atr_4`, and 27% to 47% for the ATR arms at 1.5x and below.

## Drawdown: the stop does not prevent it

Median max drawdown, relative to no stop (negative is worse):

| arm | 1y | 2y | 3y | 5y |
|---|---|---|---|---|
| atr_1.5 | -0.034 | -0.015 | -0.073 | -0.010 |
| atr_2.5 | -0.006 | -0.041 | -0.097 | -0.022 |
| atr_3 | -0.011 | -0.024 | -0.085 | -0.025 |
| atr_4 | -0.006 | -0.025 | -0.078 | -0.005 |
| pct_08 | -0.012 | -0.017 | -0.066 | +0.010 |
| pct_15 | -0.017 | -0.021 | -0.064 | -0.011 |
| pct_20 | +0.007 | -0.024 | -0.019 | -0.015 |

At 3 years, all 15 stop arms have a deeper median drawdown than no stop, by 1 to 10 points.
At 5 years, 12 of 15 are deeper, but by 2.5 points at most, and `atr_0.5` is 2.3 points shallower.
At 1 and 2 years, 12 and 11 of 15 are deeper, and the differences are small.
So a stop does not protect against drawdown here, and the damage is clear only at 3 years.

The likely mechanism is the one already seen with entry-only risk gates.
The stop sells into a pullback, and the strategy re-enters after the bounce has started.
You realize the loss and buy back higher, and doing that again and again through a drawdown adds to it.
The turnover agrees: median 5-year trade count goes from 590 with no stop to 2220 at 0.5x ATR, and is still 643 at 4x.

The stop does take risk off, but the worst case does not improve:

| 5-year median | no_stop | atr_0.5 | atr_2 | atr_4 |
|---|---|---|---|---|
| beta | 0.933 | 0.691 | 0.849 | 0.920 |
| annual vol | 0.212 | 0.168 | 0.188 | 0.213 |
| max drawdown | -0.356 | -0.334 | -0.359 | -0.361 |
| CAGR | 0.121 | 0.047 | 0.073 | 0.104 |

At 0.5x ATR, beta falls from 0.93 to 0.69 and volatility from 21.2% to 16.8%, but the drawdown improves by only 2.3 points, and median CAGR falls by 7.4 points.
An exit that only cut exposure would cut the worst case in line with the average risk.
This one cuts the average risk and keeps most of the worst case, and that gap is the churn.

## ATR versus a fixed stop: the mechanism is not the variable

Ranked by mean of the median Sharpe over the four windows, with the median share of trades the stop closed:

| arm | fires | 1y | 2y | 3y | 5y | mean |
|---|---|---|---|---|---|---|
| **no_stop** | 0% | 0.233 | -0.244 | 0.704 | 0.680 | +0.343 |
| atr_4 | 15% | 0.239 | -0.212 | 0.460 | 0.609 | +0.274 |
| pct_20 | 3% | 0.259 | -0.427 | 0.564 | 0.647 | +0.261 |
| pct_10 | 26% | 0.431 | -0.418 | 0.320 | 0.533 | +0.216 |
| pct_15 | 10% | 0.285 | -0.365 | 0.430 | 0.463 | +0.203 |
| pct_12 | 18% | 0.416 | -0.450 | 0.368 | 0.471 | +0.201 |
| atr_3.5 | 20% | 0.210 | -0.335 | 0.362 | 0.551 | +0.197 |
| atr_3 | 27% | 0.253 | -0.397 | 0.267 | 0.558 | +0.170 |
| atr_2.5 | 36% | 0.296 | -0.391 | 0.360 | 0.345 | +0.152 |
| pct_08 | 38% | 0.130 | -0.448 | 0.316 | 0.464 | +0.115 |
| atr_2 | 47% | 0.021 | -0.344 | 0.287 | 0.488 | +0.113 |
| pct_06 | 49% | 0.319 | -0.488 | 0.162 | 0.408 | +0.100 |
| pct_04 | 67% | 0.042 | -0.465 | 0.266 | 0.363 | +0.052 |
| atr_1.5 | 59% | -0.032 | -0.495 | 0.101 | 0.381 | -0.011 |
| atr_1 | 73% | 0.018 | -0.730 | 0.074 | 0.315 | -0.081 |
| atr_0.5 | 86% | -0.455 | -0.649 | 0.037 | 0.344 | -0.181 |

### Matched on firing rate

Comparing the best of eight ATR widths against one fixed level is not fair.
Two stops are comparable when they close a similar share of trades, so each fixed level is paired with the ATR width that fires at the nearest rate:

| fixed | fires | matched ATR | fires | Sharpe fixed | Sharpe ATR | gap | ATR wins (of 60 cells) |
|---|---|---|---|---|---|---|---|
| pct_04 | 0.67 | atr_1 | 0.73 | +0.052 | -0.081 | -0.133 | 20 |
| pct_06 | 0.49 | atr_2 | 0.47 | +0.100 | +0.113 | +0.013 | 27 |
| pct_08 | 0.38 | atr_2.5 | 0.36 | +0.115 | +0.152 | +0.037 | 38 |
| pct_10 | 0.26 | atr_3 | 0.27 | +0.216 | +0.170 | -0.046 | 29 |
| pct_12 | 0.18 | atr_3.5 | 0.20 | +0.201 | +0.197 | -0.004 | 45 |
| pct_15 | 0.10 | atr_4 | 0.15 | +0.203 | +0.274 | +0.071 | 39 |
| pct_20 | 0.03 | atr_4 | 0.15 | +0.261 | +0.274 | +0.013 | 23 |

ATR wins 4 of 7 pairs on the mean.
Per cell, ATR wins 221 of 420 matched comparisons (53%), close to a coin flip.
`atr_3.5` wins 45 of 60 cells against `pct_12`, but their means are equal, and fixed does better at the tight end.

The scale settles it.
Mean absolute gap between a matched ATR and fixed pair: **0.045 Sharpe**.
Gap from no stop to the average stop arm: **0.224**.
The choice of mechanism matters about five times less than the choice to run a stop at all.

### One variable explains it

Pool all 15 stop arms, both families together, and regress mean Sharpe on the share of trades the stop closed:

```
corr(firing rate, Sharpe) = -0.952        R^2 = 0.907
  ATR arms only:   -0.988
  fixed arms only: -0.956

residual once firing rate is accounted for:
  ATR   -0.004
  fixed +0.005
```

Firing rate alone explains 91% of the variance across arms, and the family label adds 0.009 Sharpe on top of it, which is noise.
The fit gives +0.309 for a stop that never fires, and the measured no-stop result is +0.343, a little better than the trend predicts.
The relation is monotone for the ATR arms and nearly so for the fixed arms, and the optimum is at zero.

### ATR's own claim gets weak support

The case for ATR is not a higher mean.
It is that a stop scaled to each name's range should make outcomes more uniform across names.
Dispersion of Sharpe across the 15 strategies, matched pairs: ATR tighter in 5, fixed tighter in 2.
Against no stop (0.35) the effect is small: `atr_3` is at 0.31, `atr_3.5` at 0.33 and `atr_4` at 0.35.
It comes with a lower mean, so it is not a reason to add a stop.

## Which strategy, then

The sweep was built to test the stop, but it also ranks the 15 strategies against each other on one setup.
Unstopped, `hold=20`, `top=10`, ranked by mean Sharpe over the four windows:

| strategy | 1y | 2y | 3y | 5y | mean | worst |
|---|---|---|---|---|---|---|
| ha_momentum | 1.362 | -0.198 | 1.019 | 1.157 | 0.835 | -0.20 |
| momentum_12_1_ema10 | 1.265 | 0.093 | 0.964 | 0.622 | 0.736 | 0.09 |
| momentum_12_1 | 1.014 | -0.244 | 0.985 | 0.782 | 0.634 | -0.24 |
| momentum_12_1_riskadj | 0.882 | -0.127 | 0.754 | 0.782 | 0.573 | -0.13 |
| breakout | 0.978 | -0.124 | 0.704 | 0.658 | 0.554 | -0.12 |
| momentum_12_1_trend | 0.960 | -0.531 | 0.642 | 0.764 | 0.459 | -0.53 |
| ema_trend | 0.233 | -0.257 | 0.731 | 0.581 | 0.322 | -0.26 |
| mom_lowvol_combo | -0.034 | -0.651 | 0.782 | 0.886 | 0.246 | -0.65 |
| bb_breakout | 0.278 | -0.538 | 0.473 | 0.680 | 0.223 | -0.54 |
| supertrend_rsi | -0.509 | -0.257 | 0.801 | 0.683 | 0.180 | -0.51 |
| rs_momentum_regime | -0.202 | -0.031 | 0.422 | 0.494 | 0.171 | -0.20 |
| rs_breakout | -0.525 | -0.162 | 0.537 | 0.689 | 0.135 | -0.52 |
| supertrend_flip | -0.093 | -0.198 | 0.226 | 0.094 | 0.007 | -0.20 |
| donchian_breakout | -0.643 | -0.400 | 0.022 | 0.258 | -0.191 | -0.64 |
| supertrend | -1.249 | -0.819 | -0.031 | 0.295 | -0.451 | -1.25 |

Five-year detail for the leaders by Sharpe, against a benchmark that returned 6.2%/yr:

| strategy | Sharpe | CAGR | alpha | beta | max DD | profit factor |
|---|---|---|---|---|---|---|
| ha_momentum | 1.157 | 25.1% | +20.4% | 0.93 | -26.4% | 1.50 |
| mom_lowvol_combo | 0.886 | 12.1% | +7.3% | 0.76 | -22.8% | 1.42 |
| momentum_12_1 | 0.782 | 18.5% | +14.3% | 1.07 | -38.9% | 1.33 |
| momentum_12_1_riskadj | 0.782 | 16.4% | +11.6% | 1.01 | -36.7% | 1.33 |
| momentum_12_1_trend | 0.764 | 17.5% | +13.3% | 1.05 | -42.1% | 1.31 |

`ha_momentum` has the best mean over the four windows and the best 5-year Sharpe and CAGR.
`momentum_12_1_ema10` is the only strategy that is positive in all four windows, but only just at 2 years (0.093).
`breakout` has the lowest 5-year drawdown (-20.6%), with a CAGR of 11.9% and a Sharpe of 0.658.

Three limits.
Best-of-15 on one dataset is selection bias, and the gaps at the top (`ha_momentum`, `momentum_12_1_ema10`, `momentum_12_1`) are too small to trust the order.
The gap to the bottom of the table is large enough to trust.
The 2-year column is negative almost everywhere because the index returned -4.0%/yr over that window; that is the market, not instability.
And every stop arm costs `ha_momentum` at least 0.274 mean Sharpe, which fits: its own exits already work, and the stop fights them.

Avoid `supertrend`, `supertrend_flip` and `donchian_breakout`.
They are last on mean Sharpe (-0.45, 0.01 and -0.19), and all three trail the index over five years (3.7%, -0.2% and 3.1% a year against 6.2%).

## Two caveats on reading this

**The per-strategy "best ATR" numbers are selection bias.**
Picking the best of 8 ATR widths per strategy will beat a single arm by chance alone.
The table is here for completeness, not as a result:

| strategy | no_stop 5y | best ATR 5y | best arm | delta |
|---|---|---|---|---|
| supertrend_flip | 0.094 | 0.357 | atr_0.5 | +0.263 |
| momentum_12_1 | 0.782 | 0.962 | atr_3.5 | +0.180 |
| rs_breakout | 0.689 | 0.866 | atr_3.5 | +0.177 |
| rs_momentum_regime | 0.494 | 0.625 | atr_2.5 | +0.131 |
| momentum_12_1_trend | 0.764 | 0.874 | atr_3 | +0.110 |
| donchian_breakout | 0.258 | 0.332 | atr_2 | +0.074 |
| supertrend_rsi | 0.683 | 0.754 | atr_2.5 | +0.070 |
| momentum_12_1_riskadj | 0.782 | 0.844 | atr_3.5 | +0.061 |
| ema_trend | 0.581 | 0.609 | atr_4 | +0.028 |
| momentum_12_1_ema10 | 0.622 | 0.632 | atr_3.5 | +0.010 |
| mom_lowvol_combo | 0.886 | 0.849 | atr_2.5 | -0.038 |
| breakout | 0.658 | 0.551 | atr_3.5 | -0.108 |
| supertrend | 0.295 | 0.006 | atr_4 | -0.289 |
| bb_breakout | 0.680 | 0.279 | atr_4 | -0.401 |
| ha_momentum | 1.157 | 0.669 | atr_4 | -0.488 |

Even with the selection advantage, 5 of 15 strategies are still worse off, and `atr_3.5` is the most frequent best arm.
The best widths are scattered from 0.5x to 4x, which is what chance looks like.

**Costs were zero.**
The sweep ran `slippage_bps=0`, `commission_bps=0`, `cost_model=flat`.
A stop that multiplies turnover by 1.1x to 3.8x would lose more under the India cost model.
So the negative result is conservative.

## What I did not test

- A **trailing** ATR stop (chandelier).
  Every arm here is a static level set at entry.
  A stop that ratchets up may not have the "sell the dip, buy the bounce" failure in the same way, and it is the obvious next experiment.
- ATR windows other than 14.
- Pairing the stop with `--sizing atr_risk`, which now reads the same distance.
  Every run used `equal_slot`, so position size was constant across arms and the comparison isolates the exit.
- Non-momentum strategies.

## Recommendation

Do not put a stop of either kind on these momentum strategies on Nifty 500.
"ATR or fixed percent" is the wrong question.
Matched on how often they fire, the two are within 0.05 Sharpe of each other on average and split the head-to-head cells 53/47, while the average stop gives up 0.22 Sharpe against no stop.
Firing rate is the variable, and the best value is zero.

The feature is still worth having.
It fixes a real disagreement where `atr_risk` sizing assumed a stop the engine never applied.
On this evidence it should stay off by default for momentum, which is what it is.

If a stop is required for reasons outside the backtest (a mandate, a risk limit), take the widest one that meets the constraint.
`atr_4` and `pct_20` cost the least, and they cost the least because they seldom fire.
