# Effect of the data-integrity repairs on one strategy

These runs measure how much the input repairs move a result.
They do not show that the strategy is good, and no costs beyond the stated ones are included.

- Strategy: `momentum_12_1`, hold 21, top 10, 2021-12-20 to 2026-12-18, 570 trades in each run.
- US universe: `sp500`. India universe: `nifty500_pit`.
- Holdout: sessions after 2026-12-18 were not used.
- "Before" is commit `fda53a6`. "After" is the branch that adds this file.

## Same frozen inputs, old and new code

`scripts/frozen_backtest.py` replayed every no-cost run twice, with no network, and both ledgers were identical.

| Run | CAGR before | CAGR after | Sharpe before | Sharpe after | Max drawdown before | Max drawdown after |
|---|---:|---:|---:|---:|---:|---:|
| US, no costs | 17.50% | 21.76% | 0.596 | 0.682 | -58.97% | -55.71% |
| India, no costs | 27.43% | 27.15% | 1.049 | 1.043 | -40.05% | -38.85% |
| India, `--cost-model india --slippage-bps 10` | 22.03% | 21.13% | 0.886 | 0.860 | -41.74% | -40.93% |

The US run moves because it now uses dated S&P 500 membership.
Before, two samples that Wikipedia did not serve discarded all 22 and the run used today's list.
Two samples are still carried from an earlier date: 2021-12-20 from 2021-11-07, and 2026-12-18 from 2026-10-01.

The India run moves because renamed companies stay in the index and because repeated and false vendor bars are repaired.

## Damaged India histories, repaired from the vendor

37 of 752 cached names missed more than 10 NSE sessions in the window, 27,879 bars in total.
After one online run, 3 names and 3,428 bars remain.
Yahoo itself has no history for these: GSPL, JBCHEPHARM and MAHSCOOTER.

| India, `--cost-model india --slippage-bps 10` | CAGR | Sharpe | Max drawdown |
|---|---:|---:|---:|
| Old code, damaged cache | 22.03% | 0.886 | -41.74% |
| Old code, repaired cache | 19.32% | 0.803 | -42.49% |
| New code, repaired cache | 21.14% | 0.860 | -40.79% |

## Status of earlier findings

The other files in this directory were not rerun.
Their India results used the same vendor cache, so treat them as provisional.
