# Backtest accuracy plan

Proposed against `47f3191` after one independent Opus 5.5 source review.
The probes used offline synthetic data.
They demonstrate how assumptions affect results, without estimating how often these cases occur in live markets.

## Decisions

- Keep existing replay defaults so old reports can be reproduced.
- Give historical comparisons an explicit end date independent of the trades.
- Offer a policy that holds capital during quote gaps and makes unresolved positions visible.
- Distinguish skipped simulations from measured zero risk before adding simulation methods.
- Use the existing walk-forward evidence checks, embargo, trial tracking and future-data tests.

## 1. Compare historical runs over the same dates

The current [historical engine](../../screener/backtester/historical.py) ends a traded run at the final exit to prevent extra provider history from changing metrics.
An empty selection uses a business-day estimate, while an unfilled order can leave the full simulation calendar in the result.
In one 20-bar fixture these paths gave 22, 30 and 75 marks respectively.

Add an optional historical `--evaluation-end` in the configuration, CLI and workflow.
With no end supplied, keep the current replay semantics and label the observed window.
With an end supplied, build the calendar once from the signal through the cutoff, using exchange sessions where available and reporting fallback coverage.
Use that calendar for selection outcomes, simulation, cash, benchmark and metrics.
Stop new fills and reserve rotations at the boundary.
Apply the existing terminal rule to tradable holdings and the gap policy in step 3 to unavailable holdings.
Flag inadequate coverage and exclude incomplete comparisons from ranking.
The padded fetch horizon is an implementation detail.
The final exit must never move the requested end.

**Acceptance tests**

- Use a signal at bar 0, entry at bar 1 and `hold=20`, with the cutoff at bar 21.
  The [hold calculation](../../screener/backtester/core.py) starts at entry.
  All four cases - early stop, normal hold, no signal and unfilled limit - must use the same 22 marks and benchmark.
- With a 100 to 90 gap, flat prices thereafter, zero costs and no reinvestment, the stopped and held portfolios have identical equity, Sharpe and CAGR.
  Exposure can differ.
- Cover late reserve entries, insufficient data, holidays and intraday cutoffs.
  Append or perturb later bars and require unchanged results through the cutoff.
  Retain the existing [provider-length regression](../../tests/test_backtest_correctness_review.py).

## 2. Show when Monte Carlo did not run

The [research pipeline](../../screener/backtester/optimization/research_report.py) already skips inadequate out-of-sample evidence.
Its zero-filled fallback still prints 0% risk of ruin when no paths ran.

Carry the existing reason and source through the console, HTML and JSON.
Show unavailable metrics as `N/A` and use nulls in a versioned JSON contract.
Distinguish requested iterations from completed iterations.
Keep genuine simulated zeroes numeric.

**Acceptance test** - Extend [the oversized-block test](../../tests/test_research_report.py) with 15 returns and a requested block of 20.
Require zero completed paths, an explicit reason, no numeric risk estimate and the existing insufficient-data verdict.
Also cover ruined equity, too few returns and successful runs.

## 3. Keep unavailable holdings in the portfolio

The [documented three-session rule](../india-backtest-integrity.md) assumes liquidation at the last close less a haircut.
Preserve this mode and identify assumed sales separately from confirmed events.
Add an opt-in freeze policy to both engines through the [shared day loop](../../screener/backtester/day_loop.py).

1. On missing quotes, retain the shares and slot, mark the price stale, and prohibit sale proceeds or replacement orders.
   Keep existing pending-entry expiry separate.
2. Resume valuation on fresh quotes and permit execution only on a tradable bar.
   Never inspect future bars to decide whether a gap is temporary.
3. At the cutoff, expose unresolved holdings and last-mark age in the result.
   Extend [portfolio curve reconstruction](../../screener/backtester/portfolio.py) to include open quantities and dividends without a fictitious closing trade.
   Reconcile cash plus marked holdings to equity, and keep unrealized gains separate from closed-trade metrics.
4. Show last-mark and zero-recovery scenarios for unresolved positions.
   Exclude unresolved runs from optimization and risk conclusions.
   A walk-forward fold that requires flat positions must report insufficient evidence if it cannot close.

**Acceptance tests** - For both engines, buy at 100, omit three sessions with the benchmark present, then reopen at 50 and hold flat.
The freeze policy must show a 50% loss for a fully invested zero-cost portfolio.
The legacy policy must reproduce the original 0% result.
With no reopening, require an unresolved holding, no sale and no released cash.
Compare prefixes with and without future resumption, including pending orders, partial exits and slot rotation.
Extend [the existing causality tests](../../tests/correctness/test_causal_delisting_rank_and_cutoff.py).

## 4. Add dated evidence and exit constraints

Reuse the [point-in-time data contract](../pit-market-data.md) for security IDs and inclusive listing bounds.
Require evidence of when the delisting became known.
The current [loader](../../scripts/pit_market_data.py) exports dates and flags, which alone cannot establish announcement timing or settlement value.
Keep proceeds unavailable until supported by dated settlement evidence.
Test late announcements and missing recovery terms.

For Indian stocks, model blocked sales through consecutive lower-circuit locks.
Use dated exchange evidence where possible and label price-only approximations as stress scenarios.
Test stops, partial sales, time exits and forced exits against the first executable price.
Then add volume-limited sales with remaining quantities carried forward.

## 5. Measure Monte Carlo sensitivity

Keep [the current circular bootstrap](../../screener/backtester/optimization/monte_carlo.py) and its seeded output.
Report the input source separately for rolling equity, walk-forward out-of-sample equity and trade ledgers.
For eligible equity runs, compare a predeclared set of block lengths such as 5, 20 and 60 bars using the summary API.
Show sample length, interval, seed, fifth-percentile return, drawdown, profit probability and ruin probability.
Explain skipped lengths and keep the primary estimate fixed.

Test alternating returns, independent returns and clustered losses.
Even blocks of alternating +1% and -1.05% correctly produce identical terminal returns over 200 bars.
Check fixed-seed repeatability and equality between chart and summary results.
The alternating-return comparison motivated including stationary sampling in this phase.
It also needs a mean block length.
Circular sampling remains the default and has a fixed reference result from before the change.

## 6. Recompute orders on synthetic markets and audit the evidence

Use `backtest-audit` for daily price-driven rolling strategies.
Freeze a single provider response with warmup and keep a reproducible fingerprint of the data, config, code and dependency lock.
Use the existing walk-forward implementation with one fixed configuration, flat fold boundaries and the chosen embargo.
Risk estimates require the existing walk-forward integrity checks, valid data, reconciled holdings and an unchanged simulation prefix when later prices change.
Report the minimum number of trades and warn when a holding period cannot fit a test fold.
The integrity check alone cannot establish statistical significance.

For each market path, keep the historical warmup and the first observation fixed.
Use the same sampled bar indices for every stock and the benchmark.
Reconstruct relative open, high, low and close prices and sample matching volume.
Run the rolling engine again for every path, including ranking, fills, sizing, reinvestment and costs.
Report path counts and reasons when assumptions prevent a valid replay.
Keep incomplete paths out of risk conclusions without silently discarding failed iterations.
Distinguish full-window scenario results from walk-forward outcomes.

**Acceptance tests**

- Recover the original prices and ledger when the identity sequence is supplied.
  Repeated and reordered blocks must preserve price gaps, intrabar ranges, volume and cross-asset alignment.
- Confirm the same seed reproduces outcomes and at least one synthetic path changes orders on a signal-dependent fixture.
- Prevent risk estimates for unresolved holdings, failed accounting, weak out-of-sample evidence and incomplete or unsupported data.
  Supply a reason for each skipped simulation.
- Alter price moves, candle shapes and volume after each observed session with a later bar.
  Check signals, filters and ranks at every cutoff, including dates when future data suppresses a signal or a frequent signal hides a rare one.
  Rerun orders, sales and equity at up to nine scheduled cutoffs plus sampled signal dates, up to 32 in total.
  Detect injected entry and exit signals that read 1, 3, 5, 10 or 20 bars into the future.
  Check decisions before fills and allow future limit fills to change.
- Preserve exact NSE price ties, flag one-step rounding corrections on input and reject larger range errors.
- Show the effective buy and sell participation caps, the gap policy and both current and trailing volume requirements.
- Check the console, strict JSON and responsive HTML using offline fixtures.
  Reports must distinguish observed results, stress assumptions, evidence gaps and trial counts.

## Release checks

Capture a baseline with [backtest_delta.py](../../scripts/backtest_delta.py) before implementation and compare its 48 cases after each engine change.
Require unchanged legacy trades and metrics, with separate fixtures for new policies.
Run focused tests per change, then lint, type checks and the full offline suite.
Inspect changed reports at desktop and mobile widths.
Start phase 6 after the earlier checks pass.
