# Backtest accuracy plan

Proposed against `47f3191` after one independent Opus 5.5 source review.
The probes used offline synthetic data.
They demonstrate how assumptions affect results, without estimating how often these cases occur in live markets.
All six phases have shipped, and git history holds the phase details.

## Decisions

- Keep existing replay defaults so old reports can be reproduced.
- Give historical comparisons an explicit end date independent of the trades.
- Offer a policy that holds capital during quote gaps and makes unresolved positions visible.
- Distinguish skipped simulations from measured zero risk before adding simulation methods.
- Use the existing walk-forward evidence checks, embargo, trial tracking and future-data tests.
