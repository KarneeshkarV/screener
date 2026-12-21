# India backtest integrity

This change repairs measurement and execution defects found in the cash-equity swing and position review.
It does not establish a profitable strategy or validate leverage.
The default cash hurdle remains zero; use `--risk-free-rate` to declare the annual rate assumed for excess-return metrics.
This rate changes Sharpe, Sortino, PSR, and DSR, but does not credit interest to idle cash.

## Execution and ranking rules

- An entry at the open receives stop and target protection on its entry bar.
  A close entry does not use that day's earlier high or low.
  An intraday limit entry can trigger its protective stop, but cannot claim that the day's high happened after entry.
- An existing protective stop wins if the same daily bar also crosses a profit target.
  A stop raised after a partial sale starts on the next bar.
  This is a conservative daily-bar assumption; intraday sequencing is unknown.
  A bar that opens at or beyond a target fills that target at the open first, because the open precedes the rest of the bar.
  A stop raised by a partial sale at the open applies to the rest of that bar.
- Indian entries and partial sales use whole shares.
  An order that cannot buy one share after costs is skipped.
  A partial target that would sell less than one share does not raise the stop.
  Affordability trimming retains the conservative impact quoted for the larger order.
- Indian daily exit expressions use the completed bar and fill at the next available bar's open.
  Scheduled time exits and rank exits retain their existing execution rules.
  Other markets and intraday expression exits retain their prior timing.
- Exit volume, volatility, and estimated spread use the previous completed bars, including at forced closure.
- Composite percentile ranks and component z-scores exclude stocks outside dated membership before blending.
  Price history remains available for indicator warmup.
  The reference group is dated membership, not the later price or liquidity filter result.
  Sector score normalization uses the eligible candidate set.

## Metrics and research controls

`exposure` retains its serialized key but is displayed as average slot occupancy.
`avg_capital_exposure` and `max_capital_exposure` use holdings value divided by equity at each close.
They use the same valuation function as the equity curve and handle partial sales and idle cash.
They do not measure intraday peak exposure, and are not reconstructed for stitched walk-forward output.

`calendar_cagr` uses elapsed calendar years; `cagr` retains the existing bar-count convention.
`max_drawdown_duration_days` includes the current unrecovered drawdown.
`expected_shortfall_95` is the mean return at or below the fifth percentile, expressed as a signed return.

The optimizer exposes `--experiment-id`, `--trial-db`, and `--n-trials-effective`.
Reuse the family ID and database when comparing related research choices.
Research reports store the full-period descriptive grid under `<family>::descriptive`.
Each walk-forward training period uses `<family>::train:<start>:<end>`.
This preserves repeated searches within that period and prevents descriptive or later-period statistics from changing earlier training decisions.
The full-report effective-trial estimate applies to its descriptive grid; its walk-forward folds use their own nominal counts.
A manual outer research register and untouched final assessment remain necessary.

Walk-forward reports state calendar-day lengths and forced-flat fold boundaries.
Holding-period warnings account for the maximum weekdays in a fold; exchange holidays can reduce the sessions further.
An integrity PASS remains a minimum data check.
Factor reports add a Bartlett Newey-West mean t-statistic with horizon-based lag and a finite-sample correction.
The classical iid statistic remains available for comparison.
Factor reports still use a fixed universe and close-to-close labels.

## Trade-date prices and missing sessions

For daily Yahoo data, the backtester uses matching NSE EQ prices from `~/.screener/india_pit/bhav.parquet` when available.
It keeps the adjusted close series and converts the exchange open, high and low to the same scale.
The ratio `raw_close / close` converts adjusted prices to rupees per exchange share.
Divide ledger shares by this ratio on the fill date to check the whole-share count.
Use the ratio on the partial sale date, not the entry date.

A security that changed its NSE symbol takes the prints of its older symbols through `entity_map.csv` in the same directory.
A zero-volume Yahoo bar on a day when NSE traded repeats the previous close, so the whole bar, including its volume, comes from NSE.
This is the only case in which the exchange print changes the close.
Daily vendor bars on a day when NSE was closed are removed if they have no volume or fall on a weekend.
All of these repairs stop at the last session in the archive, so refresh it with `scripts/india_pit_bhavcopy.py` before you use later dates.
A run names the symbols that it prices from a fallback source (FMP or BSE) instead of the primary provider.

Without a matching exchange print, Indian Yahoo data uses the split events available before the fetched history is clipped to the test window.
The fallback can miss bonuses, demergers or events outside a cached history.
For reproducible comparisons, keep the exchange archive and provider cache with the run inputs.
Regenerate older `india_pit/prices` files to include the nominal close.
Option expiry uses the nominal close for intrinsic value when settlement and chain spot prices are absent.

Both equity engines count distinct market sessions, including benchmark sessions with no stock bars.
After three completed missing sessions, pending entries expire.
The default `--missing-quote-policy assume_delisted` closes holdings at the last mark less the configured delisting haircut.
A gap can be a suspension or a data error, not a confirmed delisting.
A later resumption does not cancel this assumption retroactively.
If the run ends earlier, terminal liquidation uses the last mark on the final simulation date, without a delisting haircut.
A zero-volume bar is an observation, not a fill opportunity.

With `--missing-quote-policy freeze`, missing prints retain the shares, slot and invested capital.
A reopening allows execution at observable prices.
The terminal rule also keeps holdings open if the last simulation bar is missing or has zero volume.
The ledger contains completed sales only.
The report lists any remaining shares, mark age, their last value, dividends, and equity if those shares recover nothing.
The mark is a valuation assumption.
Unresolved positions invalidate optimization scores and rolling equity bootstraps.
Walk-forward testing stops when a fold cannot close its holdings and reports insufficient evidence.

## Exit constraints

The optional [execution evidence](pit-market-data.md#execution-evidence) distinguishes payments from assumed delisting sales.
Any exit constraint enables frozen holdings and prevents stale terminal sales.
A dated sell restriction blocks all sales, including partial sales and terminal closes.
Without a dated observation, `--block-circuit-lock-sells` treats a flat Indian OHLC bar down at least 1.95% from the prior close as locked.
This stress scenario uses the whole bar.
It cannot establish actual price bands, queue position or tradable depth.
Zero volume always blocks a sale.
A bar identified as locked can trigger a stop at the observed limit even without a fill.
Other zero-volume prices cannot trigger or raise stops.
A scheduled exit still becomes pending.

With `--max-exit-volume-participation`, all sales of the position share one budget per bar.
The order budget uses the preceding volume window.
The realized sale also respects the same participation fraction of actual bar volume.
Both amounts convert to ledger units before the engine rounds down to whole nominal shares in India.
These constraints cannot establish queue depth or liquidity at a particular price.
An unavailable volume history gives zero capacity.
A triggered market exit remains pending through locked bars and executes at the next available open with configured costs.
Limit targets must touch again to sell unsold shares.
A remaining balance at the end makes the run ineligible for risk estimation.

## Fixed-data replay

Three previously reviewed configurations were rerun without downloads or parameter selection, from 2022-09-01 through 2026-09-01.
Each starts with INR 100,000 and ten slots, with compounding, the saved India delivery cost model, and five basis points of slippage per side.
Sharpe below uses a zero annual hurdle to permit comparison with the original results.
The price snapshot SHA-256 is `2874eec74a8c9e0e738448409ff27ec1b4e245e208b375fc8d6ddd63ddaa790e`.

| Previously reviewed case | Hold sessions | Old Sharpe | Corrected Sharpe | Old maximum drawdown | Corrected maximum drawdown |
| --- | ---: | ---: | ---: | ---: | ---: |
| Momentum 12-1 | 63 | 0.763 | 0.864 | -38.70% | -35.87% |
| Momentum and low volatility | 21 | 0.751 | 0.832 | -32.07% | -24.92% |
| EMA stack and low volatility | 21 | 0.997 | 0.791 | -15.05% | -15.10% |

All three ledgers contain whole shares and reconcile with final equity within INR 0.000001.
The lower EMA result shows why earlier strategy rankings need reassessment.
These changes combine share rounding, dated ranks, and execution fixes; the comparison does not isolate each effect.
This is previously inspected data with known coverage gaps, not an independent final test.
Full replay files are retained locally under `reports/india_integrity_fix_2026-09-13/`; the frozen provider dataset is not included in this PR.

## Status of all review findings

| Finding | Status after this change | Remaining requirement |
| --- | --- | --- |
| Entry-day stops skipped | Fixed in both engines | Intraday data for exact sequencing |
| Optimistic partial-target order | Fixed with conservative stop priority | Intraday data for alternative sequencing |
| Incomplete membership observations | Gap and stale-observation diagnostics added | Complete official membership history |
| Missing provider prices | Bounded warning added | Delisted, renamed, and missing price histories |
| Future members alter composite ranks | Fixed for dated membership and generic blends | Complete membership input |
| Fractional Indian shares | Fixed | Corporate-action share transformations still depend on adjusted-price mode |
| Zero-hurdle Sharpe and misleading exposure | Configurable hurdle and capital exposure added | Choose a justified historical hurdle before research selection |
| Frozen budgets hide account growth | Compounding was already the default and remains so | Use frozen budgets only for explicit comparisons |
| Incomplete and undated costs | Remains open | Broker DP fees, date-aware schedules, and measured slippage |
| Repeated search overfits the study | Trial controls exposed; train periods isolated | Outer research register and untouched final data |
| Unreliable publication dates | FMP period-end fallback removed; estimated India dates labeled | Actual announcements and original statement vintages |
| Nifty 50 price benchmark mismatch | Remains open | Verified Nifty 500 TRI and appropriate factor/passive benchmarks |
| Sector normalization mistaken for a risk cap | Eligible normalization fixed; no portfolio cap added | Dated sector/group classifications and portfolio limits |
| ATR sizing mistaken for an ATR stop | Remains an allocation rule | Define a separate stop policy and measure gap losses |
| Circuit limits and blocked exits | Dated restrictions, optional price stress and shared exit capacity | Measured tradability and queue position |
| Stale exit impact inputs | Fixed | Calibrate impact against actual orders |
| Same-close expression exits | Fixed for Indian daily runs | Other intervals require separate order-timing rules |
| Stale marks and assumed tail liquidation | Optional freezing and dated cash settlements | Actual suspension, delisting and recovery data |
| Misleading dollar-turnover label in India | CLI identifies market currency and INR | Calibrate order participation to intended capital |
| Adjusted prices used for execution | Daily NSE prices when available; Indian share sizing uses nominal prices | Full historical exchange and corporate-action coverage |
| Long holds in short walk-forward folds | Calendar and weekday-fit warnings added | Choose adequate windows or design continuous portfolio validation |
| Small minimum evidence gate | Reports explicitly label the integrity limitation | Predeclare statistical acceptance requirements |
| Overlapping factor-return statistics | HAC statistic added | Dated factor universe and executable return labels |
| Correlated strategy families | Remains a portfolio research task | Holding overlap, daily correlations, and joint-loss tests |
| Entry filters confused with ranking | Existing turnover fallback retained | Test gates and rank rules as separate research choices |
| Leverage absent | Outside this cash-equity model | Broker funding, haircuts, margin calls, and forced-sale model |

The remaining items above must not be treated as fixed by a warning or a passing test.
Existing saved research should be rerun before selecting a strategy or changing capital.
