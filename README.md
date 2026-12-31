## Screener

A Python CLI for screening, ranking, and backtesting US and Indian equities with technical, fundamental, relative-strength, unusual-volume, and operator-intent workflows.

Run commands through `uv`:

```bash
uv run screener --help
uv run screener screen -m india -n 30
```

The repo also has `just` shortcuts that use the local virtualenv:

```bash
just --list
just screen -m us -n 20 --csv
just backtest -m us --as-of 2026-03-20 --entry "close > 0" --tickers AAPL,MSFT
```

## Use as a library

Another codebase can install this straight from GitHub; there is no PyPI release.

```bash
uv add "screener @ git+https://github.com/KarneeshkarV/screener@main"
```

That installs both the `screener` console script and the importable package.
The supported import surface is `screener.api`, re-exported from `screener` itself.
Everything else under `screener.` is internal and may move in any commit.

```python
from screener import screen

outcome = screen(market="india", criteria="ema", limit=30)
print(outcome.total)   # total TradingView matches
print(outcome.df)      # result frame
```

By default an embedded call has no side effects: it returns the frame and writes neither a `~/.screener/history.db` row nor an HTML report.
Pass `persist=True` for the CLI's full behaviour.

```python
from screener import ScreenRequest, run_screen_workflow, list_criteria, list_markets

list_criteria()   # ['breakout', 'cheap_quality', 'dividend', 'ema', ...]
list_markets()    # ['india', 'us']

# Full control: build the request yourself.
outcome = run_screen_workflow(ScreenRequest(
    market="us", criteria_names=("ema", "breakout"), limit=50,
    order_by="setup_score", output_csv=True, detail=False,
    refresh=False, cache_ttl="15m", report_path=None,
))
```

`import screener` is lazy, so it pulls in neither pandas nor the scanner until you touch one of those names.

### Extras

The default install carries the screen path only.
Other workflows need their extra:

| Extra | Installs | Needed for |
|---|---|---|
| `report` | nothing (kept for compatibility) | HTML reports render with a vendored ECharts bundle and need only the core install |
| `prices` | yfinance, openscreener | every backtest, `garp`, `conviction` |
| `india` | jugaad-data | `unusual-volume`, `operator-scan` |
| `usage` | libsql-client | Turso history mirror and feature-usage tracking |
| `all` | all of the above | the pre-split behaviour |

```bash
uv add "screener[prices] @ git+https://github.com/KarneeshkarV/screener@main"
```

A missing extra raises an `ImportError` naming the one to install, rather than a bare `ModuleNotFoundError`.
Nothing degrades silently: a workflow either has its dependency or says which extra supplies it.

Two consequences worth knowing before you pick an install:

- **Using the CLI?** Install `screener[all]`.
  A bare `screener screen` writes an HTML report, so it needs `report`; only `screener screen --csv` runs on the core install.
- **Embedding `screen()`?** The core install is enough.
  The default `persist=False` renders no report, so it needs no extra.

Working on the repo itself still needs everything: `uv sync --all-extras --all-groups`.

## Commands

### `screen`

TradingView-based technical screener.

```bash
uv run screener screen -m us -c ema -n 50
uv run screener screen -m india -c ema -c breakout --detail
uv run screener screen -m us -c intraday_momentum --csv
```

Features:

- Markets: `us`, `india`.
- Composable `-c` criteria: `ema`, `breakout`, `ema_breakout`, `value`, `quality`, `cheap_quality`, `undervalued`, `dividend`, `momentum_value`, `intraday_momentum`, `intraday_breakout`, `near_52_high` (repeat `-c` to combine).
- `-c` also takes any `backtest-rolling --strategy` name that has an entry expression, such as `nse_momentum_score`. It then needs `--universe`, because a strategy has no TradingView filter. See [India research strategies](#india-research-strategies).
- Full workflows are their own top-level commands, not `-c` criteria: `garp`, `mark-minervini`, `rs-breakout`, `promoter-buys`, `unusual-volume`, `vol-breakout-live`, and `obv-trend-live`.
- Local `setup_score` ranking by default — each criterion has its own philosophy score (trend for `ema`, cheapness for `value`, yield quality for `dividend`, etc.); combined `-c` criteria average their scores.
- Optional CSV output with `--csv`.
- Optional fundamentals with `--detail`.
- TradingView cache controls with `--cache-ttl` and `--refresh`.
- Saves non-CSV runs to `~/.screener/history.db` and prints added/removed tickers versus the previous run.

### `history`

Lists the screen runs persisted to `~/.screener/history.db`, newest first, with the run id used by `backtest-historical --from-run`.

```bash
uv run screener history
uv run screener history -m india -c ema --limit 10
uv run screener history --csv
```

### `history-backup`

Mirrors the local screen-run history to Turso (or pulls remote runs missing locally with `--restore`). Reads `TURSO_DATABASE_URL`/`TURSO_AUTH_TOKEN`.

```bash
uv run screener history-backup
uv run screener history-backup --restore
just history-backup
```

### `conviction`

One composite 0-100 conviction card per ticker, fusing trend, breakout, volume, smart-money, fundamentals, and risk pillars. Point-in-time aware: pillars without dated data are skipped for stale `--as-of` dates and weights renormalize over survivors.

```bash
uv run screener conviction AAPL -m us
uv run screener conviction RELIANCE -m india --as-of 2026-06-30 --json
just conviction AAPL -m us
```

### `garp`

Finds GARP stocks using market-specific fundamental data.

```bash
uv run screener garp -m india -n 30
uv run screener garp -m us --universe-size 300 --workers 8 --csv
just garp -m india -n 30
```

### `promoter-buys`

Finds stocks where promoter or insider holdings increased.

```bash
uv run screener promoter-buys -m india --min-change 0.5
uv run screener promoter-buys -m us --min-yf-net-pct 0.01
just promoter-buys -m india --min-change 0.5
```

India mode uses screener.in promoter data with optional yfinance cross-checks. US mode uses yfinance insider transaction data.

### `institutional`

Shows FMP institutional (13F) ownership per US ticker, ranked by quarter-over-quarter change. Requires `FMP_API_KEY`.

```bash
uv run screener institutional --tickers AAPL,MSFT
just institutional --tickers AAPL,MSFT --csv
```

### `filings`

Reads US SEC filings via FMP. `filings list` shows recent filings (10-K/10-Q/8-K) with document links; `filings report` reads a filed 10-K/10-Q by section (case-insensitive `--section` substring match). Requires `FMP_API_KEY`.

```bash
uv run screener filings list AAPL --type 10-K --limit 5
uv run screener filings report AAPL --year 2024 --list-sections
uv run screener filings report AAPL --year 2024 --section "balance sheet"
just filings report AAPL --year 2024 --period Q3 --section revenue
```

`filings report` with no `--section` lists the available sections. Add `--json PATH` to dump the matched section JSON.

### `index-inclusion`

Event study of post-addition excess drift for S&P 500 additions versus SPY.

```bash
uv run screener index-inclusion --years 5
just index-inclusion --years 5 --csv
```

### `seasonality`

Monthly, turn-of-month, and day-of-week seasonality statistics for a ticker.

```bash
uv run screener seasonality AAPL --years 10
uv run screener seasonality RELIANCE -m india --csv
just seasonality AAPL
```

### `sector-rotation`

Compare curated India or US sector, industry, and theme baskets with Nifty 500 or the S&P 500.
Read business descriptions, drivers, risks, and sources offline with `--describe-groups`.
The offline HTML report includes business details, group search, parent and kind filters, benchmark charts, and member details.
Current selected stocks are research baskets, not historical index membership or trading signals.

```bash
uv run screener sector-rotation --list-groups
uv run screener sector-rotation --period 3m --report rotation.html
uv run screener sector-rotation --group cnc_machines --group shipbuilding --csv
uv run screener sector-rotation --group cnc_machines --describe-groups
uv run screener sector-rotation --market us --list-groups
uv run screener sector-rotation --market us --period 3m --report rotation-us.html
```

See [docs/sector-rotation.md](docs/sector-rotation.md) for catalogue sources, return rules, and data limits.

### `rs-breakout`

Screens for relative strength, SuperTrend, breakout, and volume setups.

```bash
uv run screener rs-breakout -m india -n 50
uv run screener rs-breakout -m us --tickers AAPL,MSFT,NVDA --no-output-files
uv run screener rs-breakout -m india --json rs.json --md rs.md
just rs-breakout -m india -n 50
```

### `unusual-volume`

Detects abnormal trading volume across a market or a ticker list.

```bash
uv run screener unusual-volume -m us --tickers AAPL,MSFT
just unusual-volume -m india
```

### `operator-scan`

NSE Operator Intent screener. It combines NSE Cash Bhavcopy delivery/VWAP data with F&O open interest changes, labels operator action, and writes a CSV.

```bash
uv run screener operator-scan
uv run screener operator-scan --date 2026-05-08 --only-actions --verbose
uv run screener operator-scan --universe fo --output operator.csv
just operator-scan --only-actions
```

Action labels include Long Build-up, Short Covering, Short Build-up, Long Unwinding, and High_Momentum_Watch.

## Backtesting

### `backtest-historical`

Runs a historical point-in-time backtest. This is wrapped by `just backtest`.

```bash
uv run screener backtest-historical -m us --as-of 2026-03-20 --entry "close > 0" --tickers AAPL,MSFT --hold 5 --top 2
just backtest -m india --as-of 2026-03-20 --entry "close > 0" --tickers RELIANCE,TCS --hold 5 --top 2
```

Use `--evaluation-end 2026-04-30` to compare runs through the same inclusive date.
For intraday comparisons, both dates accept UTC bar timestamps such as `2026-04-30T18:30`.
Use the last trading session for a holiday cutoff.
The final bar permits exits only.
Comparison mode skips stale stocks when the benchmark has a newer signal bar.
The comparison includes cash after the last exit and applies the same dates to the benchmark, empty selections and unfilled orders.
Without this option, a traded replay ends at the final exit.

Python callers can supply `run_backtest(cfg, fetcher, exchange_calendar=bar_index)` with a complete, sorted exchange schedule at the selected bar frequency.
Otherwise the comparison uses observed stock and benchmark timestamps.
Check the reported window and warnings because missing observations across all feeds can conceal holidays or data outages.
An incomplete benchmark or missing boundary can make a result ineligible for optimization.

### Screen → backtest replay (`--from-run`)

Every non-CSV `screen` run is persisted to `~/.screener/history.db`. `backtest-historical --from-run` replays one of those runs as a point-in-time backtest: the universe is the stored tickers, `--as-of` is the run date, `--entry` defaults to `close > 0` (buy what the screen picked), and `--top` defaults to the snapshot size.

```bash
uv run screener history                                            # find run ids
uv run screener backtest-historical --from-run 42 --hold 5         # replay run #42
uv run screener backtest-historical --from-run india:ema --run-age-days 7 --hold 5
```

The `MARKET:CRITERIA` form picks the most recent run at least `--run-age-days` calendar days old — useful in cron, where "replay last week's screen" needs no id lookup. All the usual backtest knobs (`--hold`, `--stop-loss`, `--slippage-bps`, `--report`, `--csv`, custom `--entry`/`--strategy`, …) still apply.

Caveats: only the top-N rows shown at screen time were persisted, so the replay covers what the screen displayed, not its full match set, and candidate ranking inside the backtest is by as-of dollar volume, not the screen's original rank.

#### Daily replay cron

`scripts/daily_screen_replay.sh` runs every registered screen criterion on every market (persisting each run), then replays each `market:criteria` pair's most recent run that is at least `REPLAY_AGE_DAYS` (default 7) old, writing logs and HTML tear-sheets to `~/.screener/replay-logs/`. Pairs without an old-enough run are skipped, so the first week after install only accumulates history. Finally it backs up the local `history.db` to Turso via `screener history-backup` (reading `TURSO_DATABASE_URL`/`TURSO_AUTH_TOKEN` from the repo's `.env`); a backup failure is logged but never aborts the run.

```cron
# m h dom mon dow  command
30 11 * * 1-5  /root/screneer_main/screener/scripts/daily_screen_replay.sh >> "$HOME/.screener/replay-logs/cron.log" 2>&1
```

Tunables via environment: `MARKETS` (default `us india`), `CRITERIA` (default: every registered criterion), `REPLAY_AGE_DAYS`, `HOLD` (default 5), `TOP_N` (default 50), `LOG_DIR`, `KEEP_DAYS` (log retention, default 30).

### `backtest-rolling`

Runs a rolling backtest across a date window.

```bash
uv run screener backtest-rolling -m us --years 2 --strategy rs_breakout --top 10
uv run screener backtest-rolling -m india --start 2024-01-01 --end 2026-05-08 --entry "close > sma(close, 20)" --exit false
just backtest-rolling -m us --years 2 --strategy rs_breakout --top 10
```

Supports position sizing slots, holding period, stop loss, take profit, trailing stop, slippage/commission, benchmark, liquidity filters, custom tickers, CSV ledger output, and optional dashboard output.

Three defaults are on and can be turned off:

- `--point-in-time` (`--no-point-in-time` to disable) gates candidates by the membership they held at each signal date instead of by today's index list. A named universe that carries no membership history hides its annual and risk metrics unless you pass `--no-point-in-time`. See [docs/universes.md](docs/universes.md).
- `--compounding` (`--no-compounding` to disable) grows each equal slot with realized equity so profits go back to work.
  Off freezes the slot at `initial_capital / top` and leaves gains as idle cash.
  It also sets the equity the risk rules size against; it has no effect under `--sizing reinvested_equal_slot`.
- `--compare-reinvestment` (`--no-compare-reinvestment` to disable) replays the same signal panel under the other equal-slot sizing rule and prints both side by side. The default result is unchanged; the second simulation roughly doubles the run time.

### India research strategies

`nse_momentum_score`, `calm_momentum` and `ath_atr_trail` hold the entry, ranking and stop rules.
The slot count, review schedule and position size are run options, so pass them as shown.

```bash
# 30 best by a momentum score in the style of the Nifty200 Momentum 30 index, kept while in the top 60, reviewed every 21 sessions.
uv run screener backtest-rolling -m india --universe india_turnover500_pit --universe-config universes.yaml \
  --strategy nse_momentum_score --top 30 --rank-exit 21 --rank-universe-size 60 --hold 5000 \
  --sizing reinvested_equal_slot --cost-model india --slippage-bps 10 --initial-capital 10000000

# Calmer half by three-year volatility, then the 75 best by 12-1 momentum, reviewed every 63 sessions.
uv run screener backtest-rolling -m india --universe india_turnover750_pit --universe-config universes.yaml \
  --strategy calm_momentum --top 75 --rank-exit 63 --rank-universe-size 75 --hold 5000 \
  --sizing reinvested_equal_slot --cost-model india --slippage-bps 10 --initial-capital 10000000

# All-time-high close with a ratcheting ATR stop, sized 0.30 / annual volatility / 200.
uv run screener backtest-rolling -m india --universe india_turnover500_pit --universe-config universes.yaml \
  --strategy ath_atr_trail --top 200 --hold 5000 \
  --sizing inverse_vol --sizing-vol-window 42 --sizing-risk-pct 0.0000944911 \
  --cost-model india --slippage-bps 10 --initial-capital 10000000
```

To list today's picks, screen the same universe.
The rows keep the strategy's own rank, so the first `-n` rows are the names that an empty book would buy.

```bash
uv run screener screen -m india -c nse_momentum_score --universe india_turnover500_pit --universe-config universes.yaml -n 30
uv run screener screen -m india -c calm_momentum --universe india_turnover750_pit --universe-config universes.yaml -n 75
uv run screener screen -m india -c ath_atr_trail --universe india_turnover500_pit --universe-config universes.yaml -n 200
```

`ath_atr_trail` lists the names that may be entered today, highest turnover first, with the stop of each.
A snapshot universe uses the newest membership in its file, so refresh the file before you act on a screen.

`--rank-exit N` sells, at the close of every Nth session, each holding that was outside the top `--rank-universe-size` on the session before.
Free slots are filled at the next open from that day's ranking, also between two reviews.
Holdings that stay are not reset to equal weight.

The India defaults still apply: a price of at least ₹10 and an average turnover of at least ₹100,000 a day.
The research had neither, so add `--min-price 0 --min-avg-dollar-volume 0`, and set `--start` and `--end`, to compare with it.

`nse_momentum_score` divides the 12-1 and 6-1 returns by one-year volatility and adds their z-scores, each limited to three.
Only members of the universe on that day enter the z-scores.
It is not a copy of the index, which has its own review dates and weights.

`calm_momentum_dividend` also averages the momentum rank with the rank of the trailing dividend yield.
It needs bars with a `dividend` column (Yahoo).
Zero means that no dividend was paid.
A missing value or column, or a payment without earlier turnover to scale it, means that the dividend is unknown.
Such a name is not ranked for a year after that bar.
The Yahoo loader stores a missing dividend as zero, so these rules cannot find a payment that Yahoo left out.

In `ath_atr_trail`, "all-time" means since the first loaded bar, at most about ten years before the window.
Its first run downloads that history for every name, and later runs read it from the price cache.
Names listed for less than ten years are checked again for older bars, by default at most once a week.
The strategy buys an all-time-high close only if that day's stop level is the highest of the current run.
This gives each position the stop of its own signal day, but it skips highs on which volatility has just grown.
`inverse_vol` sizing needs 43 bars, so it skips signals on bars 39 to 42 of a new listing.

### Missing quotes

Historical, rolling and optimization commands accept `--missing-quote-policy freeze`.
This keeps capital invested through gaps and excludes unresolved holdings from the sale ledger.
Open shares at the cutoff appear in the report with last-mark and zero-recovery values.
Unresolved lots are excluded from closed-position statistics and risk metrics are unavailable.
Incomplete CSVs carry an `unresolved_holdings` column and cannot be used with `optimize validate`.
The default `assume_delisted` preserves the three-session liquidation assumption.
See [missing sessions](docs/india-backtest-integrity.md#trade-date-prices-and-missing-sessions) for the accounting rules.

### Exit constraints

Historical, rolling and optimization commands support three optional controls.
Each one enables frozen holdings during quote gaps.

- `--execution-evidence DIR` reads [dated listings, settlements and sell restrictions](docs/pit-market-data.md#execution-evidence).
  Only a confirmed cash settlement releases a delisted holding.
- `--block-circuit-lock-sells` adds an Indian lower-circuit stress test based on flat down bars.
  Observed full-session restrictions override this price proxy for fills.
- `--max-exit-volume-participation 0.10` limits sales to 10% of the lower of trailing average volume and actual bar volume.
  Unsold shares stay in the portfolio, including at the cutoff.

See [exit constraints](docs/india-backtest-integrity.md#exit-constraints) for the order and fill rules.

### `backtest-monte-carlo`

Runs the same rolling simulation as `backtest-rolling`, then block-bootstraps the resulting equity curve to show what a typical and a bad run of the same strategy look like.

```bash
uv run screener backtest-monte-carlo -m us --years 2 --strategy rs_breakout --top 10
uv run screener backtest-monte-carlo -m us --years 2 --strategy rs_breakout --iterations 10000 --block 40 --json mc.json
```

It accepts every flag that defines a `backtest-rolling` run (window, universe, signals, costs, sizing, `--interval`), plus:

- `--iterations` (default 5000) synthetic equity paths.
- `--block` (default 20) sets the primary length in bars.
  A length of 1 samples returns independently.
- `--bootstrap-method circular` uses fixed blocks that can wrap from the last return to the first.
  The optional `stationary` method starts a new block with probability `1 / block` after each draw.
  Its block length is a mean and it also wraps.
- `--sensitivity-blocks 5,20,60` compares the same method and seed across these lengths by default.
  Use `none` to skip this extra work.
  A length at least as large as the return sample is skipped with a reason.
- `--seed` (default 42) so a run is reproducible, and `--ruin-threshold` (default 0.5, in `(0, 1]`) for the fraction of starting capital that counts as ruin.
- `--paths` (default 1000) controls the number of individual paths retained for the fan chart.
  Use `0` to keep the bands and realized curve alone.
- `--json` to write the raw result next to the usual HTML tear-sheet.

The `MC ...` rows join the realized run's metrics in both the terminal table and the tear-sheet: median/p05/p95 return, the drawdown percentiles, the probability of ending in profit, and the risk of ruin.

Monte Carlo JSON schema version 2 includes `status`, `reason`, `requested_iterations` and `completed_iterations`.
The original `iterations` field is the requested count.
A skipped simulation reports zero completed iterations and null estimates, including in the research report summary.
A completed simulation can measure zero risk in the sampled paths.
Use `report_payload()` for this distinction in Python.
The raw numeric fields on empty result objects remain zero for compatibility.

The tear-sheet also gets a **Monte Carlo** tab that `backtest-rolling` does not have.
It shows the fan of simulated equity paths with p05/median/p95 bands and the realized run drawn over them, the terminal-return and max-drawdown distributions with the realized value marked on each, an outcome-percentile table (p01 to p99), and a run summary (iterations, bars, block, seed, probability of profit, risk of ruin and the threshold that defines it).

The rolling command resamples realized equity returns, including overlapping positions, fees and sizing.
The JSON source is `rolling_equity`.
Use `optimize research-report --mc-method stationary --mc-sensitivity-blocks 5,20,60` to apply the same comparison to eligible walk-forward out-of-sample equity.
Its source is `walk_forward_oos_equity` when the evidence checks pass.
Only the selected primary block affects the verdict.
A skipped primary run cannot be replaced by a shorter block in the comparison.
The `optimize validate` command uses the separate `trade_ledger` position bootstrap.

Sensitivity reports show the fifth percentiles of terminal return and maximum drawdown, profit probability and ruin probability.
For a synthetic series of 200 alternating +1% and -1.05% returns, each fixed 20-bar block includes ten of each return.
Every path therefore compounds to the same terminal value.
Other lengths can change the simulated distribution.
Predeclare the primary settings and use this comparison to assess dependence on them.
These scenarios cannot establish future profitability.

### `backtest-audit`

Audit one fixed daily strategy with a single snapshot of prices and warmup bars.
Use the same rolling window, universe, signal, sizing and execution options as `backtest-rolling`.

```bash
uv run screener backtest-audit -m us --tickers AAPL,MSFT --benchmark SPY \
  --start 2024-01-02 --end 2024-12-31 --entry 'close > sma(close, 20)' --hold 10 \
  --market-paths 100 --block 20 --seed 42 --json audit.json --report audit.html
```

The report checks price coverage and reconciles terminal equity with the ledger.
For every observed stock session except the last, the audit changes later price moves, candle shapes and volume.
It checks that entry signals, exit signals, filters and ranks through that session stay the same, even when no stock signalled.
It also reruns orders, fills and equity on up to nine evenly spaced dates plus sampled signal dates, up to 32 dates in total.
The report lists signal checks in `future_signal_cutoffs` and portfolio checks in `future_execution_cutoffs`.
JSON retains `future_price_cutoffs` as an alias for the portfolio checks.
The audit prepares the full signal panel once per cutoff.
With linear-time indicators, doubling the session count can quadruple the time for these checks.
In a single-threaded check, a five-stock SMA audit with 255 sessions and two replay paths took about 15 seconds with all 254 signal checks and 6 seconds with 32 sampled checks.
These times include 32 portfolio checks in both runs.
The probe keeps bar dates fixed, so it cannot detect leaks based only on the presence of future bars.
This can detect some future data leaks.
It cannot prove that the input data was available at each decision.
The NSE adjustment preserves exact ties between an exchange print and the close.
The audit restores the bound and logs a warning if a high is one floating-point step below the open or close, or a low is one step above either price.
Larger violations, other invalid bars and signal errors stop the audit before replay.
Each stress run starts from the observed settings.
The four scenarios add 10 basis points of slippage per side, double capital, cap entry and exit participation at 5%, or freeze holdings during quote gaps.
The participation scenario keeps stricter existing caps and freezes holdings during quote gaps.
Sales require positive volume on the current bar and a positive trailing average volume.
Compare it with the freeze scenario to see how much of the difference may come from missing quotes.
Use `--stress-bps`, `--capital-multiple` and `--stress-participation` to change the assumptions.

**Walk-forward evidence** uses one fixed configuration and a temporary trial register.
The defaults are 126 training days, 42 test days and no embargo, in calendar days.
Each fold starts flat.
The walk-forward check verifies data integrity.
The default minimum is one completed position per training fold and one across the combined test folds, with at least two test returns.
Use `--min-trades` to raise the position requirement.
Meeting this minimum cannot establish statistical significance.
Prior strategy selection can still bias results.
Use `--effective-trials` to disclose the number of prior searches for a separate deflated Sharpe estimate.
This assumes a standard deviation of 0.5 for annual Sharpe across trials.

**Market replay** keeps the warmup and first bar fixed.
Each draw samples the same dates for every stock and the benchmark, including overnight gaps, intraday ranges and corresponding volume.
The engine rebuilds prices relative to the preceding close and reruns signals, ranks, orders, costs and sizing.
Membership remains on the original calendar.
Share volume follows each sampled bar, while dollar turnover changes with the rebuilt price.
The default runs 100 complete rolling simulations in sequence with circular blocks.
Use `--bootstrap-method stationary` for variable lengths.
Reported frequencies describe full-window scenarios and are separate from the walk-forward test results.

Replay requires a complete common calendar, reconciled holdings and passing walk-forward integrity checks.
Use observed sessions for weekday endpoints, including near holidays.
Missing prices, split transitions and dated sell restrictions on sampled symbols can prevent replay.
Zero-volume stock bars require frozen holdings.
The audit supports price-driven strategies only.
It cannot resample external signals, fundamentals, earnings or sectors.

The JSON and HTML explain skipped estimates.
If one path fails, the audit stops and withholds the estimates for the whole sample.
A `review` status means that all paths completed and assumptions still need review.
`insufficient_data` indicates missing evidence, while `unsupported` identifies an execution or corporate action that cannot be resampled.
A `failed` check or incomplete simulation returns exit code 1 after writing the requested reports.
Use the input, code and configuration fingerprints to compare runs.

### Position sizing (`--sizing`)

Both backtest commands accept rule-based per-entry position sizing.
The default `equal_slot` spends `realized_equity / top` per entry (`--compounding` on).
Pass `--no-compounding` to freeze the slot at `initial_capital / top` for the whole run; that is the legacy behaviour, and it leaves realized gains as idle cash.
Every other rule sizes down from the current slot budget (never above it, never beyond available cash).
Their "equity" below is realized equity (cash plus the cost basis of open positions) under the default, and day-one `initial_capital` under `--no-compounding`, so that flag re-bases these four rules as well as the equal slot:

- `fixed_fraction` - `--sizing-position-pct` of equity per position (default 0.1).
- `fixed_risk` - risk `--sizing-risk-pct` of equity per trade (default 0.01); requires `--stop-loss`.
- `atr_risk` - risk budget divided by `--sizing-atr-multiple` × ATR(`--sizing-atr-window`) per share.
- `inverse_vol` - targets `--sizing-risk-pct` daily volatility using a `--sizing-vol-window` return lookback.

`reinvested_equal_slot` is the exception: it always sizes from marked-to-market equity and ignores `--compounding` entirely, which the run header reports as `compounding=n/a`.

ATR/volatility lookbacks read only up to the signal bar (no lookahead) and fall back to the slot budget during warmup.

```bash
uv run screener backtest-rolling -m us --years 2 --strategy rs_breakout --top 10 --sizing atr_risk --sizing-risk-pct 0.01
uv run screener backtest-historical -m us --as-of 2026-03-20 --tickers AAPL,MSFT --entry "close > 0" --sizing fixed_risk --stop-loss 0.08
```

### Intraday intervals

Both backtest commands accept `--interval` (default `1d`; also `1h`, `30m`, `15m`, `5m`, `1m`). All bar-count parameters (`--hold`, lookbacks in entry/exit expressions) are interpreted in bars of the chosen interval, trades carry full timestamps, and metrics annualize by bars-per-year for the interval.

```bash
uv run screener backtest-rolling -m us --tickers AAPL,MSFT --start 2026-06-22 --end 2026-07-02 --interval 15m --entry "close > sma(close,5)" --hold 4
```

Notes:

- yfinance caps intraday history (1m ≈ last 30 days, 5m–30m ≈ 60 days, 1h ≈ 730 days); requests past the cap log a warning and return what is available.
- With `FMP_API_KEY` set, FMP serves intraday bars (raw, unadjusted) via `historical-chart` — both as the automatic fallback and with `SCREENER_PRICE_PROVIDER=fmp`.
- Intraday timestamps are canonical naive UTC across providers; intraday bars are cached under interval-namespaced keys so daily caches are never polluted.
- Long-warmup strategies (e.g. anything needing SMA200) usually cannot fill their lookback inside the capped intraday windows.

### Frozen replay (`scripts/frozen_backtest.py`)

Copies the cached inputs of a backtest, records a hash of every file, and replays a run against them with no network.
A replay runs twice and fails if the two trade ledgers differ, if an input changed, or if `--end` is after the holdout date.
Use it to compare two versions of the code on the same data.

```bash
uv run python scripts/frozen_backtest.py freeze ~/tmp/snapshot --holdout-after 2026-12-18
uv run python scripts/frozen_backtest.py replay ~/tmp/snapshot --name before -- \
  backtest-rolling -m us --universe sp500 --strategy momentum_12_1 --start 2021-12-20 --end 2026-12-18
```

### Backtest delta harness (`scripts/backtest_delta.py`)

Fully offline, deterministic matrix that pins backtest numbers across engines, cost models, sizing rules, and intervals.
Use it as a baseline before refactors that deliberately change fills, costs, force-close windows, or indicator seeding.
Unlike `just backtest-smoke-us`, it never hits the network and does not depend on cache state.

```bash
uv run python scripts/backtest_delta.py --out /tmp/baseline.json
uv run python scripts/backtest_delta.py --compare /tmp/baseline.json
```

`--out` writes sorted JSON (metrics + full trade ledgers per cell).
`--compare` reruns the matrix, prints a per-cell diff, and exits non-zero if anything moved.
Bar factories and the price-fetcher stub live inside the script so a later `tests/` refactor cannot silently move the baseline.

### `backtest-lab`

Launches a local browser UI for comparing rolling backtest strategies.

```bash
uv run screener backtest-lab
uv run screener backtest-lab --host 127.0.0.1 --port 8766
just backtest-lab
```

### `factor-tearsheet`

Computes factor IC and quantile tearsheet for a named strategy (or a `combo:name=w,...` weighting) that emits `rank_score`.
Exploratory diagnostics: static universe list and close-to-close forward returns, not a rolling executable portfolio tearsheet.
IC reports classical iid `t_stat` and Newey-West `t_stat_hac` with lag `horizon - 1`.

```bash
uv run screener factor-tearsheet -m us --strategy momentum_12_1 --years 3
just factor-tearsheet -m india --strategy momentum_12_1 --universe nifty50
# dual-momentum: 12-1 winners that are also above SMA200
uv run screener backtest-rolling -m us --years 3 --strategy momentum_12_1_trend --top 10
# risk-adjusted: rank by mom_12_1 / vol_252 (volatility-scaled winners)
uv run screener backtest-rolling -m us --years 3 --strategy momentum_12_1_riskadj --top 10
```

### `earnings-backtest`

Backtests sentiment-scored earnings entries: buy one or two sessions before a
report (E-1/E-2), exit at E. Wrapped by `just earnings-backtest`.

```bash
uv run screener earnings-backtest -m us --years 3 --strategy combined_score --days-before 1
just earnings-backtest -m india --years 2 --csv > trades.csv
```

### `earnings-pead`

Backtests post-earnings-announcement drift (PEAD): enter at the next open after
a report whose EPS surprise is at least `--min-surprise` (default 5%). Wrapped
by `just earnings-pead`.

Two exit modes via `--exit-mode` (default `fixed`):

- `fixed` — exit at the close `--hold-days` sessions after entry (default 40).
- `dynamic` — stay in the position until a later report fails the surprise
  criterion (exit at the next open, `exit_reason=criteria_failed`) or the price
  history ends (`exit_reason=end_of_data`). `--hold-days` is ignored and the
  CSV ledger gains a trailing `exit_reason` column.

```bash
uv run screener earnings-pead -m us --years 3 --min-surprise 5
uv run screener earnings-pead -m india --years 2 --exit-mode dynamic --csv > pead.csv
just earnings-pead -m us --exit-mode dynamic
```

India surprise data comes from FMP's historical earnings calendar (requires
`FMP_API_KEY`): real NSE announcement dates are preferred and enriched with
FMP's EPS surprise, and quarters NSE lacks fall back to FMP's own
point-in-time dates. The default India earnings path used by
`earnings-backtest` is unchanged.

### Standalone Pine Runner

The standalone Pine strategy runner is not a `uv run screener` subcommand; it is a separate script wrapped by `just pine`.

```bash
just pine --market us --years 3 --limit 50
just pine-india --years 2
uv run python -m screener.research.pine_runner --market us --years 3 --limit 50
```

## Optimization

Shared research-control options on `grid`, `walk-forward`, and `research-report`:

- `--experiment-id` — explicit research-family id for the trial register.
  Reuse it across repeated searches so rejected trials share one history.
- `--trial-db` — SQLite trial-register path.
- `--n-trials-effective` — optional correlated-trial count for Deflated Sharpe (int >= 1).

Default compatibility is unchanged when these flags are omitted.
Train/test/step lengths are calendar days, not sessions.
Each walk-forward fold force-closes flat at the test boundary.
Evidence integrity PASS is a minimum data check, not validated alpha.
Walk-forward records train-fold searches only; test-fold scores are not written into DSR context.
`research-report` also registers its descriptive full-period grid under the same experiment id, and fold DSR counts those rows too.

### `optimize grid`

Runs exhaustive grid search over backtest parameter ranges.

```bash
uv run screener optimize grid -m us --years 2 --strategy rs_breakout --stop-loss 0.05,0.08 --take-profit 0.1,0.15 --hold 5,10
just optimize grid -m us --years 2 --strategy rs_breakout --stop-loss 0.05,0.08 --take-profit 0.1,0.15 --hold 5,10
uv run screener optimize grid -m us --years 2 --strategy rs_breakout --hold 5,10 --experiment-id mom-family --trial-db /tmp/trials.db
```

### `optimize walk-forward`

Runs rolling train/test walk-forward optimization.
`--train-days`, `--test-days`, and `--step-days` are calendar days.
Long `hold` values that cannot fit in the calendar test window emit an explicit warning.

```bash
uv run screener optimize walk-forward -m india --years 3 --strategy rs_breakout --train-days 252 --test-days 63
just optimize walk-forward -m india --years 3 --strategy rs_breakout --train-days 252 --test-days 63
```

### `optimize validate`

Runs Monte Carlo stress testing on an existing trade ledger.

```bash
uv run screener optimize validate --trades trades.csv --iterations 5000 --json validation.json
just optimize validate --trades trades.csv --iterations 5000 --json validation.json
```

### `optimize research-report`

One-command research pipeline: grid search → walk-forward → Monte Carlo, reusing a single price fetcher across stages.
Writes `<out>.json` and `<out>.html` plus a stdout summary.
With `--universe`, `--point-in-time` is on by default, matching `backtest-rolling`.
It fails when no membership history is available; pass `--no-point-in-time` to accept today's list, which the report then labels survivorship-biased.

```bash
uv run screener optimize research-report -m us --years 1 --strategy rs_breakout --top 10
just research-report -m us --years 1 --strategy rs_breakout
```

## Utility Commands

### `usage-report`

Shows successful feature usage counts from Turso.

```bash
uv run screener usage-report
just usage-report
```

### `cache`

Inspects and prunes the screener's on-disk caches under `~/.screener/`.

```bash
uv run screener cache status
uv run screener cache clean --older-than 30
just cache status
```

## Config File

The CLI can load YAML or JSON defaults with `--config`. The repo includes an example at `screener.yaml`.

```bash
uv run screener --config screener.yaml screen
uv run screener --config screener.yaml backtest-historical
uv run screener --config screener.yaml optimize grid
```

Config files must contain a top-level mapping. Top-level keys are global options and command names. For nested Click command groups, such as `optimize`, put the subcommand under the group name.

```yaml
log_level: INFO
log_json: false

screen:
  market: india
  criteria_names:
    - ema
    - breakout
  limit: 30
  order_by: setup_score
  cache_ttl: 15m

backtest-historical:
  market: us
  as_of: "2026-03-20"
  tickers: AAPL,MSFT,NVDA
  entry_expr: close > sma(close, 20)
  exit_expr: "false"
  hold: 5
  top: 2

unusual-volume:
  market: india
  strength_floor: high
  limit: 50
  buildup_enabled: true

optimize:
  grid:
    market: us
    years: 1
    strategy_name: rs_breakout
    hold: 5,10,20
    top: 10
    metric: sharpe
```

Use Click parameter names in config, not always the visible flag name. Most are the flag converted to snake case, for example `--cache-ttl` becomes `cache_ttl`. Some commands use custom internal names:

- `--criteria` -> `criteria_names`
- `--sort` -> `order_by`
- `--entry` -> `entry_expr`
- `--exit` -> `exit_expr`
- `--strategy` -> `strategy_name`
- `--csv` -> `output_csv`
- `--strength` -> `strength_floor`
- `--buildup/--no-buildup` -> `buildup_enabled`
- `--json` -> `json_path`
- `--md` -> `md_path`

Explicit CLI flags override values from the config file.

### Global Options

Every `uv run screener ...` command accepts these top-level options before the subcommand:

```bash
uv run screener --config config.yaml screen -m india
uv run screener --log-level DEBUG screen -m us
uv run screener --log-json screen -m us --csv
```

## Just Shortcuts

Current `justfile` recipes:

```bash
just
just help
just help-<command>          # per-command help: screen, backtest, backtest-rolling,
                             # cache, conviction, earnings-backtest,
                             # earnings-pead, factor-tearsheet, filings, garp, history,
                             # history-backup, index-inclusion, institutional,
                             # operator-scan, optimize, pine, promoter-buys,
                             # research-report, rs-breakout, seasonality,
                             # unusual-volume
just screen ...
just screen-us ...
just screen-india ...
just backtest ...
just backtest-rolling ...
just backtest-smoke-us
just backtest-smoke-india
just cache ...
just conviction ...
just earnings-backtest ...
just earnings-pead ...
just factor-tearsheet ...
just history ...
just history-backup ...
just index-inclusion ...
just institutional ...
just pine ...
just pine-us ...
just pine-india ...
just research-report ...
just seasonality ...
just unusual-volume ...
just garp ...
just promoter-buys ...
just rs-breakout ...
just operator-scan ...
just optimize ...
just usage-report
just compile
just test ...
just lint
just format-check
just typecheck
just ci
```

All current top-level `uv run screener` commands are wrapped by `just`.

## Price Data Provider

The default price provider is `yfinance` with Financial Modeling Prep fallback when `FMP_API_KEY` is available. Set this environment variable before running a command:

```bash
export FMP_API_KEY="your_fmp_api_key"
```

Then run the project through `uv`, for example:

```bash
uv run screener backtest-historical --tickers AAPL,MSFT --entry "close > sma(close, 20)"
```

FMP responses are cached under `~/.screener/fmp_prices`. Use a command's existing `--refresh` option where available to bypass cached price data.

To force one provider instead of fallback mode, set `SCREENER_PRICE_PROVIDER` to `yfinance` or `fmp`.

