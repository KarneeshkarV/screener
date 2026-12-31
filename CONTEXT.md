# Domain glossary

The vocabulary this codebase actually uses, recovered from the code.
Terms here are the names to use in commit messages, docstrings, and design discussion.

Where a word currently means more than one thing, that is recorded as a collision rather than hidden.
Collisions are defects in the shared language, and each one is a candidate for renaming.

## Core terms

**run**
One execution of a simulation over one config.
`_RunCaches` is per-run memoisation; `PreparedRollingBacktest` is the reusable half of a run, guarded by a config fingerprint.

**slot**
A capital compartment, not a position.
Under compounding (the default) the per-slot ceiling is `realized_equity / slot_count`.
`--no-compounding` freezes it at `initial_capital / slot_count` for the life of the run, and realized gains above that stay as idle cash.
Slot state is keyed by an integer `slot_id`.

**realized equity**
Cash plus the *cost basis* of open positions, which equals `initial_capital` plus realized P&L net of fees.
It needs no current prices, so it can be read inside the fill path where marks are not available for every open ticker.
Distinct from **marked equity** (`Portfolio.marked_equity`), which values open positions at their current close and is what the equity curve and `reinvested_equal_slot` use.

**risk-free rate (hurdle)**
Annual excess-return hurdle on `BacktestConfig.risk_free_rate` (default `0.0`).
Used by Sharpe, Sortino, PSR, and DSR.
It is not cash interest credited to idle balances.

**slot occupancy**
The metric serialized as `exposure`: mean open positions / slot count.
It is not capital invested.
Marked capital exposure is holdings value divided by equity at each daily close, from `build_portfolio_curve`.
`avg_capital_exposure` and `max_capital_exposure` summarize that series; intraday peak usage is not measured.

**calendar CAGR**
Compound annual growth using wall-clock years between the first and last equity stamp.
Distinct from bar-count `cagr`, which annualizes over `periods_per_year` (252 for daily).

**candidate**
A ticker whose entry signal fired and which passed the entry filters on a given day.
Produced per day by the rolling engine's candidate matrices.

**criterion**
A name passed to `screen --criteria`.
Three of them - `breakout`, `mark_minervini`, `momentum_12_1` - are aliases onto the strategy of the same name, so the screen judges them with that strategy's bar rule.
The rest are TradingView filter sets, judged by the vendor.
`--criteria` also takes the name of any other expression strategy, which is not a criterion: it has no vendor filters and needs `--universe`.

**profile**
`StrategyProfile`: the eligibility gates a strategy declares next to its rule, mirroring `SignalPanelInputs` field for field so a gate cannot be omitted.
Screen and backtest both load it, which is what makes the two paths agree.

**prefilter**
`StrategyProfile.tv_prefilter`: a declaration only, naming a criterion whose TradingView filters could cut the field before bars are downloaded.
The default screen path does not apply it; the default field is unfiltered.
It is an optimisation, not a gate.
It may only remove names the bar rule would have removed anyway, which `tests/correctness/test_screen_backtest_reconciliation.py` pins against calendar-anchored vendor columns.
Two of the three aliases therefore front something other than the criterion of their own name: `breakout` fronts the volume leg alone, and `momentum_12_1` declares none at all.
`--universe` is the exact path and applies none.

**role**
`active` or `reserve`.
Actives fill slots at `as_of`; reserves wait in a queue sized `top * reserve_multiple`.
Only the historical engine uses reserves; the rolling engine emits `active` unconditionally.

**universe**
The tradeable name set for a run.
Kinds: static (`--tickers`, `--universe-file`), named index (`--universe sp500`), point-in-time snapshot (membership windows with effective dates), and dynamic (top-N by lagged average dollar volume, rebalanced on a schedule).

**regime**
Benchmark trend classification used to gate entries.
Only the rolling engine gates on it.

**blackout**
Suppression of entries within N days of a known earnings date.

**pyramiding**
Concurrent lots on one ticker, keyed by `(ticker, open_seq)`.

**sleeve / tier**
Partial-exit vocabulary.
A partial exit sells a fraction at a target and the remainder is the remaining sleeve.

**fill**
The executed price, as distinct from the signal price.
`gap_fills` means an adverse open past the trigger is honoured rather than assumed away.

**minimum listing age**
How many bars a name needs before it can be a candidate: more than the strategy's `required_lookback`.

**loaded history**
The bars fetched before the first day of the window.
`required_lookback` sets it, unless the strategy declares `history_bars` and that reaches further back.
`history_bars` never changes the minimum listing age.

**rank_score**
A cross-sectional factor score written into bars by a strategy's `prepare_bars`.
Its presence flips candidate ranking from dollar volume to factor order.

**master calendar**
The sorted union of all tickers' bar timestamps in the window.
It is the equity curve's index.

## Symbol vocabularies

Four symbol spellings coexist and are not interchangeable.

- TradingView: `NSE:RELIANCE`, `M_M`. The canonical key a name is addressed by, including in the bar cache. It is not where the bars come from.
- yfinance: `RELIANCE.NS`, `M&M.NS`. Keys the price panel.
- NSE bhavcopy: `M&M`.
- FMP: `RELIANCE.NS` for India, bare symbol for US.

`tv_to_yf` and `tv_to_nse` translate three of them.

## Known collisions

These words currently mean more than one thing.
Prefer the qualified name in new code.

**panel** means three things.
1. `price_panel`: a dict of yfinance symbol to OHLCV frame.
2. `PanelBars`: column-per-ticker wide frames sharing one index, used by the expression evaluator.
3. An on-disk accumulating snapshot parquet.

**run** means two things.
A backtest execution, and a persisted screen result row addressed by `run_id` and replayable via `--from-run`.

**trade** has one neutral lifecycle base in `screener.ledger.Trade`.
`EquityLedgerTrade`, `ResearchTrade`, and `ExecutedEventTrade` extend it with their accounting, research, and event fields.
The extensions keep their distinct persisted schemas and return units.

**ExitReason** is one neutral literal set in `screener.ledger`.
It preserves every existing equity serialized value.
`rank` marks a rolling-engine position closed because it left the top `rank_universe_size` of the prior completed bar's candidate ranking (`--rank-exit`).

**tearsheet** means two things with zero shared code.
An HTML equity and trade report for a backtest result, and the factor IC and quantile report.

**provider** spans three unrelated vocabularies.
A circuit-breaker name, a price provider selector, and a fundamentals provider selector.

**strategy** spans three populations.
Callable specs, expression specs, and earnings scorers.
The first two have stopped being a collision inside the screen/backtest path: an expression spec is the one definition that drives the screen, the rolling backtest and the optimizer.
Four callable specs remain, whose trade generation is not a per-bar boolean, and the screen rejects them by kind with a clear message.

**screen** means the `screen` command, the standalone feature commands that are not that command, and an operator labeller.

**slot_capital** means three things, and only one of them is the live slot budget.
1. `Portfolio.current_slot_capital()`: the ceiling the *next* entry is offered. This is the live one.
2. `Portfolio.slot_capital`: the frozen day-one `initial_capital / slot_count`. Only the ceiling when `compounding=False`; under the default it is a historical constant, not the budget.
3. `Position.slot_capital`: that lot's actual entry cost, commission included. Not a ceiling at all.
Read `current_slot_capital()` when you mean the budget.
Within the `screen` command the word has one meaning again: for an aliased criterion it asks the same question the rolling backtest asks, on the same day, off the same bars.
The standalone commands (`garp`, `conviction`, `rs_breakout`, `mark-minervini`) still carry their own hand-written definitions and are outside that guarantee.

**sharpe** is computed two incomparable ways.
`equity_curve_sharpe` annualises a daily equity curve.
`trade_return_sharpe_by_holding_period` annualises per-trade returns by average holding period.
The two numbers are not comparable.

**path** means three things.
1. A simulated equity trajectory from the Monte Carlo block bootstrap: `EquityMonteCarloPaths`, `keep_paths`, and the `--paths` flag that caps how many are retained for the chart.
2. A filesystem location: `report_path`, `json_path`, and the `--report` and `--json` flags.
3. A route through the code, as in the screen/backtest path used elsewhere in this file.
Say simulated path for sense 1, and never call one a run or an iteration.
An iteration is one bootstrap draw, so `--iterations` counts every path simulated while `--paths` counts only the subset kept for plotting, and on a default run the two numbers differ.
Percentiles quoted from the retained subset are not the percentiles of the full simulation.
Write report path or JSON path in full for sense 2 whenever a simulated path is also in scope.

## Conventions

Timestamps are canonical naive UTC across providers for intraday data, and tz-naive for daily.
Intraday caches are namespaced per interval so daily parquet files are never polluted.

A non-finite close must never pass an entry filter.
This is stated explicitly because the two filter implementations historically disagreed on `NaN`.

Protective stops (`stop_ref`) and initial trailing-stop `peak` anchor to the unslipped market entry print (`entry_ref`, market-tape space) so buy-side slippage cannot push a stop above the entry bar's open and falsely stop out a rising bar.
Profit targets (`take_profit`, `partial_exits`) and post-partial breakeven stop raises stay anchored to the slipped `entry_fill` (conservative cost-basis space) so targets must clear entry slippage and breakeven protects actual cost basis.
