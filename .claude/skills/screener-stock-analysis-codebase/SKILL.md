---
name: screener-stock-analysis-codebase
description: Use when analyzing stocks, portfolios, screens, backtests, or strategy ideas with this workspace. Covers how to use the Python screener CLI without inventing data or bypassing existing providers.
---

# Screener Stock Analysis Codebase

Use this skill for codebase-backed stock analysis, portfolio reviews, signal checks, and strategy research with the Python screener CLI in this workspace.

## Workspace Map

- `screener/`: primary Python CLI and research code. Use `uv` from this directory.

If repo guidance conflicts, follow `screener/AGENTS.md`: use `uv`.

## First Choice Tooling

Use the Python CLI for complete stock-analysis workflows because it has the richest feature surface and tests:

```bash
cd screener
uv run screener --help
uv run screener screen -m us -c ema -n 30
uv run screener screen -m india -c breakout -n 30 --detail
uv run screener rs-breakout -m india -n 50
uv run screener unusual-volume -m us --tickers AAPL,MSFT
uv run screener promoter-buys -m india --min-change 0.5
uv run screener garp -m us --universe-size 300 --workers 8
uv run screener backtest-rolling -m us --years 2 --strategy rs_breakout --top 10
uv run screener backtest-rolling -m us --years 2 --strategy rs_breakout --top 10 --sizing atr_risk --sizing-risk-pct 0.01
uv run screener backtest-rolling -m us --tickers AAPL,MSFT --start 2026-06-22 --end 2026-07-02 --interval 15m --entry "close > sma(close,5)" --hold 4
uv run screener conviction AAPL -m us
uv run screener research-report -m us --years 1 --strategy rs_breakout --top 10
```

## Data Source Rules

- Prefer existing repo providers and caches before writing ad hoc network code.
- Use TradingView scanner data for broad technical universes in `screen`.
- Use yfinance-backed OHLCV through `screener.backtester.data.build_price_fetcher()` for time-series analysis.
- Intraday bars: `backtest-rolling` / `backtest-historical` accept `--interval` (`1d` default, `1h`, `30m`, `15m`, `5m`, `1m`); `build_price_fetcher(interval=...)` threads it through. yfinance caps history (1m ~30d, 5m-30m ~60d, 1h ~730d; no chunking yet), FMP serves intraday via `historical-chart` when `FMP_API_KEY` is set (raw, unadjusted bars). All intraday timestamps are canonical naive UTC across providers; intraday caches are namespaced per interval (`AAPL__15m`, `fmp_AAPL__15m`) so daily parquet files are never polluted. Metrics annualize by bars-per-year for the interval. Long-warmup strategies (e.g. SMA200) usually cannot fill their lookback inside the capped intraday windows.
- Use FMP only when `FMP_API_KEY` is present, mostly for US insider/fundamental/event context (plus intraday/daily price fallback).
- US SEC filings: list recent filings (10-K/10-Q/8-K) and read a filed 10-K/10-Q by section via FMP (`filings` command / `screener/filings.py`); needs `FMP_API_KEY`.
- India EPS surprise for PEAD backtests comes from FMP's historical earnings calendar (needs `FMP_API_KEY`): real NSE announcement dates are preferred and enriched with FMP surprise; quarters NSE lacks fall back to FMP's own point-in-time dates. The default India earnings path (NSE + openscreener with filing-lag floor) is unchanged.
- Use screener.in / openscreener for Indian fundamentals and promoter/shareholding context.
- Use NSE cash/F&O bhavcopy and option-chain helpers for India delivery, operator intent, and unusual-volume overlays.
- When giving current stock advice, verify the latest available data timestamp and state it. Do not invent fundamentals, analyst targets, earnings dates, or promoter changes.
- Treat stale, missing, or conflicting data as an analysis finding, not a reason to fill gaps from memory.

## Python Analysis Paths

Use these modules instead of recreating logic:

- Technical screen: `screener/screener/commands/screen.py`, `screener/screener/scanner.py`, `screener/screener/criteria/plugins/`, `screener/screener/scoring/`.
- Custom criteria are pure filters: add a plugin in `screener/screener/criteria/plugins/` with `@criterion("name")`. `criterion()` takes only a name and wraps a zero-argument callable returning TradingView filter expressions — there is no `pipeline` kwarg. Full command workflows (enrichment, history, external providers) live in `screener/screener/screen_aliases.py` and `screener/screener/screen_alias_plugins/`, not this registry.
- Ranking scores are separate from filters and live in `screener/screener/scoring/`; output is always `setup_score`.
  There are two kinds of recipe and the kind must be declared, never inferred.
  Snapshot recipes read TradingView's per-row columns: add `@scorer("name", columns=(...), data_source=SNAPSHOT_SOURCE)` in `screener/screener/scoring/plugins/`, using the same name as the criterion.
  `data_source` is a required keyword with no default, so a plugin written without it raises at import time and takes the whole CLI down.
  Snapshot recipes are screen-only; `ensure_backtestable_scorer` rejects them in the backtest path because a snapshot carries only today's value and replaying it through history is lookahead.
  Bar-derived recipes read OHLCV instead: register the formula once with `@price_score("name", required_lookback=..., aux_column=..., eligible_above=...)` in `screener/screener/factors/recipes.py`, then expose it to the screen with `register_bar_scorer("criterion_name", "price_score_name")` in `screener/screener/scoring/plugins/technical.py`.
  Combined `-c` criteria equal-weight average their snapshot scorers via `resolve_scorer`, but `resolve_scorer` raises `IncompatibleScorerBlendError` (a CLI usage error) when any selected criterion is bar-derived, because a bar-derived 0-100 percentile is computed from price history over the scan's survivors and is not the same ranking as a snapshot composite.
  Screen bar-derived criteria one at a time.
- Shared price-only factor layer: `screener/screener/factors/` holds each bar-derived recipe exactly once.
  The screen consumes it through `screener/screener/scoring/bar_scores.py`: `setup_score` is the within-scan 0-100 percentile of the raw recipe value, and `aux_column` (e.g. `mom_12_1`) carries the raw number. The backtester consumes the same recipe through `screener/screener/strategies/factor_adapter.py` and writes that raw number as `rank_score`. Rank order matches; the units of `setup_score` do not, on purpose, so `execution-trade` `min_score` thresholds stay on the 0-100 scale.
  On this path NaN means ineligible, not "rank last": a name with too little history, or one whose raw value fails the recipe's `eligible_above` floor (`mom_12_1 > 0` for 12-1 momentum), is dropped from the screen result instead of being filled with 0 and sorted to the bottom, so a bar-derived screen can return fewer rows than `-n` asked for.
- Backtests: `screener/screener/backtester/historical.py`, `rolling.py`, `core.py`, `models.py`, `metrics.py`.
- Position sizing: `screener/screener/backtester/sizing.py` (`@sizer` registry: `equal_slot`, `fixed_fraction`, `fixed_risk`, `atr_risk`, `inverse_vol`); exposed as `--sizing`/`--sizing-*` on both backtest commands. Default `equal_slot` compounds: each entry spends `realized_equity / top`. `--no-compounding` freezes the slot at `initial_capital / top` (legacy) and also re-bases the risk rules onto `initial_capital`; it has no effect under `reinvested_equal_slot`, which always sizes from marked equity. Other rules clamp to the slot budget and read only up to the signal bar. See `docs/adr/0004-compound-the-equal-slot-budget.md`.
- Stop distance: `screener/screener/backtester/stops.py`. `--stop-loss` is one flat fraction for every ticker; `--stop-atr N` (with `--stop-atr-window`, default 14) instead puts each position's stop `N x ATR` below its entry reference price (the bar price before slippage, the same anchor as `--stop-loss`), measured at the signal bar, so a volatile name gets a wider stop than a quiet one. Both the exit sweep in `core.py` and the `atr_risk` sizer read the same function, so the size of a position and the stop that closes it cannot disagree; `--sizing atr_risk` therefore follows `--stop-atr` over `--sizing-atr-multiple` when both are set. A frame with no defined ATR at the signal bar falls back to `--stop-loss`.
- Price data: `screener/screener/backtester/data.py`; use `tv_to_yf()` for symbol mapping and injected `PriceFetcher` for tests. Interval-aware: pass `interval=` to the fetcher constructors, never mix intervals in one cache key.
- Pine-like expressions: `screener/screener/backtester/pine.py`.
- Named strategies: `screener/screener/strategies/plugins/` with `@strategy(...)`; expressions flow through `screener/strategies/expressions.py`.
- GARP: `screener/screener/garp.py` and `screener/screener/commands/garp.py`.
- Promoter/insider buys: `screener/screener/insiders.py` and `screener/screener/commands/insiders.py`.
- Relative-strength breakout: `screener/screener/rs_breakout.py` and `screener/screener/commands/rs_breakout.py`.
- Unusual volume: `screener/screener/unusual_volume/`.
- Operator scan: `screener/screener/operator/`.
- Optimization: `screener/screener/backtester/optimization/`.
- Earnings-event backtests: `screener/screener/earnings_backtest/` (`earnings_dates.py` for providers/surprise, `pead.py` for PEAD simulation, `cli.py` for `earnings-backtest` / `earnings-pead`).
- Options data layer: `screener/screener/options/` (NSE/CBOE/yfinance chains, panels, greeks, PCR/IV/max-pain, point-in-time backtest fields) plus options screen criteria (`unusual_options`, `bullish_oi_buildup`, `high_iv_rank`, `low_iv_rank`, `cheap_earnings_vol`); see `screener/docs/options.md`.
- Conviction card: `screener/screener/conviction.py` and `screener/screener/commands/conviction.py` (composite pillar score, PIT-aware pillar skipping).
- Seasonality: `screener/screener/seasonality.py`; index-inclusion event study: `screener/screener/index_inclusion.py`; US institutional (13F): `screener/screener/institutional.py`.
- US SEC filings reader: `screener/screener/filings.py` and `screener/screener/commands/filings.py` (FMP filings index + 10-K/10-Q section JSON, needs `FMP_API_KEY`).
- Factor research: `screener/screener/backtester/factor_tearsheet.py` (`factor-tearsheet`), `vbt_sweep.py` (`vbt-sweep`); one-command pipeline: `research-report` (grid → walk-forward → Monte Carlo) in `screener/screener/backtester/optimization/`.
- Screen-run history: `screener/screener/history.py` (SQLite `~/.screener/history.db`), replay via `backtest-historical --from-run`, Turso mirror via `screener/screener/history_sync.py` (`history-backup`).

## Recommended Stock Analysis Workflow

1. Normalize the input:
   - US symbols: `AAPL`, `MSFT`, `SPY`.
   - India symbols: prefer `NSE:RELIANCE` or plain `RELIANCE` with `market=india`; `tv_to_yf()` maps to `.NS`.
   - Portfolio entries may include entry price, market value, timeframe, and risk style.
2. Pull current/recent OHLCV through repo providers and record the last bar date.
3. Run a technical pass:
   - Trend: EMA/SMA 20/50/200 alignment.
   - Momentum: RSI, price change, relative strength versus `SPY` for US or `^NSEI` for India.
   - Risk: ATR, recent swing lows/highs, gap risk, volume/liquidity.
   - Confirmation: breakout, unusual volume, delivery, SuperTrend, operator labels when relevant.
4. Run a fundamental/context pass:
   - GARP / quality / valuation when available.
   - Promoter/insider/ownership changes where supported.
   - Earnings or event risk if discoverable from repo providers or verified external sources.
5. Use backtests for strategy claims:
   - Prefer `backtest-rolling` for live-like selection behavior.
   - Use `backtest-historical` for point-in-time candidate checks.
   - Use `vbt-sweep` for fast triage only; validate promising ideas with rolling backtests.
   - Use `earnings-backtest` / `earnings-pead` for earnings-event claims. `earnings-pead --exit-mode fixed` (default) holds `--hold-days` sessions; `--exit-mode dynamic` holds a beat (`--min-surprise`) until a later report misses, tagging trades with `exit_reason`.
   - For sizing-sensitive claims, state the `--sizing` rule (default `equal_slot`, compounding on). `--no-compounding` freezes slots at day-one capital and understates long-window risk. Risk-based rules (`fixed_risk`, `atr_risk`, `inverse_vol`) change per-trade exposure and drawdown, not just returns.
   - Include slippage, commission, liquidity filters, benchmark, and clear start/end dates.
6. Convert evidence into action levels only after the above:
   - Close-based stop.
   - Hard invalidation stop.
   - TP1/TP2 or trim zones.
   - Add/reclaim level if setup is not yet confirmed.

## Best Practices And Pitfalls

- Do not bypass the registries. Add criteria under `criteria/plugins/` and strategies under `strategies/plugins/`.
- Keep data loading separate from signal math so tests can use stub price fetchers.
- Avoid lookahead. For volume averages and rolling highs/lows, use prior-bar baselines when the code already does so.
- Prefer CSV/JSON/Markdown output flags for repeatable analysis artifacts.
- Agent output mode is automatic (see `screener/AGENTS.md`). The digest on stdout carries headline metrics and a path to the full-data CSV in `~/tmp`. Answer portfolio-level questions from the digest; **read the CSV for any per-trade question** — which ticker lost money, exit-reason mix, and per-ticker attribution are not derivable from the digest, and guessing from the worst single trade gives the wrong ticker. Raise detail with `--agent-detail head|full` only when a sample genuinely helps.
- Use `--refresh` only when cache freshness matters; otherwise respect cache TTLs.
- Use global Click options before subcommands: `uv run screener --log-level ERROR screen ...`.
- For India analysis, distinguish NSE cash delivery, F&O OI, promoter shareholding, and yfinance data; they answer different questions.
- For US insider buys, FMP Form 4 data is better when configured; yfinance is fallback context.
- For current financial facts, browse or use live providers when there is any chance the answer changed recently.
- Always state uncertainty: stale prices, missing FMP key, unavailable promoter table, failed provider, or thin liquidity.

## Validation

```bash
cd screener
uv run pytest
uv run ruff check $(git ls-files '*.py')
uv run ruff format --check $(git ls-files '*.py')
uv run mypy
```


## Output Standard

For analysis responses, include:

- Data date/time and sources.
- Market, ticker normalization, and commands or modules used.
- A concise table of signals or holdings.
- Short reasoning for each symbol.
- Risk levels and invalidation logic when asked for trading decisions.
- A clear note when the output is research, not financial advice.

Do not present a screen or backtest as a recommendation without explaining assumptions, data freshness, and the main failure modes.
