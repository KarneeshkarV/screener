# India Sharpe Momentum, 52-Week-High Breakout, and 200-DMA Portfolio Curve Study

## Scope and sources

This study backtests the India equity momentum rules from the X thread starting at <https://x.com/gurjota/status/2132460499023413637> and replies <https://x.com/kushagra_26/status/2132539111491932643>, <https://x.com/kushagra_26/status/2132552018296439054>, and <https://x.com/kushagra_26/status/2132892858399232385>.
It compares those rules against `screener`'s exact `momentum_12_1` family (`momentum_12_1_score`, `risk_adjusted_momentum`, and `SMA200`-gated trend) across portfolio sizes `N=5, 10, 15, 20, 30` on point-in-time (PIT) Nifty 500 and PIT NSE Top-750 universes.
It also tests a causal 200-day moving average (200-DMA) overlay applied to each strategy's shadow portfolio equity curve.
This is research, not investment advice.

## Data, assumptions, and caveats

Prices come from the local survivorship-free NSE cash bhavcopy dataset (`~/.screener/india_pit/prices/`, 1,824 entities, `2013-01-01` to `2026-11-06`), adjusted for splits, bonuses, dividends, rights, and entity renames through `apply_full_price_adjustment`.
Full-period runs start on `2014-02-01` (12.8 years) so every stock has at least 252 trading sessions of warmup.
The local bhavcopy cache starts in 2013 and does not extend back to 2011.

Universes tested:

- `nifty500_pit` (`data/universes/nifty500_pit_entity.csv.gz`): historical Nifty 500 snapshots from `2018-10-05` to `2026-09-30` (8.0 years).
  This file has four observation gaps of at least 180 calendar days (largest 648 days), so membership changes inside those gaps are unobserved.
- `turnover500_pit` and `turnover750_pit` (`data/universes/india_turnover_top500.csv.gz`, `india_turnover_top750.csv.gz`): monthly PIT top-500 and top-750 NSE stocks ranked by lagged 126-day median rupee turnover (`2013-08-01` to `2026-11-02`, 160 monthly snapshots with no gaps).
  NSE launched the official Nifty Total Market 750 index in November 2021, so `turnover750_pit` serves as the survivorship-free PIT 750 proxy back to 2014.
- `nifty500_static`: the December 2026 Nifty 500 list projected backwards to quantify survivorship bias.

Execution and cost model:

- Candidate selection uses only signal-day data (including signal-day volume) and executes at the next trading day's open without peeking at execution-day full-session volume or backfilling halted opens.
- Missing bars hold a position frozen at its last traded close until trading resumes or 20 consecutive market sessions pass without a valid bar, at which point it settles causally as `delisted` at the last traded close less exit costs.
- Equity transactions charge `IndiaDeliveryCosts` (NSE STT, buy stamp duty, exchange fee, SEBI fee, IPFT, and GST) plus `10 bps` slippage per side (`~42 bps` round-trip).
- Performance metrics (total return, CAGR, daily return volatility, Sharpe, MaxDD, and first-year return) measure from pre-execution `INITIAL_CAPITAL` (`Rs 10,000,000`) so initial execution costs and first-session returns are included.
- Rebalance trim proceeds accumulate on each open position so trade-ledger PnL reconciles with portfolio equity.
- Personal STCG and LTCG income taxes are excluded.
- Stocks below `Rs 10` raw close are excluded from entry ranking.
- Circuit-filtered runs (`circuit <= 3`) exclude candidates with more than 3 upper or lower band-lock days in the trailing 126 sessions.
- Gold defensive sleeves execute open-to-open on `GOLDBEES.NS` (`12 bps` one-way ETF switch cost), with the two known yfinance 100x decimal errors on `2019-12-19` and `2019-12-20` removed before alignment.
- Benchmarks `^CRSLDX` (Nifty 500 price index: `13.53%` CAGR, `-38.30%` MaxDD over `2014-02` to `2026-11`; `12.49%` over `2018-10` to `2026-09`) and `^NSEI` (`11.85%` over `2014-02` to `2026-11`) exclude dividends (`~1.2%/yr`), whereas `india_pit` `adj_close` includes dividends.

## Reproduction

Run the full study with:

```bash
uv run python scripts/kushagra_sharpe_momentum.py all
```

Subcommands `kushagra`, `vs-m121`, and `curve200` run individual sections and write CSV/JSON tables into `reports/kushagra_momentum/`.

## 1. Kushagra Agarwal rules vs official Nifty 500 PIT and survivorship bias

On official `nifty500_pit` (`2018-10-05` to `2026-09-30`, monthly rebalance, `M=50` worst-held rank buffer), the rules land near Kushagra's stated `24-26%` CAGR and `1.5-2.0x` drawdown-to-CAGR range.
Holding `M=50` improves `N=10` CAGR by `+6.95%/yr` over `M=10` (`24.76%` vs `17.81%`) while halving one-way turnover (`3.28x` vs `6.70x`).
Projecting current 2026 Nifty 500 constituents backwards (`nifty500_static`) inflates 8-year `Avg 12/9/6/3M` CAGR by `+10.12%/yr` at `N=10` (`34.88%` vs `24.76%`) and `+13.12%/yr` at `N=20` (`36.09%` vs `22.97%`).

| Universe (8Y: `2018-10` to `2026-09`) | Factor | N | M | CAGR | MaxDD | Sharpe | Turn |
|---|---|---:|---:|---:|---:|---:|---:|
| `nifty500_pit` | `sharpe_avg_12_9_6_3` | 10 | 10 | 17.81% | -48.65% | 0.81 | 6.70x |
| `nifty500_pit` | `sharpe_avg_12_9_6_3` | 10 | 50 | 24.76% | -44.52% | 1.09 | 3.28x |
| `nifty500_pit` | `sharpe_avg_12_9_6_3` | 20 | 50 | 22.97% | -35.04% | 1.09 | 3.63x |
| `nifty500_pit` | `sharpe_1y` | 10 | 50 | 26.38% | -37.90% | 1.15 | 2.22x |
| `nifty500_pit` | `sharpe_1y` | 20 | 50 | 27.38% | -38.86% | 1.26 | 2.25x |
| `nifty500_static` (biased) | `sharpe_avg_12_9_6_3` | 10 | 50 | 34.88% | -33.30% | 1.38 | 3.18x |
| `nifty500_static` (biased) | `sharpe_avg_12_9_6_3` | 20 | 50 | 36.09% | -32.70% | 1.51 | 3.34x |

## 2. Gurjot Ahluwalia parent rule (52-week high close / 40-week EMA weekly exit)

On `turnover750_pit` (`2014-02-01` to `2026-11-06`, annual equal-weight rebalance, ADV tiebreak), slot count determines performance because 40-week EMA exits hold winners for 1-2+ years and small slot caps saturate early.

| Max Slots `N` | CAGR | MaxDD | Sharpe | Calmar | 1-Way Turn | Trades |
|---:|---:|---:|---:|---:|---:|---:|
| 10 | 12.93% | -36.64% | 0.71 | 0.35 | 1.39x | 190 |
| 20 | 15.99% | -39.16% | 0.88 | 0.41 | 1.44x | 391 |
| 50 | 25.38% | -30.13% | 1.36 | 0.84 | 1.37x | 880 |
| 100 | 24.76% | -28.46% | 1.39 | 0.87 | 1.35x | 1,725 |

## 3. Head-to-head vs `momentum_12_1` across portfolio sizes `N=5..30`

On official `nifty500_pit` (8.0 years, `M=50`), `momentum_12_1` beats both Kushagra Sharpe rankings in CAGR at every tested `N` (`5, 10, 15, 20, 30`).
On circuit-filtered PIT Top-750 (`2014-02` to `2026-11`, `M=50`), volatility-penalized Sharpe ranking reverses the result, cutting MaxDD by `12-17` percentage points and beating `momentum_12_1` in Sharpe at every `N`.
Simple `1Y Sharpe` matches or outperforms `Avg 12/9/6/3M Sharpe` at almost every `N` with roughly 30% lower turnover.

### Official `nifty500_pit` (8.0y, `M=50`)

| `N` | `momentum_12_1` | `momentum_12_1_riskadj` | Kushagra `1Y Sharpe` | Kushagra `Avg 12/9/6/3M` |
|---:|---|---|---|---|
| 5 | 43.1% / -49.2% (Sh 1.33) | 43.0% / -37.9% (Sh 1.49) | 32.0% / -43.5% (Sh 1.20) | 25.8% / -58.1% (Sh 1.00) |
| 10 | 38.8% / -42.7% (Sh 1.38) | 33.8% / -36.3% (Sh 1.36) | 26.4% / -37.9% (Sh 1.15) | 24.8% / -44.5% (Sh 1.09) |
| 15 | 30.3% / -42.0% (Sh 1.19) | 26.5% / -37.7% (Sh 1.17) | 25.5% / -38.6% (Sh 1.16) | 22.4% / -39.8% (Sh 1.04) |
| 20 | 28.4% / -40.0% (Sh 1.16) | 28.6% / -39.0% (Sh 1.27) | 27.4% / -38.9% (Sh 1.26) | 23.0% / -35.0% (Sh 1.09) |
| 30 | 28.5% / -40.8% (Sh 1.22) | 26.7% / -38.4% (Sh 1.25) | 25.9% / -38.3% (Sh 1.25) | 23.8% / -34.3% (Sh 1.16) |

### Circuit-filtered PIT Top-750 (`circuit <= 3`, 12.8y, `M=50`)

| `N` | `momentum_12_1` | `momentum_12_1_riskadj` | Kushagra `1Y Sharpe` | Kushagra `Avg 12/9/6/3M` |
|---:|---|---|---|---|
| 5 | 26.1% / -56.7% (Sh 0.90) | 27.5% / -49.6% (Sh 0.99) | 30.3% / -39.4% (Sh 1.13) | 27.8% / -50.0% (Sh 1.06) |
| 10 | 30.4% / -49.4% (Sh 1.12) | 28.9% / -41.6% (Sh 1.15) | 33.5% / -34.1% (Sh 1.35) | 33.9% / -35.6% (Sh 1.33) |
| 15 | 30.8% / -52.7% (Sh 1.18) | 32.1% / -36.8% (Sh 1.31) | 31.8% / -37.1% (Sh 1.34) | 31.3% / -32.0% (Sh 1.31) |
| 20 | 29.5% / -51.6% (Sh 1.15) | 30.1% / -39.1% (Sh 1.27) | 30.3% / -35.9% (Sh 1.34) | 29.8% / -40.6% (Sh 1.29) |
| 30 | 30.7% / -52.3% (Sh 1.21) | 31.6% / -37.9% (Sh 1.35) | 30.2% / -40.2% (Sh 1.36) | 29.9% / -41.4% (Sh 1.32) |

### Unfiltered PIT Top-750 (12.8y, `M=50`)

| `N` | `momentum_12_1` | `momentum_12_1_riskadj` | Kushagra `1Y Sharpe` | Kushagra `Avg 12/9/6/3M` |
|---:|---|---|---|---|
| 5 | 26.3% / -69.2% (Sh 0.87) | 29.1% / -59.8% (Sh 0.97) | 26.8% / -66.7% (Sh 0.97) | 27.2% / -54.6% (Sh 0.97) |
| 10 | 34.2% / -55.0% (Sh 1.17) | 36.6% / -47.3% (Sh 1.29) | 40.9% / -50.1% (Sh 1.49) | 33.1% / -51.1% (Sh 1.24) |
| 15 | 34.9% / -52.4% (Sh 1.24) | 36.6% / -40.5% (Sh 1.36) | 38.1% / -46.1% (Sh 1.47) | 34.5% / -39.5% (Sh 1.36) |
| 20 | 33.6% / -52.2% (Sh 1.25) | 37.9% / -42.1% (Sh 1.45) | 34.6% / -40.9% (Sh 1.41) | 34.6% / -42.3% (Sh 1.41) |
| 30 | 31.8% / -56.1% (Sh 1.23) | 36.8% / -44.2% (Sh 1.46) | 35.0% / -42.3% (Sh 1.47) | 33.5% / -43.1% (Sh 1.41) |

## 4. 200-DMA portfolio equity-curve overlay across `N=5..30`

Evaluation starts after a full 200-session shadow-curve warmup (`2015-01-01` to `2026-11-06` on PIT 750; `2019-08-01` to `2026-09-30` on Nifty 500 PIT).
Monthly-checked 200-DMA gating underperforms `No Overlay` across almost every `N` and strategy because it absorbs fast mid-month crashes (such as March 2020), sells near month-end lows, and misses rebounds.
Daily-checked 200-DMA gating (into 6% liquid debt) cuts MaxDD sharply on high-drawdown books (`momentum_12_1`, `Avg 12/9/6/3M`, and Nifty 500 PIT), whereas `Kushagra 1Y Sharpe` on circuit-filtered PIT 750 (`N=5..20`) keeps its highest Calmar without a cash/debt overlay.
Parking risk-off funds in `GOLDBEES` lifts CAGR by `2-13%/yr` (typically `4-9%/yr`) over 6% debt, reflecting India's 2019-2026 INR gold bull market rather than pure timing skill.

### Circuit-filtered PIT Top-750 (`2015-01` to `2026-11`, `M=50`, CAGR / MaxDD / Calmar)

| Strategy | `N` | No Overlay | Monthly Debt 6% | Weekly Debt 6% | Daily Debt 6% | Daily Gold |
|---|---:|---|---|---|---|---|
| `momentum_12_1` | 5 | 21.5% / -56.7% (0.38) | 20.3% / -42.5% (0.48) | 17.1% / -39.9% (0.43) | 12.0% / -44.5% (0.27) | 16.8% / -44.3% (0.38) |
| `momentum_12_1` | 10 | 26.3% / -49.4% (0.53) | 23.8% / -43.2% (0.55) | 19.2% / -40.2% (0.48) | 23.5% / -35.9% (0.66) | 26.3% / -44.0% (0.60) |
| `momentum_12_1` | 15 | 25.8% / -52.7% (0.49) | 19.4% / -45.7% (0.42) | 22.1% / -37.0% (0.60) | 22.2% / -32.3% (0.69) | 26.2% / -41.0% (0.64) |
| `momentum_12_1` | 20 | 24.5% / -51.6% (0.48) | 14.9% / -52.0% (0.29) | 17.4% / -36.1% (0.48) | 25.5% / -25.1% (1.02) | 27.1% / -32.9% (0.82) |
| `momentum_12_1` | 30 | 24.8% / -52.3% (0.47) | 15.0% / -50.4% (0.30) | 19.0% / -32.2% (0.59) | 21.0% / -25.1% (0.84) | 23.6% / -29.8% (0.79) |
| `kushagra_1y_sharpe` | 5 | 31.5% / -39.4% (0.80) | 23.3% / -47.0% (0.50) | 23.7% / -31.6% (0.75) | 21.5% / -33.9% (0.63) | 25.8% / -37.6% (0.69) |
| `kushagra_1y_sharpe` | 10 | 33.2% / -34.1% (0.97) | 21.9% / -38.5% (0.57) | 23.1% / -28.6% (0.80) | 23.9% / -33.2% (0.72) | 29.0% / -35.7% (0.81) |
| `kushagra_1y_sharpe` | 15 | 27.9% / -37.1% (0.75) | 19.3% / -43.1% (0.45) | 20.7% / -30.1% (0.69) | 22.0% / -35.1% (0.63) | 26.6% / -37.1% (0.72) |
| `kushagra_1y_sharpe` | 20 | 26.9% / -35.9% (0.75) | 16.6% / -42.1% (0.39) | 20.6% / -29.6% (0.69) | 18.2% / -32.0% (0.57) | 22.4% / -36.2% (0.62) |
| `kushagra_1y_sharpe` | 30 | 25.6% / -40.2% (0.64) | 16.9% / -42.4% (0.40) | 21.5% / -27.4% (0.78) | 22.4% / -24.2% (0.92) | 26.8% / -31.8% (0.84) |
| `kushagra_avg_12_9_6_3` | 5 | 27.9% / -50.0% (0.56) | 23.6% / -50.2% (0.47) | 27.2% / -29.4% (0.92) | 28.1% / -36.5% (0.77) | 31.3% / -45.5% (0.69) |
| `kushagra_avg_12_9_6_3` | 10 | 30.0% / -35.6% (0.84) | 23.5% / -38.0% (0.62) | 21.4% / -41.3% (0.52) | 26.8% / -27.7% (0.97) | 33.7% / -30.2% (1.12) |
| `kushagra_avg_12_9_6_3` | 15 | 27.8% / -32.0% (0.87) | 19.1% / -35.5% (0.54) | 21.4% / -34.9% (0.61) | 24.0% / -31.1% (0.77) | 30.7% / -34.5% (0.89) |
| `kushagra_avg_12_9_6_3` | 20 | 26.1% / -40.6% (0.64) | 19.2% / -42.4% (0.45) | 23.3% / -28.2% (0.83) | 23.6% / -25.7% (0.92) | 28.9% / -30.4% (0.95) |
| `kushagra_avg_12_9_6_3` | 30 | 25.3% / -41.4% (0.61) | 18.5% / -35.6% (0.52) | 25.1% / -23.9% (1.05) | 22.6% / -28.0% (0.81) | 28.5% / -30.0% (0.95) |

### Official `nifty500_pit` (`2019-08` to `2026-09`, `M=50`, CAGR / MaxDD / Calmar)

| Strategy | `N` | No Overlay | Monthly Debt 6% | Weekly Debt 6% | Daily Debt 6% | Daily Gold |
|---|---:|---|---|---|---|---|
| `momentum_12_1` | 5 | 49.8% / -49.2% (1.01) | 25.3% / -43.2% (0.59) | 35.1% / -23.4% (1.50) | 32.1% / -34.7% (0.93) | 37.3% / -35.0% (1.06) |
| `momentum_12_1` | 10 | 41.5% / -41.6% (1.00) | 23.9% / -41.6% (0.57) | 29.3% / -31.2% (0.94) | 35.8% / -24.1% (1.49) | 38.1% / -28.3% (1.35) |
| `momentum_12_1` | 15 | 33.7% / -41.9% (0.80) | 20.4% / -39.9% (0.51) | 19.0% / -41.7% (0.45) | 25.3% / -31.0% (0.82) | 30.2% / -30.3% (1.00) |
| `momentum_12_1` | 20 | 32.6% / -40.0% (0.82) | 19.5% / -40.5% (0.48) | 23.0% / -39.5% (0.58) | 27.2% / -33.0% (0.82) | 32.6% / -37.7% (0.86) |
| `momentum_12_1` | 30 | 33.4% / -40.8% (0.82) | 22.6% / -40.8% (0.55) | 25.1% / -29.5% (0.85) | 27.2% / -23.3% (1.17) | 32.7% / -32.1% (1.02) |
| `kushagra_1y_sharpe` | 5 | 34.7% / -40.3% (0.86) | 23.9% / -37.4% (0.64) | 27.4% / -33.4% (0.82) | 28.6% / -29.8% (0.96) | 34.5% / -34.2% (1.01) |
| `kushagra_1y_sharpe` | 10 | 28.5% / -38.2% (0.75) | 21.2% / -38.2% (0.56) | 27.8% / -25.8% (1.08) | 34.3% / -21.8% (1.57) | 43.2% / -31.0% (1.39) |
| `kushagra_1y_sharpe` | 15 | 28.9% / -37.4% (0.77) | 16.1% / -39.7% (0.41) | 20.9% / -35.3% (0.59) | 24.7% / -26.2% (0.94) | 31.9% / -23.5% (1.36) |
| `kushagra_1y_sharpe` | 20 | 30.1% / -38.9% (0.78) | 18.5% / -38.9% (0.47) | 22.7% / -26.8% (0.85) | 25.5% / -26.2% (0.97) | 28.6% / -31.2% (0.92) |
| `kushagra_1y_sharpe` | 30 | 29.1% / -38.3% (0.76) | 21.5% / -38.3% (0.56) | 22.0% / -29.4% (0.75) | 19.7% / -33.3% (0.59) | 29.0% / -30.6% (0.95) |
| `kushagra_avg_12_9_6_3` | 5 | 29.9% / -58.1% (0.51) | 25.1% / -34.6% (0.73) | 39.7% / -27.2% (1.46) | 40.7% / -21.2% (1.92) | 53.8% / -31.4% (1.71) |
| `kushagra_avg_12_9_6_3` | 10 | 28.6% / -44.5% (0.64) | 17.1% / -35.7% (0.48) | 23.1% / -26.7% (0.86) | 23.8% / -26.8% (0.89) | 32.4% / -31.6% (1.03) |
| `kushagra_avg_12_9_6_3` | 15 | 28.8% / -39.8% (0.72) | 25.6% / -30.8% (0.83) | 24.3% / -24.0% (1.01) | 22.9% / -27.5% (0.83) | 27.8% / -34.1% (0.81) |
| `kushagra_avg_12_9_6_3` | 20 | 28.0% / -35.0% (0.80) | 20.6% / -35.2% (0.59) | 21.7% / -36.4% (0.60) | 24.0% / -21.5% (1.12) | 33.2% / -30.7% (1.08) |
| `kushagra_avg_12_9_6_3` | 30 | 28.8% / -34.3% (0.84) | 21.6% / -34.6% (0.63) | 22.4% / -26.1% (0.86) | 21.2% / -25.5% (0.83) | 31.2% / -28.2% (1.11) |
