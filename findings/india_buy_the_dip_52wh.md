# Testing "Buy the Dip" (52-Week-High Deciles) on Indian Stocks (2015–2026)

Research replication and rolling-engine validation of [Cofacto's study](https://cofacto.substack.com/p/we-tested-buy-the-dip-on-indian-stocks) ("We tested 'buy the dip' on Indian stocks since 2015"). Educational research, not financial advice.

## Setup

- **Window**: February 2015 – September 2026 (140 holding months, 11.67 years).
- **Signal**: Closeness to 52-week high at month-end, `near_52w_high = adj_close / rolling_max(adj_high, 252)` (George & Hwang 2004). Split monthly into 10 equal-weight deciles: **D1** (deepest dip below 52W high) through **D10** (nearest to 52W high).
- **Data**: Survivorship-free NSE daily cash bhavcopy panel (`~/obt-data/ssrn-india/panel.parquet`, 3,784 entities from 2013-06 through 2026-10, 802 subsequently delisted/inactive; split/bonus/rights-adjusted ex-dividend prices anchored to last raw INR close, with `adj_volume = turnover / adj_close`). Benchmark indices from `~/obt-data/ssrn-india/index_daily.parquet` (price return, ex-dividend).
- **Universes**:
  1. **Top-960 PIT** (`EQ`/`BE` series, top 960 by trailing 63-day average traded value, ≥200 sessions history, active in final 5 sessions of the month — matching Cofacto's ~960 stocks/month).
  2. **Repo `india_turnover750_pit`** ([`data/universes/india_turnover_top750.csv.gz`](../data/universes/india_turnover_top750.csv.gz), 750 stocks/month by trailing 126-session median turnover).
- **Costs**: `screener.backtester.costs.IndiaDeliveryCosts` (STT 0.1% each side, stamp duty 0.015% buy, NSE txn + SEBI + GST + IPFT) + 10 bps slippage/side = **42.24 bps round-trip** (21.87 bps buy, 20.37 bps sell).
- **Fair benchmark**: Each month, stocks are bucketed by trailing liquidity rank into AMFI-style tiers (`1–100`, `101–250`, `251–500`, `501+`). Each decile is compared against a fair benchmark matching its exact monthly tier composition.
- **Reproduce**:
  - `uv run python -m scripts.run_india_buy_the_dip_study --out-dir reports/india_buy_the_dip_52wh`
  - `uv run python -m scripts.build_india_buy_the_dip_chart`

**Status (2026-12-22)**: these results were produced before #245-#252, which changed fill causality, delisting handling and nominal NSE prices.
They were not rerun, because the input panel is a local file that is not in the repo.
Sections on a `momentum_12_1` combination and a 200-day EMA bond overlay were removed: no committed script or saved output produced their numbers.

## 1. Cross-Sectional 10-Decile Results (Top-960 PIT, Close-to-Close)

Monthly cross-sectional Spearman Rank IC = **+0.0657** (iid `t = +4.31`, Newey-West HAC `t = +4.90`).
Long–short spread (`D10 − D1`): **+18.35 pp/yr** net (`t = +2.36`, HAC `t = +2.51`).

| Decile | Gross CAGR | Net CAGR | ₹1L → (Net) | Max DD | Sharpe (0%) | Mo. Turn | Delisted % | Micro % | Fair BM | vs Fair | t (Fair) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **D1 (Dip)** | −4.40% | **−5.73%** | **₹50,208** | −86.2% | 0.02 | 27.5% | **17.7%** | 62.9% | 14.55% | **−20.28 pp** | **−3.55** |
| D2 | 5.05% | 2.17% | ₹1,28,498 | −77.0% | 0.23 | 54.9% | 9.0% | 59.1% | 14.45% | −12.28 pp | −3.74 |
| D3 | 8.49% | 4.85% | ₹1,73,768 | −73.7% | 0.31 | 67.6% | 7.1% | 56.4% | 14.13% | −9.28 pp | −4.18 |
| D4 | 10.79% | 6.78% | ₹2,14,983 | −70.3% | 0.38 | 73.0% | 6.9% | 52.9% | 14.02% | −7.24 pp | −4.48 |
| D5 | 13.04% | 8.78% | ₹2,66,937 | −66.1% | 0.46 | 76.2% | 6.3% | 50.5% | 14.02% | −5.24 pp | −4.01 |
| D6 | 16.83% | 12.38% | ₹3,90,424 | −60.8% | 0.60 | 77.2% | 6.2% | 48.5% | 13.86% | −1.47 pp | −1.19 |
| D7 | 18.14% | 13.63% | ₹4,43,948 | −59.9% | 0.67 | 77.5% | 5.9% | 44.2% | 13.37% | +0.25 pp | −0.02 |
| D8 | 21.85% | 17.30% | ₹6,43,573 | −48.9% | 0.86 | 76.0% | 5.5% | 40.1% | 13.41% | +3.89 pp | +1.28 |
| **D9 (Near-High)** | 24.97% | **20.53%** | **₹8,83,620** | −36.7% | **1.05** | 72.3% | 5.0% | 35.6% | 13.03% | **+7.50 pp** | **+2.28** |
| **D10 (Top 52W)** | 22.46% | **18.98%** | **₹7,59,155** | **−33.5%** | 1.04 | 57.7% | 5.2% | 29.0% | 13.35% | **+5.62 pp** | +1.35 |

Benchmarks over the same 140 months (ex-dividend price return):
- **NIFTY 50 PR**: **+8.42%/yr** (₹1L → ₹2,56,791, Max DD −29.3%, Sharpe 0.59). Adding ~1.4%/yr dividend yield aligns closely with Cofacto's 10.0%/yr NIFTY 50 TRI.
- **NIFTY 500 PR**: **+10.12%/yr** (₹1L → ₹3,07,981, Max DD −30.0%, Sharpe 0.66).
- **Equal-Weight Top-960**: **+13.83%/yr** (₹1L → ₹4,53,188, Max DD −61.8%, Sharpe 0.65).

### Execution & Delisting Sensitivity
- **Next-open execution (Top-960 PIT)**: D1 = **−5.33%/yr** (`t = −3.57`), D9 = **+20.60%/yr** (`t = +2.40`), D10 = **+18.11%/yr** (`t = +1.12`). D10 loses 0.87 pp/yr to next-open gap/reversal, whereas D9 improves slightly.
- **Terminal −100% write-off on mid-month permanent delistings**: D1 worsens from −5.73%/yr to **−6.17%/yr** (₹1L → ₹47,549). Most damage in delisted names (`JPASSOCIAT` 62 months in D1, `DHANI` 55, `JPINFRATEC` 51, `EROSMEDIA` 40, `RELCAPITAL` 37, `RNAVAL` 37, `ALOKTEXT` 32, `FCONSUMER` 32, `FRETAIL` 30) already occurs on-exchange before suspension.
- **Repo `india_turnover750_pit` (Next-Open)**: D1 = **−6.63%/yr** (₹1L → ₹44,931, Max DD −88.2%, `t = −3.68`), D9 = **+18.08%/yr** (`t = +1.78`), D10 = **+16.40%/yr** (`t = +0.99`).

## 2. Survivorship-Bias Audit

Restricting the exact same Top-960 pool to companies still trading in October 2026 reproduces Cofacto's asymmetry:

| Cohort | Survivorship-Free (PIT) | Survivor-Only | Survivorship Distortion |
|---|---:|---:|---:|
| **D1 (Deepest Dip)** | **−5.73%/yr** (₹50k) | **+1.09%/yr** (₹1.13L) | **+6.82 pp/yr** (flips sign!) |
| **D10 (Nearest 52W High)** | **+18.98%/yr** (₹7.59L) | **+19.07%/yr** (₹7.66L) | **+0.09 pp/yr** (negligible) |
| **Long–Short (D10 − D1)** | +18.35 pp/yr (`t = 2.36`) | +11.84 pp/yr (`t = 1.65`) | −6.51 pp/yr (erases significance!) |

## 3. Executable Rolling Backtests (`screener` Engine)

Registered two new strategies in [`screener/strategies/plugins/buy_the_dip_52wh.py`](../screener/strategies/plugins/buy_the_dip_52wh.py) (`near_52wh` and `buy_the_dip_52wh`) and ran them through `screener`'s rolling simulation engine on `india_turnover750_pit` (Feb 2015 – Sep 2026, next-open fills, `reinvested_equal_slot`, `IndiaDeliveryCosts` + 10 bps slippage, monthly `--rank-exit`, `min_price=0` so falling names are not silently filtered out):

| Run | Data | CAGR | ₹1L → | Sharpe | Max DD | Trades | Win Rate |
|---|---|---:|---:|---:|---:|---:|---:|
| `near_52wh_top75_pit` | PIT Bhavcopy | **+17.24%** | ₹6,38,783 | 0.99 | −36.7% | 5,960 | 49.4% |
| `buy_the_dip_52wh_top75_pit` | PIT Bhavcopy | **−5.77%** | ₹50,041 | −0.18 | −82.5% | 2,693 | 42.3% |
| `near_52wh_top20_pit` | PIT Bhavcopy | **+17.21%** | ₹6,36,536 | 0.95 | −34.5% | 2,265 | 49.6% |
| `buy_the_dip_52wh_top20_pit` | PIT Bhavcopy | **−19.26%** | ₹8,257 | −0.78 | −95.9% | 780 | 38.6% |
| **`near_52wh_top20_buf50_pit`** | PIT Bhavcopy | **+21.49%** | **₹9,67,419** | **1.16** | **−31.2%** | **1,737** | **51.5%** |
| `near_52wh_top75_survivors` | Survivor-only | +16.37% | ₹5,85,391 | 0.95 | −37.0% | 5,842 | 49.0% |
| `buy_the_dip_52wh_top75_survivors` | Survivor-only | −0.05% | ₹99,364 | 0.10 | −74.6% | 2,790 | 44.3% |

## Key Takeaways

1. **The avoid signal is unambiguously real.** Deepest-dip stocks (D1) lag their liquidity-tier fair benchmark by **−20.3 pp/yr** (`t = −3.55` to `−3.68`), suffer **−86% to −88%** drawdowns, and collapse in concentrated portfolios (`buy_the_dip_52wh_top20_pit`: **−19.26%/yr**, −95.9% max drawdown). In bear/sideways years (2018: −50.0%, 2019: −49.6%, 2022: −19.8%, 2025: −12.8%), D1 destroys capital permanently.
2. **D10 alone is encouraging, not proven — but D9 and buffered top-20 are stronger.** Just as Cofacto found (`t = +1.2`), D10's net excess over its fair benchmark (`+5.62 pp/yr`, `t = +1.35`; next-open `t = +1.12`) does not clear `t > 2`. Notably, **D9** (80th–90th percentile closeness) outperforms D10 across every specification (`+20.53%/yr`, `t = +2.28`; next-open `+20.60%/yr`, `t = +2.40`), and adding a **top-50 hold buffer** to a 20-stock `near_52wh` portfolio in `screener` cuts turnover sharply and lifts net CAGR from **+17.21%** to **+21.49%** (Sharpe `1.16`, Max DD `−31.2%`).
3. **Survivorship bias masks the danger.** Dropping delisted names shifts D1 by **+6.82 pp/yr** in the decile test (and **+5.72 pp/yr** in `screener`'s rolling engine), turning a 50% wealth loss into flat/positive returns while barely affecting D10. Similarly, running `screener factor-tearsheet` on static `nifty50` survivors (2022–2025) flips the sign (`IC = −0.043`), illustrating why broad, survivorship-free universes are essential.
4. **Methodology differences vs Cofacto**: Our NSE cash panel is ex-dividend price return (~1.2–1.5%/yr lower than total return) and uses liquidity-rank tiers as an AMFI market-cap proxy rather than exact historical free-float market cap; even with those differences, the monotonicity, calendar-year pattern (2018/2019 crash, 2017/2021/2023 rallies), D10 `t ≈ 1.2`, D1 `t < −3.5`, and survivorship asymmetry replicate closely.
