# Backtest universes

Rolling backtests support built-in index snapshots, custom point-in-time
snapshots, and rule-based dynamic universes. List them with:

```bash
uv run screener universes list
```

Built-ins are `sp500`, `nifty50`, `nifty500`, and `sensex`. Applying a current
index snapshot to older dates has survivorship bias. Use custom snapshot history
or a dynamic universe when historical eligibility must be reproducible.

Capture named-index membership automatically with an idempotent command:

```bash
uv run screener universes sync nifty50
uv run screener universes sync sensex
```

Run this daily or weekly from cron/CI. It writes a complete snapshot only when
membership changes, so the resulting CSV becomes point-in-time history without
manual addition/removal maintenance.
`screener cache clean` keeps membership history files in the `universes` cache directory and only prunes re-downloadable `.v2.txt` and `.json` cache entries.

A standalone timestamped market-data loader validates daily membership and historical data availability without importing strategy code.
See [Timestamped PIT market data contract](pit-market-data.md).
That path does not turn the observed snapshots below into verified effective-date history.

## Backfilling history you did not capture

`universes sync` only builds history forward from the day you start running it.
To recover history that predates that, `universes backfill` reads the Internet
Archive's crawls of the same NSE constituent CSV and turns each distinct copy
into a dated snapshot.

```bash
uv run screener universes backfill nifty500 \
  --output data/universes/nifty500_pit_snapshots.csv
```

Both commands write the same format, so the normal setup is to backfill once
and then let `sync` extend the file forward.
The backfill never touches a date the file already carries; it reports the
conflict and keeps the existing rows, because a `sync` snapshot is a first-hand
observation and an archived crawl of the same day is not.
Pass `--replace-existing` to overwrite those dates, which is what you want
after a bad backfill wrote wrong rows.

`--min-symbols` rejects a crawl that parsed into an implausibly short list.
A truncated capture would otherwise erase most of the index for the whole
window that snapshot covers, which reads as a plausible backtest result rather
than as the fetch failure it is.
It defaults to the index's own floor: 400 for the Nifty 500, 40 for the Nifty
50.

A count alone does not prove a crawl is the right document, because the archive
can serve a different list of the same length from the same path.
A crawl that keeps less than half of the previous snapshot's membership is
therefore rejected as well and reported as a warning.
A real rebalance moves tens of names out of 500, so the check only fires on a
wrong file.

### What the reconstruction can and cannot tell you

- **Eligibility starts at the recorded observation.**
  Archive observations can lag official index changes.
  Their dates alone do not prove complete, unbiased historical membership.
- **Archive observation dates are not index effective dates.** The CSV column
  may be named `effective_date`, but for archive-backed history that value is
  the crawl observation day. When a file carries both `effective_date` and an
  observation column, `effective_date` is used, so a name is never eligible
  before the reconstitution. Use `observation_date` or `snapshot_date` alone
  when the file has only crawl days. Membership windows still use those dates
  as half-open eligibility bounds; they can lag the true index reconstitution.
- **It is only as fine as the crawl cadence.**
  A membership change is dated at the first crawl that saw it.
  An addition can enter late, and a deleted name can stay eligible until the next crawl.
  This can change selections and returns; it does not establish that the removed name remained tradable.
- **Observation gaps are warned, not silently trusted.** When consecutive
  observation dates are at least `SNAPSHOT_OBSERVATION_GAP_WARN_DAYS`
  (180 calendar days) apart, or the final observation is that stale versus
  `--end`, `load_universe_selection` records warnings and appends a short note
  to the universe source string. A long unchanged membership list means
  incomplete observation coverage. It is not proof the index was static or
  wrong.
- **Check the printed dates for gaps** before trusting a window. The command
  prints every snapshot it kept with its symbol count and source URL.
- **A backtest that starts before the first snapshot trades nothing** over that
  stretch, because no name is eligible yet. The run's universe note says so
  explicitly rather than letting the gap read as a strategy result.

## Shipped `nifty500_pit`

`universes.yaml` in the repository root defines `nifty500_pit` over the committed
file `data/universes/nifty500_pit_entity.csv.gz`. It carries 14 snapshots from
2018-10 to 2026-09, against the 500 names the current NSE list reports.

That file names each security by its newest symbol, so a renamed company such as
SUVENPHAR stays one member under COHANCE.
It is built from `data/universes/nifty500_pit_snapshots.csv`, the backfill that
keeps the symbols as they were printed.
After a sync or a backfill of the snapshots, regenerate it with
`uv run python scripts/india_pit_bhavcopy.py universe`.

```bash
uv run screener backtest-rolling -m india \
  --universe nifty500_pit --universe-config universes.yaml \
  --strategy rs_breakout
```

Crawl coverage is uneven: 2018-10, 2019-02, 2020-07, then nothing until
2022-05, after which snapshots land roughly two to six months apart.
Known later gaps include 309 days (2023-04-04 to 2024-02-07) and 495 days
(2024-02-07 to 2025-06-16). Those intervals trigger the 180-day observation
coverage warning. Treat each long gap as a single frozen observed membership
rather than as resolved reconstitution history.

## Dynamic universe

Dynamic membership is ranked by average dollar volume calculated from prior
bars only and held until the next rebalance.
Dynamic universes ignore `--max-universe` in both `screen` and `backtest-rolling`, so liquidity ranking sees the complete base universe.
Membership is chosen on the first session of each rebalance period.
If the price data starts after that session, the first available bar is used instead, so membership can differ.

```bash
uv run screener backtest-rolling -m india \
  --universe dynamic --dynamic-base nifty500 \
  --universe-size 100 --universe-lookback 60 \
  --universe-rebalance monthly --strategy rs_breakout
```

## Point-in-time membership

`backtest-rolling` runs with `--point-in-time` on by default, so a US run reconstructs S&P 500 membership from the article revisions current at each quarterly sample and a symbol is a candidate only inside its own membership windows.
Pass `--no-point-in-time` to run against today's list instead.

A named universe that serves no membership history still runs, but its CAGR, Sharpe and other annual and risk metrics are hidden.
The trades, the total return and the reason are still printed.
Built-in Indian indices publish no machine-readable membership history, so this applies to them; use `nifty500_pit` for a dated Indian history.
Pass `--no-point-in-time` to accept today's list and see the metrics.
A typed `--point-in-time` fails instead.
A `--tickers` or `--universe-file` list is your own choice of names, so it keeps its metrics and is only labelled survivorship-biased.

Ranking is causal either way.
For rigorous history on a universe without one, supply dated snapshots containing removed and delisted securities.

## Custom universes

Pass a TOML, YAML, or JSON definition with `--universe-config`.

```toml
[universes.my_watchlist]
type = "static"
market = "india"
benchmark = "^NSEI"
symbols = ["NSE:RELIANCE", "NSE:TCS", "NSE:INFY"]
```

Snapshot YAML:

```yaml
universes:
  my_index:
    type: snapshots
    market: us
    benchmark: SPY
    path: my_index_members.csv
```

The CSV contains a complete constituent snapshot per effective date:

```csv
effective_date,symbol
2024-01-01,AAA
2024-01-01,BBB
2024-07-01,BBB
2024-07-01,CCC
```

Custom dynamic YAML:

```yaml
universes:
  liquid_india_100:
    type: dynamic
    market: india
    benchmark: ^NSEI
    base: nifty500
    size: 100
    lookback: 60
    rebalance: monthly
```

```bash
uv run screener backtest-rolling -m india \
  --universe liquid_india_100 \
  --universe-config universes.yaml \
  --strategy rs_breakout
```

Configuration content is hashed into the run's universe note. Unchanged input
therefore retains an auditable identity.

## Data-source limitations

- Nifty current constituents come from NSE's published index CSV files.
- Nifty historical constituents come from Internet Archive crawls of those same
  CSV files, parsed by the same code as the live fetch. NSE publishes no
  machine-readable membership history.
- S&P 500 current membership comes from the live Wikipedia constituent table.
- S&P 500 membership at a past date is reconstructed from the Wikipedia revision
  that was current on that date, read through the MediaWiki API.
  The `oldid` of that revision is recorded as the universe source, so every
  point-in-time run names the exact article revision it used.
  Revision content never changes, so parsed revisions are cached permanently.
- When no revision can be read, the loader falls back to today's members, marks
  the result as not point-in-time and warns.
  That fallback is survivorship-biased and must not be reported as a
  point-in-time result.
- A rate-limited (HTTP 429) revision request is not retried, because Wikipedia
  asks for waits that total minutes. Other failures are retried.
- An unreadable quarterly sample uses the newest membership observed in the 100
  days before it, and the run names each carried date in a warning. If a sample
  has no such membership, the whole window history is unavailable. Run again
  later to fill the gap; revisions already read stay cached.
- NSE `DUMMY*` rows, placeholders NSE lists while a demerged entity awaits
  listing, are dropped when parsing a constituent CSV. They are not tradable.
- Sensex uses the public Wikipedia constituent table because BSE does not expose
  a stable documented free constituent API.
- yfinance may lack usable prices for removed or delisted securities. Missing
  history is reported and never synthesized.
