# Replaying ten years of Indian sector rotation

The workload runs the Click command for all 113 groups in the bundled Indian catalogue through 2026-12-11, with the Nifty 50 as benchmark.
It uses the command's price fetcher injection point to read a snapshot of the server's real Parquet files.
Each timed process imports the command, reads the catalogue and prices from disk, computes the full ranking and daily curves, and writes summary and member CSVs.
The harness also captures the unrounded float array, dates, group order and warnings, then compares every file byte for byte against the first baseline.
Snapshot creation, lock wait and file comparison are outside the timer.
The comparison excludes live provider latency, the top-level CLI dispatcher and optional HTML rendering.

## Why it changed

The original daily loop at `db63df3:screener/sector_rotation/analysis.py:88` aligned pandas labels and built Series for each trading day.
The new loop prices a month of fixed holdings in one NumPy operation and carries the unscaled final value into the next rebalance.
A contiguous row reduction preserves the original per-session summation order.
It still stops at the first unpriced holding or coverage failure.
The second cost was in `_missing_benchmark_sessions` at line 38, which rebuilt normalized price and volume histories and boxed dates into Python sets for each group, twice on a typical fetch.
The command now builds one trading calendar and one normalized close series per distinct member, reused during fallback checks and valuation.

## Reproduction

Run from this worktree on the shared server with the existing environment.
The snapshot fingerprint changes if the local cache changes.
The command removes only its own temporary directory.

```bash
export UV_PROJECT_ENVIRONMENT="$HOME/projects/screener_main/screener/.venv"
unset UV_NO_SYNC
flock /tmp/screener-heavy.lock nice -n 15 ionice -c3 bash <<'REPLAY'
set -eu
export UV_PYTHON=/usr/bin/python3.11 OPENBLAS_NUM_THREADS=1
root=$PWD
env_dir=${UV_PROJECT_ENVIRONMENT:-$root/.venv}
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
mkdir "$tmp/old" "$tmp/prices"
git archive db63df3 screener | tar -x -C "$tmp/old"
cd "$tmp"
cat > replay.py <<'PY'
from pathlib import Path
from shutil import copyfile
import sys
import numpy as np
import pandas as pd
from screener.commands import sector_rotation as command
from screener.sector_rotation.catalogue import load_sector_catalogue
from screener.symbols import tv_to_yf

if sys.argv[1:] == ["snapshot"]:
    names = {tv_to_yf(t, "india") for g in load_sector_catalogue().groups for t in g.members}
    for t in sorted(names | {"^NSEI"}):
        src = Path.home() / f".screener/prices/{t}__full_turnover_v4.parquet"
        if src.exists():
            copyfile(src, Path("prices") / f"{t}.parquet")
    sys.exit()

class Prices:
    def fetch(self, tickers, start, end):
        return {t: pd.read_parquet(p).loc[str(start):str(end)] for t in tickers
                if (p := Path("../prices") / f"{t}.parquet").exists()}

fetch = command.fetch_sector_rotation
def capture(*args, **kwargs):
    result = fetch(*args, **kwargs)
    result.curves.index.to_frame(index=False).to_csv("dates.csv", index=False)
    Path("columns").write_text(repr(list(result.curves)))
    np.save("curves.npy", result.curves.to_numpy())
    return result

command.fetch_sector_rotation = capture
command.sector_rotation.main(obj=Prices())
PY
export PYTHONPATH="$tmp/old"
uv run --no-project --python "$env_dir/bin/python" python replay.py snapshot
sha256sum prices/* | sha256sum
for run in old1 new1 old2 new2 old3 new3; do
    case "$run" in old*) export PYTHONPATH="$tmp/old";; new*) export PYTHONPATH="$root";; esac
    mkdir "$run"
    (cd "$run" && /usr/bin/time -o ../"$run.time" -f '%e %U %S %M' \
        uv run --no-project --python "$env_dir/bin/python" python ../replay.py \
        --period 10y --as-of 2026-12-11 --benchmark '^NSEI' --csv --members-csv members.csv \
        >summary.csv 2>warnings)
    echo "$run $(cat "$run.time")"
    diff -qr old1 "$run"
done
wc -l old1/*.csv
sha256sum old1/*
REPLAY
```

## Measurements

Each row gives elapsed seconds, user CPU seconds, system CPU seconds and maximum resident memory in KiB.
The first hash fingerprints the input manifest and the last six identify the baseline outputs.
All comparisons passed for 113 groups, 439 member rows and 2,472 dates with 114 curves including the benchmark.
The original data warnings remained, including 15 unavailable tickers, 57 unranked groups, four missing benchmark dates and survivorship bias.

```text
7692310d7dc329e5fbc5e674260e9b148911e09859957be0c3eaec294aeec394  -
old1 25.18 25.37 0.26 437684
new1 1.94 2.13 0.28 478056
old2 25.34 25.55 0.26 433784
new2 1.92 2.14 0.27 496072
old3 24.81 25.01 0.30 448700
new3 2.01 2.20 0.30 483192
  2473 old1/dates.csv
   440 old1/members.csv
   114 old1/summary.csv
  3027 total
5435c6c6c0c5f29dba1308b36fecc2b132422f11be0b24ead4061bee84bf71d5  old1/columns
1d0d5dccc8336c8b4d6108f6632ffd19102c81997fda96873ffa911126d34c0e  old1/curves.npy
39d5298b1f7c7fd5e520fcd72b55aaabd27b60e2bed50d98b22cf7defce93d41  old1/dates.csv
90fd774c0a64cfd051e0514d948461e5cd3feda34b343980714d8662b8599972  old1/members.csv
55f57292ecdd47663f6f9af21754624b262892f4232346eff925cb98aad17de1  old1/summary.csv
deefdf55f38e55ae332018e1715013d2d67977ec375189de048811f87579b530  old1/warnings
```

Median wall time fell from 25.18 s to 1.94 s, a 12.97× speedup truncated to two decimals.
Median CPU time (user plus system for each run) fell from 25.63 s to 2.41 s, a 10.63× speedup.
Median peak RSS rose from 437,684 to 483,192 KiB.
Retaining normalized series for reuse costs memory.
Short windows and slow remote downloads will reduce the end-to-end speedup.

## Exploratory runs

The initial 26-group ten-year run took 10.30 s wall, 9.98 s user and 0.22 s system.
A two-year cProfile run on those groups took 7.72 s wall, 6.96 s user and 0.45 s system.
Of 7.451 s under cProfile, basket construction took 4.076 s and two benchmark calendar checks took 1.093 s.
The 753 calls to normalize closes took 1.109 s, overlapping those checks.

The following exploratory full-catalogue runs read the local files directly and wrote the two CSVs without the extra curve capture.
They are separate from the alternating comparison.
The first basket-only measurement coincided with severe memory pressure.
One intermediate build attempted to mutate a read-only pandas array, which was fixed before the final comparison.

| Version | Wall s | User s | System s | Peak KiB |
|---|---:|---:|---:|---:|
| Baseline | 26.15 | 25.73 | 0.62 | 358356 |
| Monthly basket during memory pressure | 633.08 | 7.76 | 409.96 | 398620 |
| Monthly basket repeat | 7.58 | 7.42 | 0.36 | 443892 |
| Intermediate calendar build, failed | 1.18 | 1.41 | 0.26 | 445224 |
| Monthly basket and shared histories | 2.03 | 2.26 | 0.28 | 486876 |
