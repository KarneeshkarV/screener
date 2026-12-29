"""Opt-in pytest plugin for the CI matrix. Local runs collect the full suite.

Each shard imports and collects only its own files. Whole files move together, so
module fixtures and cross-test assertions stay on one runner.
"""

import os
from pathlib import Path

# Rough seconds for the files that dominate the suite. Everything else is treated
# as DEFAULT_SECONDS. A stale number costs balance, never coverage.
SLOW_FILES = {
    "test_backtest_audit.py": 25,
    "test_screen_backtest_reconciliation.py": 22,
    "test_backtest_audit_future_prices.py": 14,
    "test_sector_rotation_global_cli.py": 8,
    "test_optimizer_regressions.py": 7,
    "test_optimizer_correctness_fixes.py": 5,
    "test_research_report.py": 4,
    "test_rs_breakout.py": 3,
    "test_sector_rotation.py": 2,
    "test_price_cache_split_rescale.py": 2,
    "test_optimization.py": 2,
}
DEFAULT_SECONDS = 0.25


def assign_shards(files: list[str], count: int) -> list[list[str]]:
    """Give each file, slowest first, to the shard with the least work so far."""
    shards: list[list[str]] = [[] for _ in range(count)]
    load = [0.0] * count
    weight = {f: SLOW_FILES.get(Path(f).name, DEFAULT_SECONDS) for f in files}
    for file in sorted(files, key=lambda f: (-weight[f], f)):
        target = load.index(min(load))
        shards[target].append(file)
        load[target] += weight[file]
    return shards


def pytest_configure(config):
    index = int(os.environ["SHARD_INDEX"])
    count = int(os.environ["SHARD_COUNT"])
    if count < 1 or not 0 <= index < count:
        raise ValueError(f"Invalid shard {index} of {count}")
    root = config.rootpath
    files = [str(p.relative_to(root)) for p in (root / "tests").rglob("test_*.py")]
    mine = assign_shards(files, count)[index]
    # The final job checks that the shards together ran every test file.
    Path(f"files.{index}").write_text("\n".join(mine) + "\n", encoding="utf-8")
    config.args[:] = mine
