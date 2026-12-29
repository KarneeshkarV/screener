"""Opt-in pytest plugin for the CI matrix. Local runs collect the full suite.

Each shard imports and collects only its own files. Whole files move together, so
module fixtures and cross-test assertions stay on one runner.
"""

import os
from pathlib import Path

# Measured seconds for the slowest files. A stale number costs balance, never
# coverage.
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
OTHER_FILE_SECONDS = 0.35


def is_test_file(name: str) -> bool:
    """Match pytest's default python_files patterns."""
    return name.endswith(".py") and (
        name.startswith("test_") or name.endswith("_test.py")
    )


def assign_shards(files: list[str], count: int) -> list[list[str]]:
    """Give each file, slowest first, to the shard with the least work so far."""
    shards: list[list[str]] = [[] for _ in range(count)]
    load = [0.0] * count
    cost = {file: SLOW_FILES.get(Path(file).name, OTHER_FILE_SECONDS) for file in files}
    for file in sorted(files, key=lambda f: (-cost[f], f)):
        target = load.index(min(load))
        shards[target].append(file)
        load[target] += cost[file]
    return shards


def pytest_configure(config):
    index = int(os.environ["SHARD_INDEX"])
    count = int(os.environ["SHARD_COUNT"])
    if count < 1 or not 0 <= index < count:
        raise ValueError(f"Invalid shard {index} of {count}")
    root = config.rootpath
    files = [
        str(path.relative_to(root))
        for path in (root / "tests").rglob("*.py")
        if is_test_file(path.name)
    ]
    mine = assign_shards(files, count)[index]
    if not mine:  # No arguments would make pytest run the whole suite.
        raise ValueError(f"Shard {index} of {count} has no files")
    config.args[:] = mine


def pytest_deselected(items):
    raise ValueError(f"CI must run every test, but {len(items)} were deselected")


def pytest_collection_finish(session):
    # The final job checks that every test file contributed tests to some shard.
    files = sorted({item.nodeid.split("::")[0] for item in session.items})
    Path(f"files.{os.environ['SHARD_INDEX']}").write_text(
        "\n".join(files) + "\n", encoding="utf-8"
    )
