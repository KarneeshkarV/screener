"""Opt-in pytest plugin for the CI matrix. Local runs collect the full suite."""

import os
from pathlib import Path


def pytest_collection_modifyitems(config, items):
    index = int(os.environ["SHARD_INDEX"])
    count = int(os.environ["SHARD_COUNT"])
    if count < 2 or not 0 <= index < count:
        raise ValueError(f"Invalid shard {index} of {count}")

    # The final job compares collection order so differences cannot skip tests.
    Path(f"collection.{index}").write_text(
        "\n".join(item.nodeid for item in items), encoding="utf-8"
    )

    # The reconciliation module checks its shared sweep_record after every
    # strategy has run. Splitting it silently skips the non-vacuity assertion.
    reconciliation, independent = [], []
    for item in items:
        if item.path.name == "test_screen_backtest_reconciliation.py":
            reconciliation.append(item)
        else:
            independent.append(item)

    selected = reconciliation if index == 0 else independent[index - 1 :: count - 1]
    selected_set = set(selected)
    config.hook.pytest_deselected(items=[i for i in items if i not in selected_set])
    items[:] = selected
