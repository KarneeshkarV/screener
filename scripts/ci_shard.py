"""Opt-in pytest plugin for the CI matrix. Local runs collect the full suite."""

import os
from pathlib import Path


def pytest_collection_modifyitems(config, items):
    index = int(os.environ["SHARD_INDEX"])
    count = int(os.environ["SHARD_COUNT"])
    if not 0 <= index < count:
        raise ValueError(f"Invalid shard {index} of {count}")

    # Striding spreads expensive parametrized tests across runners. The final
    # job compares collection order so differences cannot silently skip tests.
    Path(f"collection.{index}").write_text(
        "\n".join(item.nodeid for item in items), encoding="utf-8"
    )
    excluded = [item for i, item in enumerate(items) if i % count != index]
    config.hook.pytest_deselected(items=excluded)
    items[:] = items[index::count]
