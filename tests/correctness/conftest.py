from __future__ import annotations

import os

import pytest


def pytest_collection_modifyitems(config, items):
    if os.environ.get("SCREENER_LIVE_TESTS") == "1":
        return
    skip = pytest.mark.skip(
        reason="set SCREENER_LIVE_TESTS=1 to run live network tests"
    )
    for item in items:
        if "network" in item.keywords:
            item.add_marker(skip)
