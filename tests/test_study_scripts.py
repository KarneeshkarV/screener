import json
from datetime import date, datetime
from pathlib import Path

import numpy as np

from scripts import run_nifty500_pit_strategy_sweep as sweep


def test_study_serialization_preserves_snapshot_types():
    value = {
        1: (np.int64(2), np.float32("inf"), float("nan"), {"X"}),
        "dates": [date(2024, 1, 1), datetime(2024, 2, 1, 10, 30)],
        "path": Path("data.csv"),
    }
    assert json.loads(json.dumps(sweep.jsonable(value), allow_nan=False)) == {
        "1": [2, None, None, "{'X'}"],
        "dates": ["2024-01-01", "2024-02-01T10:30:00"],
        "path": "data.csv",
    }
