"""JSON conversion for standalone study reports and their replay snapshots."""

import math
from datetime import date
from typing import Any


def jsonable(value: Any, *, convert_sets: bool = False) -> Any:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, date):
        return value.isoformat()
    if hasattr(value, "item"):
        try:
            return jsonable(value.item(), convert_sets=convert_sets)
        except (ValueError, AttributeError):
            return str(value)
    if isinstance(value, dict):
        return {
            str(k): jsonable(v, convert_sets=convert_sets) for k, v in value.items()
        }
    if isinstance(value, (list, tuple)) or (convert_sets and isinstance(value, set)):
        return [jsonable(v, convert_sets=convert_sets) for v in value]
    return str(value)
