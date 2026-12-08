from __future__ import annotations

import numpy as np
import pytest


def require_talib():
    return pytest.importorskip("talib")


def finite_tail_mask(*arrays: np.ndarray, start: int) -> np.ndarray:
    length = len(arrays[0])
    mask = np.arange(length) >= start
    for a in arrays:
        mask &= np.isfinite(np.asarray(a, dtype=float))
    return mask
