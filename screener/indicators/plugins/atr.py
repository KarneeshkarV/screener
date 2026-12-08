from __future__ import annotations

import numpy as np

from screener.indicators.plugins.rma import rma
from screener.indicators.registry import indicator


@indicator("atr")
def atr(
    high: np.ndarray, low: np.ndarray, close: np.ndarray, n: int = 14
) -> np.ndarray:
    close = np.asarray(close, dtype=np.float64)
    prev_close = np.concatenate((close[:1], close[:-1]), axis=0)
    prev_close = np.where(np.isnan(prev_close), close, prev_close)
    tr = np.maximum.reduce(
        [
            high - low,
            np.abs(high - prev_close),
            np.abs(low - prev_close),
        ]
    )
    return rma(tr, n)
