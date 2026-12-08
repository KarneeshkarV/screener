from __future__ import annotations

import numpy as np

from screener.indicators.registry import indicator


@indicator("rma")
def rma(x: np.ndarray, n: int) -> np.ndarray:
    values = np.asarray(x, dtype=np.float64)
    if values.ndim > 1:
        return _rma_panel(values, n)
    out = np.full(len(values), np.nan)
    observed = np.flatnonzero(~np.isnan(values))
    if observed.size < n:
        return out
    seed_at = observed[n - 1]
    out[seed_at] = np.mean(values[observed[:n]])
    alpha = 1.0 / n
    for i in range(seed_at + 1, len(values)):
        out[i] = alpha * values[i] + (1 - alpha) * out[i - 1]
    return out


def _rma_panel(values: np.ndarray, n: int) -> np.ndarray:
    out = np.full(values.shape, np.nan, dtype=np.float64)
    observed = ~np.isnan(values)
    ranks = np.cumsum(observed, axis=0)
    seed_rows = observed & (ranks == n)
    if not seed_rows.any():
        return out

    gathered_rows, gathered_columns = np.nonzero(observed & (ranks <= n))
    gathered = np.full((values.shape[1], n), np.nan, dtype=np.float64)
    gathered[gathered_columns, ranks[gathered_rows, gathered_columns] - 1] = values[
        gathered_rows, gathered_columns
    ]
    out[seed_rows] = gathered.mean(axis=1)[np.nonzero(seed_rows)[1]]

    alpha = 1.0 / n
    first_seed = int(np.argmax(seed_rows.any(axis=1)))
    for i in range(first_seed + 1, values.shape[0]):
        np.copyto(
            out[i],
            alpha * values[i] + (1.0 - alpha) * out[i - 1],
            where=np.isnan(out[i]),
        )
    return out
