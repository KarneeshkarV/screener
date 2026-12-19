"""Shared bootstrap draws for synchronized series of bar returns."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import numpy as np

BootstrapMethod = Literal["circular", "stationary"]
DEFAULT_BLOCKS = (5, 20, 60)


def validate_block_options(method: BootstrapMethod, blocks: Sequence[int]) -> None:
    if method not in ("circular", "stationary"):
        raise ValueError("bootstrap method must be circular or stationary")
    if any(type(block) is not int or block < 1 for block in blocks):
        raise ValueError("sensitivity blocks must be positive integers")
    if len(set(blocks)) != len(blocks):
        raise ValueError("sensitivity blocks must be unique")


def sample_return_indices(
    rng: np.random.Generator, *, n: int, rows: int, block: int, method: BootstrapMethod
) -> np.ndarray:
    """Draw rows of n indices. A row applies to every series on the same calendar."""
    if not 0 < block < n:
        raise ValueError(
            f"block must be shorter than the {n} resampled bars and positive"
        )
    validate_block_options(method, ())
    if method == "circular" or block == 1:
        starts = rng.integers(0, n, size=(rows, -(-n // block)))
        indices = (starts[:, :, None] + np.arange(block)).reshape(rows, -1)[:, :n]
        return indices % n

    # Each pair belongs to one bar in one path, independent of the chunk size.
    # After a uniform start, continue cyclically until a geometric restart.
    draws = rng.random((rows, n, 2))
    columns = np.arange(n)
    restart = draws[:, :, 0] < (1.0 / block)
    latest = np.maximum.accumulate(np.where(restart, columns, 0), axis=1)
    start = (np.take_along_axis(draws[:, :, 1], latest, axis=1) * n).astype(np.intp)
    return (start + columns - latest) % n
