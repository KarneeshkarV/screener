# ADR 0007: Metadata-aware cache reads and boundary drawdown duration

## Status

Accepted.
Records the reasons behind commit `2776bb3`.

## Decision

The fast Arrow-to-pandas cache reader previously rebuilt time-zone-aware indexes from raw UTC buffers without restoring the time zone.
A daily India bar saved at midnight on 2024-01-02 reloaded as 2024-01-01.
That reader also turned nullable numeric types into NumPy types, turned numeric column labels into strings, and treated any index name starting with `__index_level_` as unnamed.

The fast path in `screener/backtester/price_cache.py` now handles only string column labels, ordinary numeric types, and a naive datetime index.
All other schemas fall back to Arrow's metadata-aware `to_pandas()` before canonical timestamp normalization.
The fast path restores the index name from pandas metadata and strips only the reserved `__index_level_0__` placeholder.
Daily frames keep the local calendar date, while intraday frames use naive UTC.

In `screener/backtester/metrics.py`, drawdown duration previously read a pandas timestamp for every bar.
`_max_drawdown_duration_days` now finds running peaks with NumPy and subtracts timestamps only at drawdown boundaries.
Equal highs reset the peak.
A completed drawdown includes its recovery bar, and an open drawdown ends at the last bar.
Non-finite equity, unordered timestamps, or missing timestamps keep the scalar path.

## Consequences

Non-standard cached frames pay the slower `to_pandas()` conversion cost instead of silently shifting dates or types.
Long equity curves compute drawdown duration without per-bar timestamp indexing.
Run `uv run python scripts/benchmark_drawdown_duration.py` to verify equality against the scalar implementation before reporting timing.
Regression coverage lives in `tests/test_price_cache_read.py` and `tests/correctness/test_risk_free_and_calendar_metrics.py`.
