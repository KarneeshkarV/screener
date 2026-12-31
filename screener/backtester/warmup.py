from __future__ import annotations

import numpy as np

from screener.backtester.metrics import periods_per_year_for_interval


def _warmup_days_for_interval(lookback: int, interval: str) -> int:
    warmup_bars = lookback * 3 + 30
    if interval == "1d":
        return max(warmup_bars, 365)
    bars_per_day = max(periods_per_year_for_interval(interval) // 252, 1)
    return int(np.ceil(warmup_bars / bars_per_day) * 1.6) + 5


CALENDAR_DAYS_PER_SESSION = 1.5
HISTORY_MARGIN_DAYS = 10


def _history_days_for_interval(history_bars: int, interval: str) -> int:
    bars_per_day = max(periods_per_year_for_interval(interval) // 252, 1)
    sessions = np.ceil(history_bars / bars_per_day)
    return int(np.ceil(sessions * CALENDAR_DAYS_PER_SESSION)) + HISTORY_MARGIN_DAYS
