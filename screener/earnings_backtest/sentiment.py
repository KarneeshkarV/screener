from __future__ import annotations

import logging
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, cast

from screener import _optional
from screener.backtester.data import _configure_yfinance, call_yfinance_with_timeout
from screener.cache import cached_json_call
from screener.earnings_backtest.common import SENTIMENT_CACHE_DAYS, jsonable

if TYPE_CHECKING:
    import yfinance as yf
else:
    yf = _optional.load("yfinance")

logger = logging.getLogger(__name__)


def _cached_sentiment(
    namespace: str, key: str | tuple[str, str], fetch: Callable[[], dict | None]
) -> dict | None:
    try:
        return cached_json_call(
            namespace,
            key,
            ttl_seconds=SENTIMENT_CACHE_DAYS * 86_400,
            refresh=False,
            fetch=fetch,
            best_effort_write=True,
        )
    except Exception as exc:
        logger.debug(
            "sentiment_fetch_failed",
            extra={"provider": namespace, "key": key, "error": str(exc)},
        )
        return None


def fetch_analyst_sentiment(ticker: str, market: str = "us") -> dict | None:
    if market == "india":
        return None

    def _fetch() -> dict | None:
        _configure_yfinance()

        def _request() -> dict | None:
            t = yf.Ticker(ticker)
            ud = t.upgrades_downgrades
            if ud is None or ud.empty:
                return None

            if "Action" in ud.columns:
                counts = ud["Action"].value_counts().to_dict()
                upgrades = counts.get("up", 0) + 0.5 * counts.get("reit", 0)
                downgrades = counts.get("down", 0)
            elif "ToGrade" in ud.columns:
                bullish = {"Strong Buy", "Buy", "Outperform", "Overweight"}
                bearish = {"Sell", "Strong Sell", "Underperform", "Underweight"}
                grades = ud["ToGrade"].value_counts().to_dict()
                upgrades = sum(grades.get(g, 0) for g in bullish)
                downgrades = sum(grades.get(g, 0) for g in bearish)
                counts = {str(k): int(v) for k, v in grades.items()}
            else:
                return None
            result = {
                "upgrades": upgrades,
                "downgrades": downgrades,
                "net": upgrades - downgrades,
                "grade_counts": counts if "Action" in ud.columns else {},
            }
            return cast("dict[Any, Any] | None", jsonable(result))

        return call_yfinance_with_timeout(_request)

    return _cached_sentiment("analyst", (market, ticker), _fetch)
