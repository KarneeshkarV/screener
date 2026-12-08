from __future__ import annotations

import contextlib
import logging
import os
import sys
import threading
from collections.abc import Iterator
from typing import Any

import structlog

_CONFIGURED = False
_CONFIGURED_EXPLICITLY = False


def configure_logging(
    level: str = "INFO", *, json: bool | None = None, _implicit: bool = False
) -> None:
    global _CONFIGURED, _CONFIGURED_EXPLICITLY
    if _CONFIGURED_EXPLICITLY or (_CONFIGURED and _implicit):
        return

    use_json = json if json is not None else os.environ.get("SCREENER_LOG_JSON") == "1"

    log_level = getattr(logging, level.upper(), logging.INFO)
    logging.basicConfig(
        format="%(message)s",
        stream=sys.stderr,
        level=log_level,
        force=True,
    )

    shared_processors: list[Any] = [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_logger_name,
        structlog.stdlib.add_log_level,
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
    ]

    renderer: Any
    if use_json:
        renderer = structlog.processors.JSONRenderer()
    else:
        renderer = structlog.dev.ConsoleRenderer(colors=sys.stderr.isatty())

    structlog.configure(
        processors=[*shared_processors, renderer],
        wrapper_class=structlog.make_filtering_bound_logger(log_level),
        logger_factory=structlog.stdlib.LoggerFactory(),
        # Safe alongside reconfiguration: get_logger returns a lazy proxy that
        # binds (and only then caches) on first *use*, which comes after the
        # CLI has had its say.
        cache_logger_on_first_use=True,
    )

    _CONFIGURED = True
    _CONFIGURED_EXPLICITLY = not _implicit


YFINANCE_DEBUG_HINT = "re-run with `screener --log-level DEBUG <command>` to see them"


class _YfinanceSuppressor(logging.Filter):
    def __init__(self) -> None:
        super().__init__()
        self.count = 0
        self._lock = threading.Lock()

    def filter(self, record: logging.LogRecord) -> bool:
        if record.levelno >= logging.CRITICAL:
            return True
        if record.levelno >= logging.WARNING:
            with self._lock:
                self.count += 1
        return False


@contextlib.contextmanager
def suppressed_yfinance_errors() -> Iterator[None]:
    logger = logging.getLogger("yfinance")
    if logging.getLogger().getEffectiveLevel() <= logging.DEBUG:
        yield
        return
    suppressor = _YfinanceSuppressor()
    logger.addFilter(suppressor)
    try:
        yield
    finally:
        logger.removeFilter(suppressor)
        if suppressor.count:
            get_logger(__name__).warning(
                "yfinance.messages_suppressed",
                count=suppressor.count,
                hint=YFINANCE_DEBUG_HINT,
            )


def get_logger(name: str | None = None) -> Any:
    if not _CONFIGURED:
        configure_logging(_implicit=True)
    return structlog.get_logger(name)
