from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, TypeVar, cast

from screener.cache import (
    FrameWithMeta as FrameWithMeta,
)
from screener.cache import (
    cache_path,
    cached_frame_call,
    cached_frame_meta_call,
    cached_json_call,
    read_frame,
    read_frame_meta,
    read_json,
    stable_key,
)
from screener.resilience import RetryConfig, call_with_resilience

if TYPE_CHECKING:
    import pandas as pd


T = TypeVar("T")
LOG = logging.getLogger(__name__)

Kind = Literal["json", "frame", "frame_meta"]


class _Unset: ...


_UNSET = _Unset()
_FETCH_FAILED = object()
_MISSING = object()


class _ProviderFetchFailed(RuntimeError): ...


class StaleDataError(RuntimeError):
    """Raised in strict mode when a fetch fails and stale cache is refused.

    The default ``CachedProvider`` behaviour trades freshness for availability:
    a failed live fetch silently serves an arbitrarily old cached payload. That
    is right for display paths and wrong for callers whose downstream math must
    be able to say "this data is no older than the TTL". Those callers opt into
    strict mode and get this error instead of old data.
    """


@dataclass(frozen=True)
class ProviderSpec:
    provider: str
    namespace: str
    ttl_seconds: float | None
    kind: Kind = "json"


class CachedProvider:
    def __init__(self, spec: ProviderSpec) -> None:
        self.spec = spec

    def fetch(
        self,
        key_parts: Any,
        fetch_fn: Callable[[], T],
        *,
        refresh: bool = False,
        fallback: T = None,  # type: ignore[assignment]
        ttl_seconds: float | None | _Unset = _UNSET,
        operation: str | None = None,
        retry: RetryConfig | None = None,
        strict: bool = False,
    ) -> T:
        ttl = self.spec.ttl_seconds if isinstance(ttl_seconds, _Unset) else ttl_seconds
        op = operation or self.spec.namespace

        def resilient() -> T:
            result = call_with_resilience(
                self.spec.provider,
                op,
                fetch_fn,
                fallback=_FETCH_FAILED,
                retry=retry,
            )
            if result is _FETCH_FAILED:
                raise _ProviderFetchFailed
            return cast(T, result)

        try:
            if self.spec.kind == "frame_meta":
                return cast(
                    T,
                    cached_frame_meta_call(
                        self.spec.namespace,
                        key_parts,
                        ttl_seconds=ttl,
                        refresh=refresh,
                        fetch=cast("Callable[[], FrameWithMeta]", resilient),
                    ),
                )
            if self.spec.kind == "frame":
                return cast(
                    T,
                    cached_frame_call(
                        self.spec.namespace,
                        key_parts,
                        ttl_seconds=ttl,
                        refresh=refresh,
                        fetch=cast("Callable[[], pd.DataFrame]", resilient),
                    ),
                )
            return cached_json_call(
                self.spec.namespace,
                key_parts,
                ttl_seconds=ttl,
                refresh=refresh,
                fetch=resilient,
            )
        except _ProviderFetchFailed:
            if strict:
                raise StaleDataError(
                    f"{self.spec.provider} fetch failed for {op}; strict mode "
                    f"refuses to serve stale {self.spec.namespace} cache data"
                ) from None
            stale = self._read_stale(key_parts)
            if stale is not _MISSING:
                LOG.warning(
                    "Serving stale %s cache data due to %s provider failure",
                    self.spec.namespace,
                    self.spec.provider,
                )
                return cast(T, stale)
            return fallback

    def _read_stale(self, key_parts: Any) -> Any:
        if self.spec.kind == "frame_meta":
            entry = read_frame_meta(self.spec.namespace, key_parts)
            return _MISSING if entry is None else entry
        path = cache_path(
            self.spec.namespace,
            stable_key(key_parts),
            "parquet" if self.spec.kind == "frame" else "json",
        )
        if self.spec.kind == "frame":
            frame = read_frame(path)
            return _MISSING if frame is None else frame
        return read_json(path, default=_MISSING)


class FakeProvider:
    def __init__(self, spec: ProviderSpec | None = None) -> None:
        self.spec = spec
        self.calls: list[tuple[Any, bool]] = []

    def fetch(
        self,
        key_parts: Any,
        fetch_fn: Callable[[], T],
        *,
        refresh: bool = False,
        fallback: T = None,  # type: ignore[assignment]
        ttl_seconds: Any = None,
        operation: str | None = None,
        retry: RetryConfig | None = None,
        strict: bool = False,
    ) -> T:
        self.calls.append((key_parts, refresh))
        try:
            return fetch_fn()
        except Exception:
            if strict:
                raise StaleDataError(
                    "fetch failed; strict mode refuses stale data"
                ) from None
            return fallback


__all__ = [
    "CachedProvider",
    "FakeProvider",
    "FrameWithMeta",
    "ProviderSpec",
    "StaleDataError",
]
