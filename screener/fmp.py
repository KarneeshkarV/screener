from __future__ import annotations

import json
import os
import urllib.parse
import urllib.request
from collections.abc import Mapping
from typing import Any, Protocol

from screener.config import load_env_file


class HttpResponse(Protocol):
    def raise_for_status(self) -> Any: ...

    def json(self) -> Any: ...


class HttpSession(Protocol):
    def get(
        self, url: str, *, headers: Mapping[str, str], timeout: float
    ) -> HttpResponse: ...


FMP_V3_BASE_URL = "https://financialmodelingprep.com/api/v3"
FMP_V4_BASE_URL = "https://financialmodelingprep.com/api/v4"

DEFAULT_HEADERS: Mapping[str, str] = {
    "User-Agent": "Mozilla/5.0 (compatible; screener-cli/1.0)"
}

DEFAULT_TIMEOUT = 20.0


def resolve_api_key() -> str | None:
    key = os.environ.get("FMP_API_KEY")
    if key:
        return key
    load_env_file()
    return os.environ.get("FMP_API_KEY")


def request_json(
    url: str,
    *,
    headers: Mapping[str, str] = DEFAULT_HEADERS,
    timeout: float = DEFAULT_TIMEOUT,
    session: HttpSession | None = None,
) -> Any:
    if session is not None:
        response = session.get(url, headers=dict(headers), timeout=timeout)
        response.raise_for_status()
        return response.json()
    req = urllib.request.Request(url, headers=dict(headers))
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", "ignore"))


class FmpClient:
    def __init__(
        self,
        api_key: str,
        *,
        base_url: str = FMP_V3_BASE_URL,
        headers: Mapping[str, str] | None = None,
        timeout: float = DEFAULT_TIMEOUT,
        session: HttpSession | None = None,
    ) -> None:
        self.api_key = api_key
        self.base_url = base_url
        self.headers: dict[str, str] = (
            dict(headers) if headers is not None else dict(DEFAULT_HEADERS)
        )
        self.timeout = timeout
        self.session = session

    def get(self, path: str, params: Mapping[str, Any] | None = None) -> Any:
        query = urllib.parse.urlencode({**dict(params or {}), "apikey": self.api_key})
        url = f"{self.base_url}/{path}?{query}"
        if self.session is None:
            return request_json(url, headers=self.headers, timeout=self.timeout)
        return request_json(
            url, headers=self.headers, timeout=self.timeout, session=self.session
        )


__all__ = [
    "DEFAULT_HEADERS",
    "DEFAULT_TIMEOUT",
    "FMP_V3_BASE_URL",
    "FMP_V4_BASE_URL",
    "FmpClient",
    "HttpResponse",
    "HttpSession",
    "request_json",
    "resolve_api_key",
]
