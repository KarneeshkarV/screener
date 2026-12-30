from __future__ import annotations

import atexit
import importlib.util
import os
import shutil
import socket
import tempfile
from collections.abc import Iterable
from datetime import date
from types import SimpleNamespace


def _use_throwaway_home_before_screener_is_imported() -> None:
    home = tempfile.mkdtemp(prefix="screener-test-home-")
    atexit.register(shutil.rmtree, home, True)
    os.environ["HOME"] = home
    for name in (
        *(n for n in os.environ if n.startswith("SCREENER_")),
        "XDG_CACHE_HOME",
        "XDG_CONFIG_HOME",
        "XDG_DATA_HOME",
        "XDG_STATE_HOME",
        "TURSO_DATABASE_URL",
        "TURSO_AUTH_TOKEN",
        "FMP_API_KEY",
    ):
        if name != "SCREENER_LIVE_TESTS":
            os.environ.pop(name, None)


_use_throwaway_home_before_screener_is_imported()

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from screener import resilience  # noqa: E402
from screener.providers import FakeProvider  # noqa: E402


@pytest.fixture(autouse=True)
def _isolate_optimizer_trials_db(monkeypatch, tmp_path):
    monkeypatch.setenv(
        "SCREENER_OPTIMIZER_TRIALS_DB",
        str(tmp_path / "optimizer_trials.db"),
    )


@pytest.fixture(autouse=True)
def offline(request, monkeypatch):
    """Refuse real connections and give each test fresh provider state."""
    if "network" in request.keywords:
        yield
        return
    refused = []

    def refuse(target):
        refused.append(target)
        # Failed is not an Exception, so provider fallbacks cannot swallow it.
        pytest.fail(f"offline test tried to reach {target}")

    def local_only(original):
        def connect(sock, address):
            if sock.family != socket.AF_UNIX:
                refuse(address)
            return original(sock, address)

        return connect

    for name in ("connect", "connect_ex"):
        original = getattr(socket.socket, name)
        monkeypatch.setattr(socket.socket, name, local_only(original))
    monkeypatch.setattr(socket, "getaddrinfo", lambda host, *a, **k: refuse(host))
    # yfinance talks through libcurl, which bypasses the socket module.
    if importlib.util.find_spec("curl_cffi"):
        monkeypatch.setattr(
            "curl_cffi.requests.Session.request",
            lambda self, method, url, *a, **k: refuse(url),
        )
    # A project .env would restore the SCREENER_ settings cleared above.
    monkeypatch.setattr("screener.config._DOTENV_LOADED", True)
    # Breakers, rate limits and the holiday calendar are process-wide. Without a
    # reset, one test's simulated outage or calendar decides the next test's result.
    monkeypatch.setattr(resilience, "_BREAKERS", {})
    monkeypatch.setattr(resilience._RATE_LIMITER, "_next_allowed", {})
    monkeypatch.setitem(
        resilience.call_with_resilience.__kwdefaults__, "sleep", lambda _seconds: None
    )
    monkeypatch.setattr("screener.unusual_volume.nse_client._CALENDAR._holidays", {})
    monkeypatch.setattr("screener.backtester.data._retry_sleep", lambda _seconds: None)
    yield
    # A failure raised in a background thread never reaches the test itself.
    assert not refused, f"offline test tried to reach {refused}"


def make_bars(
    start: str = "2024-01-01",
    n: int = 60,
    open_base: float = 100.0,
    drift: float = 0.0,
    seed: int = 0,
    spikes: dict[int, dict] | None = None,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = open_base + np.cumsum(rng.normal(drift, 0.5, n))
    openp = np.concatenate(([open_base], close[:-1]))
    high = np.maximum(openp, close) + rng.uniform(0.1, 0.5, n)
    low = np.minimum(openp, close) - rng.uniform(0.1, 0.5, n)
    volume = rng.integers(10_000, 50_000, n).astype(float)
    idx = pd.bdate_range(start, periods=n)
    df = pd.DataFrame(
        {
            "open": openp,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
        },
        index=idx,
    )
    if spikes:
        for i, overrides in spikes.items():
            for k, v in overrides.items():
                df.iat[i, df.columns.get_loc(k)] = v
    return df


class StubPriceFetcher:
    def __init__(self, data: dict[str, pd.DataFrame]) -> None:
        self._data = {k: v.copy() for k, v in data.items()}

    def fetch(
        self, tickers: Iterable[str], start: date, end: date
    ) -> dict[str, pd.DataFrame]:
        out: dict[str, pd.DataFrame] = {}
        s = pd.Timestamp(start)
        e = pd.Timestamp(end)
        for t in tickers:
            frame = self._data.get(t, pd.DataFrame())
            if frame.empty:
                out[t] = frame
                continue
            out[t] = frame.loc[(frame.index >= s) & (frame.index <= e)]
        return out


@pytest.fixture
def stub_fetcher_factory():
    def _make(data: dict[str, pd.DataFrame]) -> StubPriceFetcher:
        return StubPriceFetcher(data)

    return _make


@pytest.fixture
def fake_provider():

    def _make() -> FakeProvider:
        return FakeProvider()

    return _make


@pytest.fixture
def nifty50_symbols(monkeypatch, tmp_path):
    from screener import universes

    symbols = [f"STOCK{i}" for i in range(50)]

    def get_csv(url, **kwargs):
        assert url.endswith("/ind_nifty50list.csv")
        return SimpleNamespace(text="Symbol\n" + "\n".join(symbols))

    monkeypatch.setattr(universes, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(universes, "_checked_get", get_csv)
    return symbols
