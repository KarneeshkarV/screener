from __future__ import annotations

import os
import time
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pandas as pd
import pytest

from screener import cache


def test_stable_key_is_deterministic_for_dict_order():
    a = cache.stable_key({"b": 2, "a": 1})
    b = cache.stable_key({"a": 1, "b": 2})
    assert a == b


def test_parse_ttl_suffixes():
    assert cache.parse_ttl("30s") == 30
    assert cache.parse_ttl("15m") == 900
    assert cache.parse_ttl("2h") == 7200
    assert cache.parse_ttl("1d") == 86400
    assert cache.parse_ttl("off") is None


def test_cached_frame_call_reuses_fresh_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(cache, "CACHE_ROOT", tmp_path)
    calls = {"count": 0}

    def fetch() -> pd.DataFrame:
        calls["count"] += 1
        return pd.DataFrame({"symbol": ["AAA"], "value": [1.0]})

    first = cache.cached_frame_call(
        "frames",
        ("same",),
        ttl_seconds=60,
        refresh=False,
        fetch=fetch,
    )
    second = cache.cached_frame_call(
        "frames",
        ("same",),
        ttl_seconds=60,
        refresh=False,
        fetch=fetch,
    )

    assert calls["count"] == 1
    assert first.equals(second)


def test_cached_json_write_errors_propagate_by_default(tmp_path, monkeypatch):
    monkeypatch.setattr(cache, "CACHE_ROOT", tmp_path)

    def full_disk(*args):
        raise OSError("disk full")

    monkeypatch.setattr(cache, "write_json", full_disk)
    with pytest.raises(OSError, match="disk full"):
        cache.cached_json_call("test", "key", ttl_seconds=60, refresh=False, fetch=dict)


def test_is_fresh_honors_ttl(tmp_path):
    path = tmp_path / "item.json"
    path.write_text("{}")
    now = time.time()
    assert cache.is_fresh(path, 60, now=now)
    os.utime(path, (now - 120, now - 120))
    assert not cache.is_fresh(path, 60, now=now)


@pytest.mark.parametrize("kind", ["json", "parquet"])
def test_concurrent_cache_writes_use_distinct_temporary_files(
    tmp_path, monkeypatch, kind
):
    path = tmp_path / f"entry.{kind}"
    barrier = Barrier(2)
    replace = os.replace
    sources = []

    def synchronized_replace(source, destination):
        sources.append(str(source))
        barrier.wait(timeout=5)
        replace(source, destination)

    monkeypatch.setattr(cache.os, "replace", synchronized_replace)

    def write(value):
        if kind == "json":
            cache.write_json(path, {"value": value})
        else:
            cache.write_frame(path, pd.DataFrame({"value": [value]}))

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(write, [1, 2]))
    assert len(set(sources)) == 2
    if kind == "json":
        assert cache.read_json(path)["value"] in {1, 2}
    else:
        assert cache.read_frame(path)["value"].tolist() in [[1], [2]]
    assert list(tmp_path.iterdir()) == [path]


def test_failed_cache_write_preserves_previous_entry_and_cleans_temp(
    tmp_path, monkeypatch
):
    path = tmp_path / "entry.json"
    cache.write_json(path, {"value": 1})

    def fail_replace(source, destination):
        raise OSError("simulated replacement failure")

    monkeypatch.setattr(cache.os, "replace", fail_replace)
    with pytest.raises(OSError, match="simulated replacement failure"):
        cache.write_json(path, {"value": 2})
    assert cache.read_json(path) == {"value": 1}
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize(
    "failure",
    [
        OSError("read failed"),
        ValueError("invalid parquet"),
        FileNotFoundError("reader failed"),
    ],
)
def test_append_preserves_unreadable_panel(tmp_path, monkeypatch, failure):
    path = tmp_path / "events.parquet"
    monkeypatch.setattr(cache, "panel_path", lambda name: path)

    def append(ticker):
        return cache.append_panel_snapshot(
            "events", pd.DataFrame({"ticker": [ticker]}), dedupe_keys=["ticker"]
        )

    append("OLD")
    original = path.read_bytes()

    def fail_read(*args, **kwargs):
        raise failure

    with monkeypatch.context() as patch:
        patch.setattr(pd, "read_parquet", fail_read)
        assert cache.read_frame(path) is None
        with pytest.raises(OSError, match=f"events.parquet.*{failure}"):
            append("NEW")
    assert path.read_bytes() == original
    assert append("NEW").ticker.tolist() == ["NEW", "OLD"]


@pytest.mark.parametrize("invalid_source", ["existing", "incoming"])
def test_panel_append_rejects_invalid_dates_after_valid_prefix(
    tmp_path, monkeypatch, invalid_source
):
    path = tmp_path / "events.parquet"
    monkeypatch.setattr(cache, "panel_path", lambda name: path)
    bad = pd.DataFrame({"date": ["2026-01-01"] * 5 + ["bad", "invalid"]})
    good = pd.DataFrame({"date": ["2026-01-02"]})
    existing, incoming = (bad, good) if invalid_source == "existing" else (good, bad)
    cache.write_frame(path, existing)
    before = path.read_bytes()
    with pytest.raises(ValueError, match="Invalid panel date"):
        cache.append_panel_snapshot("events", incoming, dedupe_keys=["date"])
    assert path.read_bytes() == before


@pytest.mark.parametrize(
    "invalid",
    [
        {"as_of": [20260101, 20260102], "symbol": ["A", "A"]},
        {"as_of": ["2026-01-01"] * 2, "symbol": [None, None]},
        {"symbol": ["A", "A"]},
    ],
)
def test_append_rejects_ambiguous_keys_before_merging(tmp_path, monkeypatch, invalid):
    path = tmp_path / "history.parquet"
    monkeypatch.setattr(cache, "panel_path", lambda name: path)
    cache.write_frame(path, pd.DataFrame(invalid))
    before = path.read_bytes()
    incoming = pd.DataFrame({"as_of": ["2026-01-03"], "symbol": ["A"]})
    with pytest.raises(ValueError, match=r"panel.*history\.parquet"):
        cache.append_panel_snapshot(
            "history", incoming, dedupe_keys=["as_of", "symbol"]
        )
    assert path.read_bytes() == before


def test_panel_accepts_date_and_timestamp_strings_together(tmp_path, monkeypatch):
    monkeypatch.setattr(cache, "PANEL_ROOT", tmp_path)
    rows = pd.DataFrame({"day": ["2026-01-01", "2026-01-02T09:15:00"]})
    result = cache.append_panel_snapshot("history", rows, dedupe_keys=["day"])
    assert result.day.tolist() == [
        pd.Timestamp("2026-01-01"),
        pd.Timestamp("2026-01-02"),
    ]


@pytest.mark.parametrize("tickers", [[], ["NEW"]])
def test_corrupt_panel_is_preserved_even_on_empty_append(
    tmp_path, monkeypatch, tickers
):
    monkeypatch.setattr(cache, "PANEL_ROOT", tmp_path)
    path = cache.panel_path("events")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"PAR1truncated")
    with pytest.raises(OSError, match="events.parquet"):
        cache.append_panel_snapshot(
            "events", pd.DataFrame({"ticker": tickers}), dedupe_keys=["ticker"]
        )
    assert path.read_bytes() == b"PAR1truncated"


def test_cache_area_registry_configures_paths(tmp_path):
    cache.reset_cache_area_paths()
    try:
        scanner = tmp_path / "scanner"
        panels = tmp_path / "panels"
        cache.set_cache_area_path("scanner", scanner)
        cache.set_cache_area_path("panels", panels)

        assert cache.known_cache_dirs()["scanner"] == scanner
        assert cache.cache_path("ns", "key", "json") == scanner / "ns" / "key.json"
        assert cache.panel_path("fii_dii") == panels / "fii_dii.parquet"
    finally:
        cache.reset_cache_area_paths()
