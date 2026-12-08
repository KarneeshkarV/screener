from __future__ import annotations

import sqlite3
from datetime import date

import pandas as pd
import pytest

from screener import history as history_mod
from screener.backtester import fundamentals


@pytest.fixture(autouse=True)
def _reset_fmp_breaker():
    yield
    from screener.resilience import get_breaker

    get_breaker("fmp").record_success()


def _record_resilience_calls(monkeypatch) -> list[tuple[str, str]]:
    calls: list[tuple[str, str]] = []
    real = fundamentals.call_with_resilience

    def recording(provider, operation, func, *, fallback, retry=None, **_kwargs):
        calls.append((provider, operation))
        return real(
            provider,
            operation,
            func,
            fallback=fallback,
            retry=retry,
            sleep=lambda _seconds: None,
            rate_limiter=None,
        )

    monkeypatch.setattr(fundamentals, "call_with_resilience", recording)
    return calls


def test_fmp_sections_are_wrapped_and_paced_individually(monkeypatch):
    calls = _record_resilience_calls(monkeypatch)
    requested: list[str] = []

    def fake_get(session, path, params, api_key):
        requested.append(path.split("/", 1)[0])
        return [{"date": "2024-01-31"}]

    monkeypatch.setattr(fundamentals, "_fmp_get", fake_get)

    payload = fundamentals._fetch_fmp_sections(
        "AAA",
        api_key="k",
        session=object(),
        limit=8,
    )

    assert [operation for _provider, operation in calls] == [
        "backtest fundamentals AAA income-statement",
        "backtest fundamentals AAA balance-sheet-statement",
        "backtest fundamentals AAA ratios",
        "backtest fundamentals AAA key-metrics",
        "backtest fundamentals AAA enterprise-values",
    ]
    assert {provider for provider, _operation in calls} == {"fmp"}
    assert requested == [
        "income-statement",
        "balance-sheet-statement",
        "ratios",
        "key-metrics",
        "enterprise-values",
    ]
    assert set(payload) == {
        "income",
        "balance",
        "ratios",
        "key_metrics",
        "enterprise_values",
    }


def test_a_transient_failure_on_the_last_endpoint_retries_only_that_endpoint(
    monkeypatch,
):
    calls = _record_resilience_calls(monkeypatch)
    requested: list[str] = []
    enterprise_attempts = 0

    def fake_get(session, path, params, api_key):
        nonlocal enterprise_attempts
        requested.append(path.split("/", 1)[0])
        if path.startswith("enterprise-values/"):
            enterprise_attempts += 1
            if enterprise_attempts == 1:
                raise RuntimeError("429 Too Many Requests")
        return [{"date": "2024-01-31"}]

    monkeypatch.setattr(fundamentals, "_fmp_get", fake_get)

    payload = fundamentals._fetch_fmp_sections(
        "AAA",
        api_key="k",
        session=object(),
        limit=8,
    )

    assert len(calls) == 5
    assert requested == [
        "income-statement",
        "balance-sheet-statement",
        "ratios",
        "key-metrics",
        "enterprise-values",
        "enterprise-values",
    ]
    assert payload["enterprise_values"] == [{"date": "2024-01-31"}]


def test_an_exhausted_endpoint_fails_the_ticker_instead_of_caching_partials(
    monkeypatch,
):
    _record_resilience_calls(monkeypatch)
    requested: list[str] = []

    def fake_get(session, path, params, api_key):
        requested.append(path.split("/", 1)[0])
        if path.startswith("ratios/"):
            raise RuntimeError("upstream is down")
        return [{"date": "2024-01-31"}]

    monkeypatch.setattr(fundamentals, "_fmp_get", fake_get)

    with pytest.raises(RuntimeError, match="FMP ratios request failed for AAA"):
        fundamentals._fetch_fmp_sections(
            "AAA",
            api_key="k",
            session=object(),
            limit=8,
        )

    assert requested == [
        "income-statement",
        "balance-sheet-statement",
        "ratios",
        "ratios",
        "ratios",
    ]


@pytest.fixture
def history_db(tmp_path, monkeypatch):
    db = tmp_path / "history.db"
    monkeypatch.setattr(history_mod, "DB_PATH", db)
    return db


def _seed_run(market: str, criteria: str, tickers: list[str], run_date: date) -> int:
    frame = pd.DataFrame(
        {"name": tickers, "close": [10.0 + i for i in range(len(tickers))]}
    )
    run_id = history_mod.save_run(market, criteria, len(tickers), frame)
    conn = sqlite3.connect(history_mod.DB_PATH)
    conn.execute(
        "UPDATE runs SET run_ts = ? WHERE id = ?",
        (f"{run_date.isoformat()}T16:00:00+00:00", run_id),
    )
    conn.commit()
    conn.close()
    return run_id


def test_bare_criteria_find_the_default_universe_alias(history_db):
    aliased = _seed_run("india", "ema@tv#deadbeef", ["AAA", "BBB"], date(2024, 3, 1))

    snap = history_mod.resolve_replay_run("india:ema")

    assert snap.run_id == aliased
    assert snap.criteria == "ema@tv#deadbeef"
    assert snap.tickers == ["AAA", "BBB"]


def test_a_newer_alias_wins_over_an_older_pre_cutover_bare_run(history_db):
    _seed_run("india", "ema", ["OLD"], date(2024, 2, 1))
    aliased = _seed_run("india", "ema@tv#deadbeef", ["NEW"], date(2024, 4, 1))

    assert history_mod.find_run("india", "ema") == aliased
    assert history_mod.resolve_replay_run("india:ema").run_id == aliased


def test_a_newer_bare_run_wins_over_an_older_alias(history_db):
    _seed_run("india", "ema@tv#deadbeef", ["OLD"], date(2024, 2, 1))
    bare = _seed_run("india", "ema", ["NEW"], date(2024, 4, 1))

    assert history_mod.find_run("india", "ema") == bare


def test_a_default_universe_run_beats_a_newer_custom_universe_one(history_db):
    _seed_run("india", "ema@universe:sp500#deadbeef", ["CUSTOM"], date(2024, 4, 1))
    default = _seed_run("india", "ema@tv#deadbeef", ["DEFAULT"], date(2024, 1, 1))

    assert history_mod.find_run("india", "ema") == default


def test_a_newer_default_universe_alias_wins_over_older_ones(history_db):
    _seed_run("india", "ema@tv#deadbeef", ["OLD"], date(2024, 1, 1))
    newest = _seed_run("india", "ema@tv#12345678", ["NEW"], date(2024, 2, 1))

    assert history_mod.find_run("india", "ema") == newest


def test_a_criterion_with_underscores_is_matched_literally(history_db):
    aliased = _seed_run("us", "momentum_12_1@tv#deadbeef", ["AAA"], date(2024, 3, 1))

    assert history_mod.find_run("us", "momentum_12_1") == aliased
    assert history_mod.find_run("us", "momentum-12-1") is None


def test_an_alias_spec_is_matched_strictly_and_never_widened(history_db):
    _seed_run("india", "ema@tv#deadbeef", ["AAA"], date(2024, 3, 1))

    with pytest.raises(ValueError, match="no persisted india/ema@tv#12345678"):
        history_mod.resolve_replay_run("india:ema@tv#12345678")

    assert history_mod.find_run("india", "ema@tv#dead") is None


def test_replay_age_filters_the_alias_like_an_exact_match(history_db):
    recent = _seed_run("india", "ema@tv#deadbeef", ["RECENT"], date(2099, 1, 1))

    with pytest.raises(ValueError, match="at least 7 days old"):
        history_mod.resolve_replay_run("india:ema", min_age_days=7)

    assert history_mod.find_run("india", "ema", on_or_before=date(2100, 1, 1)) == recent


def test_previous_run_never_crosses_fingerprints(history_db):
    older = _seed_run("india", "ema@tv#deadbeef", ["AAA"], date(2024, 2, 1))
    newer = _seed_run("india", "ema@tv#deadbeef", ["BBB"], date(2024, 3, 1))
    other = _seed_run("india", "ema@tv#12345678", ["CCC"], date(2024, 3, 2))

    same_fingerprint = history_mod.previous_run("india", "ema@tv#deadbeef", newer)
    assert same_fingerprint is not None
    assert same_fingerprint["ticker"].tolist() == ["AAA"]

    cross_fingerprint = history_mod.previous_run("india", "ema@tv#deadbeef", other)
    assert cross_fingerprint is not None
    assert cross_fingerprint["ticker"].tolist() == ["BBB"]
    assert older < newer < other
