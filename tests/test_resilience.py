from __future__ import annotations

import pytest
import requests
from pydantic import ValidationError

from screener import resilience
from screener.resilience import (
    CircuitBreaker,
    CircuitBreakerConfig,
    CircuitOpenError,
    ProviderRateLimiter,
    RetryConfig,
    call_with_resilience,
    get_breaker,
    redact_secrets,
    set_provider_rates,
)


def test_retries_then_returns_success() -> None:
    attempts = 0
    sleeps: list[float] = []

    def flaky() -> str:
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise RuntimeError("temporary")
        return "ok"

    result = call_with_resilience(
        "test-retry-success",
        "flaky",
        flaky,
        fallback="fallback",
        retry=RetryConfig(attempts=3, base_delay=0.01, jitter=0.0),
        sleep=sleeps.append,
    )

    assert result == "ok"
    assert attempts == 3
    assert sleeps == [0.01, 0.02]


def test_returns_fallback_after_exhausting_retries() -> None:
    attempts = 0

    def failing() -> str:
        nonlocal attempts
        attempts += 1
        raise RuntimeError("down")

    result = call_with_resilience(
        "test-retry-failure",
        "failing",
        failing,
        fallback="fallback",
        retry=RetryConfig(attempts=2, base_delay=0.01, jitter=0.0),
        sleep=lambda _seconds: None,
    )

    assert result == "fallback"
    assert attempts == 2


def test_circuit_opens_and_closes_after_success(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = 1000.0
    monkeypatch.setattr(resilience.time, "monotonic", lambda: now)
    breaker = CircuitBreaker(
        "unit",
        CircuitBreakerConfig(failure_threshold=2, cooldown_seconds=60.0),
    )

    breaker.record_failure()
    breaker.before_call()
    breaker.record_failure()
    now += 59.0
    with pytest.raises(CircuitOpenError):
        breaker.before_call()
    now += 1.0
    breaker.before_call()
    breaker.record_success()
    breaker.record_failure()
    breaker.before_call()


def test_before_call_raises_while_open_within_cooldown() -> None:
    breaker = CircuitBreaker(
        "unit-open",
        CircuitBreakerConfig(failure_threshold=1, cooldown_seconds=60.0),
    )
    breaker.record_failure()
    with pytest.raises(CircuitOpenError, match="unit-open circuit is open"):
        breaker.before_call()


def test_call_with_resilience_returns_fallback_when_circuit_open(
    caplog: pytest.LogCaptureFixture,
) -> None:
    import logging

    provider = "test-open-circuit"
    breaker = get_breaker(provider)
    breaker.config = CircuitBreakerConfig(failure_threshold=1, cooldown_seconds=60.0)
    breaker.record_failure()

    called = False

    def should_not_run() -> str:
        nonlocal called
        called = True
        return "live"

    with caplog.at_level(logging.WARNING, logger="screener.resilience"):
        result = call_with_resilience(
            provider,
            "op",
            should_not_run,
            fallback="fallback",
        )

    assert result == "fallback"
    assert called is False
    assert "unavailable" in caplog.text
    resilience._BREAKERS.pop(provider, None)


def test_retry_config_rejects_invalid_attempts() -> None:
    with pytest.raises(ValidationError):
        RetryConfig(attempts=0)


def test_redact_secrets_masks_apikey() -> None:
    url = "https://x/api?from=a&apikey=SECRET123&to=b"
    result = redact_secrets(url)
    assert "apikey=***" in result
    assert "SECRET123" not in result


def test_redact_secrets_case_insensitive_token() -> None:
    text = "request failed: https://x/api?TOKEN=abc"
    result = redact_secrets(text)
    assert "TOKEN=***" in result
    assert "abc" not in result


def test_redact_secrets_no_secrets_unchanged() -> None:
    text = "plain error message with no credentials"
    assert redact_secrets(text) == text


def test_call_with_resilience_redacts_secret_from_log(
    caplog: pytest.LogCaptureFixture,
) -> None:
    import logging

    def always_fail() -> str:
        raise requests.HTTPError("401 Client Error: ... ?apikey=SECRET123")

    with caplog.at_level(logging.WARNING, logger="screener.resilience"):
        result = call_with_resilience(
            "test-redact",
            "secret-op",
            always_fail,
            fallback="fallback",
            retry=RetryConfig(attempts=1, base_delay=0.0, jitter=0.0),
            sleep=lambda _seconds: None,
        )

    assert result == "fallback"
    assert "SECRET123" not in caplog.text
    assert "apikey=***" in caplog.text


def test_429_retry_after_waits_and_does_not_trip_breaker() -> None:
    provider = "test-429"
    breaker = get_breaker(provider)
    breaker.config = CircuitBreakerConfig(failure_threshold=1, cooldown_seconds=60.0)
    sleeps: list[float] = []

    response = requests.Response()
    response.status_code = 429
    response.headers["Retry-After"] = "3"

    def throttled() -> str:
        raise requests.HTTPError("rate limited", response=response)

    result = call_with_resilience(
        provider,
        "op",
        throttled,
        fallback="fallback",
        retry=RetryConfig(attempts=2, base_delay=0.1, jitter=0.0),
        sleep=sleeps.append,
    )

    assert result == "fallback"
    assert sleeps == [3.0]
    breaker.before_call()
    resilience._BREAKERS.pop(provider, None)


def test_rate_limiter_spaces_attempts_with_injected_clock() -> None:
    now = 0.0
    sleeps: list[float] = []
    attempts = 0

    def clock() -> float:
        return now

    def sleep(seconds: float) -> None:
        nonlocal now
        sleeps.append(seconds)
        now += seconds

    def failing() -> str:
        nonlocal attempts
        attempts += 1
        raise RuntimeError("down")

    set_provider_rates({"limited": 2.0})
    try:
        result = call_with_resilience(
            "limited",
            "op",
            failing,
            fallback="fallback",
            retry=RetryConfig(attempts=3, base_delay=0.0, jitter=0.0),
            sleep=sleep,
            clock=clock,
            rate_limiter=ProviderRateLimiter(),
        )
    finally:
        set_provider_rates()

    assert result == "fallback"
    assert attempts == 3
    assert sleeps == [0.0, 0.5, 0.0, 0.5]
