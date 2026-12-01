import logging

import pytest
import requests

from httpclient import fetch_json, retry_with_backoff


def test_fetch_json_success(requests_mock):
    requests_mock.get(
        "https://example.com/data",
        json={"ok": True}
    )

    result = fetch_json("https://example.com/data")

    assert result == {"ok": True}


@pytest.mark.parametrize("status_code", [429, 502, 503, 504])
def test_fetch_json_retries_transient_http_statuses(
    requests_mock,
    monkeypatch,
    status_code,
):
    url = "https://example.com/transient"
    requests_mock.get(
        url,
        [
            {"status_code": status_code},
            {"json": {"ok": True}, "status_code": 200},
        ],
    )
    monkeypatch.setattr("httpclient.random.uniform", lambda start, end: 0.0)
    sleep_calls = []
    monkeypatch.setattr("httpclient.time.sleep", sleep_calls.append)

    result = fetch_json(url)

    assert result == {"ok": True}
    assert len(sleep_calls) == 1
    assert sleep_calls[0] == pytest.approx(0.5)


def test_fetch_json_retries_timeout(requests_mock, monkeypatch):
    url = "https://example.com/timeout"
    requests_mock.get(
        url,
        [
            {"exc": requests.Timeout("slow")},
            {"json": {"ok": True}, "status_code": 200},
        ],
    )
    monkeypatch.setattr("httpclient.random.uniform", lambda start, end: 0.0)
    monkeypatch.setattr("httpclient.time.sleep", lambda delay: None)

    result = fetch_json(url)

    assert result == {"ok": True}


@pytest.mark.parametrize("status_code", [400, 401, 403, 404, 409, 500])
def test_fetch_json_does_not_retry_non_transient_statuses(
    requests_mock,
    monkeypatch,
    status_code,
):
    url = "https://example.com/error"
    requests_mock.get(url, status_code=status_code)
    sleep_calls = []
    monkeypatch.setattr("httpclient.time.sleep", sleep_calls.append)

    with pytest.raises(requests.HTTPError):
        fetch_json(url)

    assert sleep_calls == []


def test_retry_with_backoff_exhaustion_uses_attempt_limit(monkeypatch):
    calls = 0

    @retry_with_backoff(max_attempts=3, base_delay=0.5)
    def flaky():
        nonlocal calls
        calls += 1
        raise requests.Timeout("slow")

    monkeypatch.setattr("httpclient.random.uniform", lambda start, end: 0.0)
    monkeypatch.setattr("httpclient.time.sleep", lambda delay: None)

    with pytest.raises(requests.Timeout):
        flaky()

    assert calls == 3


def test_retry_with_backoff_logs_attempt_delay_and_reason(monkeypatch, caplog):
    calls = 0

    @retry_with_backoff(max_attempts=2, base_delay=0.5)
    def flaky():
        nonlocal calls
        calls += 1
        raise requests.Timeout("slow")

    monkeypatch.setattr("httpclient.random.uniform", lambda start, end: 0.25)
    monkeypatch.setattr("httpclient.time.sleep", lambda delay: None)

    with (
        caplog.at_level(logging.WARNING, logger="httpclient"),
        pytest.raises(requests.Timeout),
    ):
        flaky()

    assert "Retry attempt 2/2" in caplog.text
    assert "delay 0.750s" in caplog.text
    assert "reason: timeout" in caplog.text


def test_retry_with_backoff_rejects_invalid_settings():
    with pytest.raises(ValueError):
        retry_with_backoff(max_attempts=0)

    with pytest.raises(ValueError):
        retry_with_backoff(base_delay=-0.1)