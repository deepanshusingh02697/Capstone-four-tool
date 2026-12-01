import logging

import pytest
import requests

from httpclient import _compute_backoff_delay, fetch_json


def test_fetch_json_success(requests_mock):
    requests_mock.get(
        "https://example.com/data",
        json={"ok": True},
    )

    result = fetch_json("https://example.com/data")

    assert result == {"ok": True}
    assert requests_mock.call_count == 1


def test_fetch_json_retries_on_503_then_succeeds(requests_mock, mocker):
    requests_mock.get(
        "https://example.com/data",
        [
            {"status_code": 503, "json": {"error": "unavailable"}},
            {"status_code": 200, "json": {"ok": True}},
        ],
    )
    sleep = mocker.patch("httpclient.time.sleep")

    result = fetch_json("https://example.com/data")

    assert result == {"ok": True}
    assert requests_mock.call_count == 2
    assert sleep.call_count == 1


def test_fetch_json_retries_on_429_then_succeeds(requests_mock, mocker):
    requests_mock.get(
        "https://example.com/data",
        [
            {"status_code": 429, "json": {"error": "rate limited"}},
            {"status_code": 200, "json": {"ok": True}},
        ],
    )
    sleep = mocker.patch("httpclient.time.sleep")

    result = fetch_json("https://example.com/data")

    assert result == {"ok": True}
    assert requests_mock.call_count == 2
    sleep.assert_called_once()


def test_fetch_json_retries_on_timeout_then_succeeds(mocker):
    success = mocker.Mock()
    success.raise_for_status.return_value = None
    success.json.return_value = {"ok": True}

    mocker.patch(
        "httpclient.requests.get",
        side_effect=[requests.exceptions.Timeout("timed out"), success],
    )
    sleep = mocker.patch("httpclient.time.sleep")

    result = fetch_json("https://example.com/data")

    assert result == {"ok": True}
    assert sleep.call_count == 1


@pytest.mark.parametrize("status_code", [400, 401, 403, 404])
def test_fetch_json_does_not_retry_non_transient_4xx(requests_mock, mocker, status_code):
    requests_mock.get(
        "https://example.com/data",
        status_code=status_code,
        json={"error": "client error"},
    )
    sleep = mocker.patch("httpclient.time.sleep")

    with pytest.raises(requests.exceptions.HTTPError):
        fetch_json("https://example.com/data")

    assert requests_mock.call_count == 1
    sleep.assert_not_called()


def test_fetch_json_exhausts_retries_on_persistent_transient_error(requests_mock, mocker):
    requests_mock.get(
        "https://example.com/data",
        status_code=503,
        json={"error": "unavailable"},
    )
    sleep = mocker.patch("httpclient.time.sleep")

    with pytest.raises(requests.exceptions.HTTPError):
        fetch_json("https://example.com/data", max_attempts=3)

    assert requests_mock.call_count == 3
    assert sleep.call_count == 2


def test_compute_backoff_delay_uses_exponential_jitter(mocker):
    mocker.patch("httpclient.random.uniform", side_effect=lambda low, high: high)

    assert _compute_backoff_delay(1, 0.5) == 0.5
    assert _compute_backoff_delay(2, 0.5) == 1.0
    assert _compute_backoff_delay(3, 0.5) == 2.0


def test_fetch_json_logs_retry_attempt_number_delay_and_reason(
    requests_mock, mocker, caplog
):
    requests_mock.get(
        "https://example.com/data",
        [
            {"status_code": 502, "json": {"error": "bad gateway"}},
            {"status_code": 200, "json": {"ok": True}},
        ],
    )
    mocker.patch("httpclient.time.sleep")
    mocker.patch("httpclient._compute_backoff_delay", return_value=0.25)

    with caplog.at_level(logging.WARNING, logger="httpclient"):
        result = fetch_json("https://example.com/data")

    assert result == {"ok": True}
    assert any(
        "Retry attempt 1/3" in record.message
        and "0.250s" in record.message
        and "502" in record.message
        for record in caplog.records
    )


@pytest.mark.parametrize("status_code", [502, 503, 504])
def test_fetch_json_retries_gateway_errors(requests_mock, mocker, status_code):
    requests_mock.get(
        "https://example.com/data",
        [
            {"status_code": status_code, "json": {"error": "transient"}},
            {"status_code": 200, "json": {"ok": True}},
        ],
    )
    sleep = mocker.patch("httpclient.time.sleep")

    result = fetch_json("https://example.com/data")

    assert result == {"ok": True}
    assert requests_mock.call_count == 2
    assert sleep.call_count == 1
