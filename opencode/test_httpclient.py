import logging

import pytest
import requests

from httpclient import fetch_json


def test_fetch_json_success(requests_mock):
    requests_mock.get("https://example.com/data", json={"ok": True})

    result = fetch_json("https://example.com/data")

    assert result == {"ok": True}


@pytest.mark.parametrize("status_code", [429, 502, 503, 504])
def test_fetch_json_retries_transient_http_status_then_succeeds(
    requests_mock, mocker, status_code
):
    requests_mock.get(
        "https://example.com/data",
        [
            {"status_code": status_code},
            {"json": {"ok": True}, "status_code": 200},
        ],
    )
    sleep_mock = mocker.patch("httpclient.time.sleep")
    mocker.patch("httpclient.random.uniform", return_value=0.25)

    result = fetch_json("https://example.com/data")

    assert result == {"ok": True}
    assert requests_mock.call_count == 2
    sleep_mock.assert_called_once_with(0.25)


def test_fetch_json_retries_timeout_then_succeeds(requests_mock, mocker):
    requests_mock.get(
        "https://example.com/data",
        [
            {"exc": requests.exceptions.Timeout("timed out")},
            {"json": {"ok": True}, "status_code": 200},
        ],
    )
    sleep_mock = mocker.patch("httpclient.time.sleep")
    mocker.patch("httpclient.random.uniform", return_value=0.1)

    result = fetch_json("https://example.com/data")

    assert result == {"ok": True}
    assert requests_mock.call_count == 2
    sleep_mock.assert_called_once_with(0.1)


def test_fetch_json_exhausts_retries_and_raises(requests_mock, mocker):
    requests_mock.get("https://example.com/data", status_code=503)
    sleep_mock = mocker.patch("httpclient.time.sleep")
    mocker.patch("httpclient.random.uniform", return_value=0.2)

    with pytest.raises(requests.exceptions.HTTPError):
        fetch_json("https://example.com/data")

    assert requests_mock.call_count == 3
    assert sleep_mock.call_count == 2
    sleep_mock.assert_any_call(0.2)


@pytest.mark.parametrize("status_code", [400, 401, 403, 404, 422])
def test_fetch_json_does_not_retry_other_4xx(requests_mock, mocker, status_code):
    requests_mock.get("https://example.com/data", status_code=status_code)
    sleep_mock = mocker.patch("httpclient.time.sleep")

    with pytest.raises(requests.exceptions.HTTPError):
        fetch_json("https://example.com/data")

    assert requests_mock.call_count == 1
    sleep_mock.assert_not_called()


def test_fetch_json_does_not_retry_non_transient_5xx(requests_mock, mocker):
    requests_mock.get("https://example.com/data", status_code=500)
    sleep_mock = mocker.patch("httpclient.time.sleep")

    with pytest.raises(requests.exceptions.HTTPError):
        fetch_json("https://example.com/data")

    assert requests_mock.call_count == 1
    sleep_mock.assert_not_called()


def test_fetch_json_exponential_backoff_with_jitter(requests_mock, mocker):
    requests_mock.get("https://example.com/data", status_code=503)
    sleep_mock = mocker.patch("httpclient.time.sleep")
    uniform_mock = mocker.patch("httpclient.random.uniform", side_effect=[0.3, 0.7])

    with pytest.raises(requests.exceptions.HTTPError):
        fetch_json(
            "https://example.com/data",
            max_attempts=3,
            backoff_base=0.5,
            backoff_max=8.0,
        )

    assert uniform_mock.call_args_list[0].args == (0, 0.5)
    assert uniform_mock.call_args_list[1].args == (0, 1.0)
    sleep_mock.assert_any_call(0.3)
    sleep_mock.assert_any_call(0.7)


def test_fetch_json_max_attempts_is_configurable(requests_mock, mocker):
    requests_mock.get(
        "https://example.com/data",
        [
            {"exc": requests.exceptions.Timeout("timed out")},
            {"exc": requests.exceptions.Timeout("timed out")},
            {"exc": requests.exceptions.Timeout("timed out")},
            {"exc": requests.exceptions.Timeout("timed out")},
            {"json": {"ok": True}, "status_code": 200},
        ],
    )
    sleep_mock = mocker.patch("httpclient.time.sleep")
    mocker.patch("httpclient.random.uniform", return_value=0.01)

    result = fetch_json("https://example.com/data", max_attempts=5)

    assert result == {"ok": True}
    assert requests_mock.call_count == 5
    assert sleep_mock.call_count == 4


def test_fetch_json_logs_retry_attempts(requests_mock, mocker, caplog):
    requests_mock.get(
        "https://example.com/data",
        [
            {"status_code": 503},
            {"json": {"ok": True}, "status_code": 200},
        ],
    )
    mocker.patch("httpclient.time.sleep")
    mocker.patch("httpclient.random.uniform", return_value=0.123)

    with caplog.at_level(logging.WARNING, logger="httpclient"):
        fetch_json("https://example.com/data")

    assert len(caplog.records) == 1
    record = caplog.records[0]
    assert record.levelno == logging.WARNING
    assert "attempt=1/3" in record.message
    assert "delay=0.123s" in record.message
    assert "reason=http 503" in record.message


def test_fetch_json_logs_final_failure(requests_mock, mocker, caplog):
    requests_mock.get("https://example.com/data", status_code=404)
    mocker.patch("httpclient.time.sleep")

    with caplog.at_level(logging.ERROR, logger="httpclient"), pytest.raises(
        requests.exceptions.HTTPError
    ):
        fetch_json("https://example.com/data")

    assert len(caplog.records) == 1
    record = caplog.records[0]
    assert record.levelno == logging.ERROR
    assert "attempt=1/3" in record.message
    assert "reason=http 404" in record.message
