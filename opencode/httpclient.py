import logging
import random
import time

import requests

logger = logging.getLogger(__name__)

_TRANSIENT_STATUS_CODES = {429, 502, 503, 504}


def _is_retryable_error(exc: Exception) -> tuple[bool, str]:
    """Classify an exception as retryable or not, returning a reason for logging.

    Retries only transient failures listed by AGENTS.md: timeouts and HTTP
    429/502/503/504. Other 4xx errors fail immediately.
    """
    if isinstance(exc, requests.exceptions.Timeout):
        return True, f"timeout: {exc}"

    if isinstance(exc, requests.exceptions.HTTPError):
        response = exc.response
        status_code = response.status_code if response is not None else None
        if status_code in _TRANSIENT_STATUS_CODES:
            return True, f"http {status_code}"
        if status_code is not None and 400 <= status_code < 500:
            return False, f"http {status_code}"
        return False, f"http {status_code}" if status_code is not None else str(exc)

    return False, str(exc)


def _backoff_delay(attempt: int, backoff_base: float, backoff_max: float) -> float:
    """Compute exponential backoff delay with full jitter.

    Jitter avoids thundering-herd behavior when many clients retry together.
    """
    exp_delay = min(backoff_max, backoff_base * (2 ** (attempt - 1)))
    return random.uniform(0, exp_delay)


def fetch_json(
    url: str,
    *,
    max_attempts: int = 3,
    backoff_base: float = 0.5,
    backoff_max: float = 8.0,
    timeout: float = 5,
) -> dict:
    """Fetch JSON from a URL with retry on transient failures.

    Retries are added because external APIs can fail transiently; callers get a
    more resilient fetch without changing the normal success path.
    """
    if max_attempts < 1:
        raise ValueError("max_attempts must be at least 1")

    for attempt in range(1, max_attempts + 1):
        try:
            response = requests.get(url, timeout=timeout)
            response.raise_for_status()
            return response.json()
        except Exception as exc:
            retryable, reason = _is_retryable_error(exc)
            has_attempts_left = attempt < max_attempts

            if retryable and has_attempts_left:
                delay = _backoff_delay(attempt, backoff_base, backoff_max)
                logger.warning(
                    "fetch_json retry attempt=%s/%s delay=%.3fs reason=%s url=%s",
                    attempt,
                    max_attempts,
                    delay,
                    reason,
                    url,
                )
                time.sleep(delay)
                continue

            logger.error(
                "fetch_json failed attempt=%s/%s reason=%s url=%s",
                attempt,
                max_attempts,
                reason,
                url,
            )
            raise

    raise RuntimeError("fetch_json failed without raising a classified error")
