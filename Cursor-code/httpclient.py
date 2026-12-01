import logging
import random
import time

import requests

logger = logging.getLogger(__name__)

TRANSIENT_STATUS_CODES = frozenset({429, 502, 503, 504})


def _is_transient_error(exc: BaseException) -> bool:
    """Return True only for timeouts and retryable HTTP status codes."""
    if isinstance(exc, requests.exceptions.Timeout):
        return True
    if isinstance(exc, requests.exceptions.HTTPError):
        response = exc.response
        if response is not None and response.status_code in TRANSIENT_STATUS_CODES:
            return True
    return False


def _compute_backoff_delay(attempt: int, base_delay: float) -> float:
    """Exponential backoff with full jitter to avoid thundering-herd retries."""
    exponential = base_delay * (2 ** (attempt - 1))
    return random.uniform(0, exponential)


def fetch_json(
    url: str,
    max_attempts: int = 3,
    base_delay: float = 0.5,
) -> dict:
    """Fetch JSON with retry/backoff so transient API failures do not fail the CLI."""
    for attempt in range(1, max_attempts + 1):
        try:
            response = requests.get(url, timeout=5)
            response.raise_for_status()
            return response.json()
        except Exception as exc:
            if not _is_transient_error(exc):
                logger.error(
                    "Non-retryable error fetching %s: %s",
                    url,
                    exc,
                )
                raise

            if attempt >= max_attempts:
                logger.error(
                    "Exhausted %s attempts fetching %s: %s",
                    max_attempts,
                    url,
                    exc,
                )
                raise

            delay = _compute_backoff_delay(attempt, base_delay)
            logger.warning(
                "Retry attempt %s/%s for %s after %.3fs: %s",
                attempt,
                max_attempts,
                url,
                delay,
                exc,
            )
            time.sleep(delay)

    raise RuntimeError(f"Unreachable: fetch_json exhausted without returning for {url}")
