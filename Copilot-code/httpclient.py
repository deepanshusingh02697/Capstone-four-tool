import functools
import logging
import random
import time
from collections.abc import Callable
from typing import Any, ParamSpec, TypeVar, overload

import requests

logger = logging.getLogger(__name__)
P = ParamSpec("P")
T = TypeVar("T")

TRANSIENT_HTTP_STATUSES = frozenset({429, 502, 503, 504})


@overload
def retry_with_backoff(
    func: Callable[P, T],
    max_attempts: int = 3,
    base_delay: float = 0.5,
) -> Callable[P, T]: ...


@overload
def retry_with_backoff(
    func: None = None,
    max_attempts: int = 3,
    base_delay: float = 0.5,
) -> Callable[[Callable[P, T]], Callable[P, T]]: ...


def retry_with_backoff(
    func: Callable[..., Any] | None = None,
    max_attempts: int = 3,
    base_delay: float = 0.5,
) -> Any:
    """Retry transient HTTP failures with exponential, jittered backoff."""
    if max_attempts < 1:
        raise ValueError("max_attempts must be at least 1")
    if base_delay < 0:
        raise ValueError("base_delay cannot be negative")

    def decorator(wrapped: Callable[P, T]) -> Callable[P, T]:
        @functools.wraps(wrapped)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> T:
            for attempt in range(1, max_attempts + 1):
                failure: requests.RequestException
                try:
                    return wrapped(*args, **kwargs)
                except requests.Timeout as exc:
                    reason = "timeout"
                    failure = exc
                except requests.HTTPError as exc:
                    status_code = exc.response.status_code if exc.response is not None else None
                    if status_code not in TRANSIENT_HTTP_STATUSES:
                        logger.error(
                            "Request failed without retry (HTTP %s): %s",
                            status_code,
                            exc,
                        )
                        raise
                    reason = f"HTTP {status_code}"
                    failure = exc
                except requests.RequestException as exc:
                    logger.error("Request failed without retry: %s", exc)
                    raise

                if attempt == max_attempts:
                    logger.error(
                        "Request failed after %d attempt(s): %s",
                        attempt,
                        failure,
                    )
                    raise failure

                exponential_delay = base_delay * (2 ** (attempt - 1))
                jitter = random.uniform(0, base_delay)
                delay = exponential_delay + jitter
                logger.warning(
                    "Retry attempt %d/%d with delay %.3fs (reason: %s)",
                    attempt + 1,
                    max_attempts,
                    delay,
                    reason,
                )
                time.sleep(delay)

            raise RuntimeError("retry_with_backoff exhausted attempts")

        return wrapper

    if func is not None:
        return decorator(func)
    return decorator


@retry_with_backoff(max_attempts=3, base_delay=0.5)
def fetch_json(url: str) -> dict:
    """Fetch a JSON document, retrying only transient request failures."""
    response = requests.get(url, timeout=5)
    response.raise_for_status()
    return response.json()