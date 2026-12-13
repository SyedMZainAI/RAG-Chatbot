"""Shared pieces: configuration, the user-facing error type, and API retries."""

import logging
import os
import random
import re
import time
from functools import lru_cache
from pathlib import Path
from typing import Callable, TypeVar

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

CHAT_MODEL = os.getenv("CHAT_MODEL") or "gemini-3.8-flash"
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL") or "gemini-embedding-2"
MIN_SIMILARITY = float(os.getenv("MIN_SIMILARITY") or 0.3)
CHROMA_DIR = PROJECT_ROOT / "chroma_db"

MAX_ATTEMPTS = 6
MAX_WAIT_SECONDS = 65
RETRYABLE_CODES = {429, 500, 502, 503, 504}

log = logging.getLogger(__name__)
T = TypeVar("T")


class RagError(Exception):
    """An error whose message is safe and useful to show to the user."""


def has_api_key() -> bool:
    return bool(os.getenv("GEMINI_API_KEY", "").strip())


@lru_cache(maxsize=1)
def gemini_client():
    """Create the Gemini client once and reuse it."""
    if not has_api_key():
        raise RagError("GEMINI_API_KEY is missing. Add it to your .env file and restart the app.")
    from google import genai

    return genai.Client(api_key=os.environ["GEMINI_API_KEY"].strip())


def _status_code(exc: Exception) -> int | None:
    # google-genai errors expose .code; OpenAI-compatible SDKs expose .status_code.
    for attr in ("code", "status_code"):
        value = getattr(exc, attr, None)
        if isinstance(value, int):
            return value
    return None


def _wait_seconds(exc: Exception, attempt: int) -> float:
    """Exponential backoff with jitter, or the server's suggested delay if longer."""
    backoff = 2 ** (attempt + 1) + random.random()
    hint = re.search(r"retry(?:Delay\W+| in )([\d.]+)s", str(exc))
    suggested = float(hint.group(1)) + 1 if hint else 0
    return min(max(backoff, suggested), MAX_WAIT_SECONDS)


def friendly_error(exc: Exception) -> RagError:
    """Translate an API or network exception into a readable message."""
    if isinstance(exc, RagError):
        return exc
    code = _status_code(exc)
    if code == 429:
        return RagError(
            "The API rate limit was reached. Wait a minute and try again. "
            "If it keeps happening, your free daily quota may be used up."
        )
    if code in (401, 403) or "API key not valid" in str(exc):
        return RagError("The API key was rejected. Check the key in your .env file.")
    if code == 404:
        return RagError("Model not found. Check CHAT_MODEL and EMBEDDING_MODEL in your .env file.")
    if code is not None and code >= 500:
        return RagError("The AI service is temporarily unavailable. Please try again shortly.")
    return RagError(f"The AI request failed: {exc}")


def with_retry(call: Callable[[], T]) -> T:
    """Run an API call, retrying rate limits and temporary server errors."""
    for attempt in range(MAX_ATTEMPTS):
        try:
            return call()
        except Exception as exc:
            # A used-up daily quota will not recover within our retry window.
            daily_quota = "PerDay" in str(exc)
            last_attempt = attempt == MAX_ATTEMPTS - 1
            if _status_code(exc) not in RETRYABLE_CODES or daily_quota or last_attempt:
                log.warning("API call failed: %s", exc)
                raise friendly_error(exc) from exc
            wait = _wait_seconds(exc, attempt)
            log.info("API busy (%s). Retrying in %.0fs", _status_code(exc), wait)
            time.sleep(wait)
    raise AssertionError("unreachable")
