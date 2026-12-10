"""Shared Google Gemini client and generation helpers."""
import json
import logging
import random
import re
import time
from collections.abc import Iterator, Mapping
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from functools import lru_cache
from typing import TypeVar

from google import genai
from google.genai import types
from pydantic import BaseModel, ValidationError

from config import Settings, settings

T = TypeVar("T", bound=BaseModel)
log = logging.getLogger(__name__)


class GeminiUnavailableError(RuntimeError):
    """Raised when a transient Gemini failure persists after retrying."""


class GeminiQuotaExhaustedError(RuntimeError):
    """Raised when Gemini reports an exhausted quota that should not be retried."""


def _detail_items(value: object) -> Iterator[tuple[str, object]]:
    if isinstance(value, Mapping):
        for key, item in value.items():
            yield str(key), item
            yield from _detail_items(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _detail_items(item)


def _error_text(exc: Exception) -> str:
    parts = [str(exc)]
    for _, value in _detail_items(getattr(exc, "details", None)):
        if isinstance(value, str):
            parts.append(value)
    return " ".join(parts).lower()


def _parse_retry_after(value: object) -> float | None:
    if isinstance(value, (int, float)):
        return max(0.0, float(value))
    if not isinstance(value, str):
        return None

    text = value.strip()
    try:
        return max(0.0, float(text))
    except ValueError:
        duration = re.fullmatch(r"(\d+(?:\.\d+)?)s", text, re.IGNORECASE)
        if duration:
            return float(duration.group(1))
    try:
        retry_at = parsedate_to_datetime(text)
        if retry_at.tzinfo is None:
            retry_at = retry_at.replace(tzinfo=timezone.utc)
        return max(0.0, (retry_at - datetime.now(timezone.utc)).total_seconds())
    except (TypeError, ValueError, OverflowError):
        return None


def _retry_after_seconds(exc: Exception) -> float | None:
    delays: list[float] = []
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if headers is not None:
        try:
            header = headers.get("Retry-After") or headers.get("retry-after")
        except AttributeError:
            header = None
        delay = _parse_retry_after(header)
        if delay is not None:
            delays.append(delay)

    for key, value in _detail_items(getattr(exc, "details", None)):
        if key.lower() in {"retryafter", "retry_after", "retrydelay", "retry_delay"}:
            delay = _parse_retry_after(value)
            if delay is not None:
                delays.append(delay)
    return max(delays) if delays else None


def _is_quota_exhausted(exc: Exception, status: int | str | None) -> bool:
    if status not in (429, "RESOURCE_EXHAUSTED"):
        return False
    text = _error_text(exc)
    if not any(term in text for term in ("quota", "billing", "perday", "per_day")):
        return False
    if any(
        phrase in text
        for phrase in (
            "exceeded your current quota",
            "quota is exhausted",
            "quota has been exhausted",
            "quota exhausted",
            "daily quota",
            "billing account",
            "billing details",
            "perday",
            "per_day",
        )
    ):
        return True

    has_temporary_signal = _retry_after_seconds(exc) is not None or any(
        phrase in text
        for phrase in (
            "rate limit",
            "too many requests",
            "try again",
            "retry after",
            "perminute",
            "per_minute",
            "per second",
        )
    )
    return "quota exceeded" in text and not has_temporary_signal


def _error_status(exc: Exception) -> int | str | None:
    for attribute in ("code", "status_code", "status"):
        value = getattr(exc, attribute, None)
        if value is None:
            continue
        if isinstance(value, int):
            return value
        name = getattr(value, "name", None)
        normalized = (name or str(value)).upper()
        for code in (401, 403, 429, 503, 504):
            if str(code) in normalized:
                return code
        if "RESOURCE_EXHAUSTED" in normalized:
            return "RESOURCE_EXHAUSTED"
        if "UNAVAILABLE" in normalized:
            return "UNAVAILABLE"
        if normalized.isdigit():
            return int(normalized)
        return normalized
    message = str(exc).upper()
    for code in (401, 403, 429, 503, 504):
        if str(code) in message:
            return code
    if "RESOURCE_EXHAUSTED" in message or "RATE LIMIT" in message or "QUOTA" in message:
        return "RESOURCE_EXHAUSTED"
    if "UNAVAILABLE" in message:
        return "UNAVAILABLE"
    return None


def _is_auth_error(exc: Exception, status: int | str | None) -> bool:
    if status in (401, 403, "UNAUTHENTICATED", "PERMISSION_DENIED"):
        return True
    message = str(exc).lower()
    return any(
        phrase in message
        for phrase in ("invalid api key", "api key not valid", "unauthorized")
    )


def _is_retryable(exc: Exception, status: int | str | None) -> bool:
    if _is_auth_error(exc, status):
        return False
    if status in (429, "RESOURCE_EXHAUSTED"):
        return not _is_quota_exhausted(exc, status)
    if status in (503, 504, "UNAVAILABLE"):
        return True
    if isinstance(exc, (ConnectionError, TimeoutError)):
        return True
    error_name = type(exc).__name__.lower()
    message = str(exc).lower()
    return any(
        phrase in error_name or phrase in message
        for phrase in (
            "connection",
            "network",
            "timed out",
            "timeout",
            "temporarily unavailable",
            "temporary failure",
            "connection reset",
        )
    )


def _status_label(status: int | str | None, exc: Exception) -> str:
    if status is not None:
        return str(status)
    if isinstance(exc, (ConnectionError, TimeoutError)) or _is_retryable(exc, status):
        return "network error"
    return "unknown"


class GeminiClient:
    def __init__(self, cfg: Settings = settings):
        if cfg.llm_provider.lower() != "gemini":
            raise RuntimeError(f"Unsupported LLM_PROVIDER '{cfg.llm_provider}'; use 'gemini'.")
        if not cfg.gemini_api_key:
            raise RuntimeError(
                "GEMINI_API_KEY is not set. Add it to .env; see .env.example."
            )
        self.cfg = cfg
        self.model = cfg.chat_model
        if cfg.gemini_timeout_seconds <= 0:
            raise ValueError("GEMINI_TIMEOUT_SECONDS must be greater than zero.")
        self.max_retries = max(0, min(cfg.gemini_max_retries, 5))
        timeout_ms = int(cfg.gemini_timeout_seconds * 1000)
        self.client = genai.Client(
            api_key=cfg.gemini_api_key,
            http_options=types.HttpOptions(timeout=timeout_ms),
        )

    def generate(
        self,
        prompt: str,
        *,
        system_instruction: str = "",
        temperature: float = 0.2,
        max_output_tokens: int = 2048,
        response_schema: type[BaseModel] | None = None,
    ) -> str | BaseModel:
        if not prompt.strip():
            raise ValueError("Gemini prompt must not be empty.")

        config_kwargs = {
            "system_instruction": system_instruction or None,
            "temperature": temperature,
            "max_output_tokens": max_output_tokens,
        }
        if response_schema is not None:
            config_kwargs.update(
                response_mime_type="application/json",
                response_schema=response_schema,
            )

        last_error: Exception | None = None
        last_status: int | str | None = None
        for attempt in range(self.max_retries + 1):
            try:
                response = self.client.models.generate_content(
                    model=self.model,
                    contents=prompt,
                    config=types.GenerateContentConfig(**config_kwargs),
                )
                text = (response.text or "").strip()
                if not text:
                    raise ValueError("Gemini returned an empty response.")
                if response_schema is None:
                    return text

                parsed = getattr(response, "parsed", None)
                if isinstance(parsed, response_schema):
                    return parsed
                data = json.loads(text)
                return response_schema.model_validate(data)
            except Exception as exc:
                last_error = exc
                last_status = _error_status(exc)
                status_label = _status_label(last_status, exc)
                if _is_quota_exhausted(exc, last_status):
                    log.error(
                        "Gemini model %s failed with status %s after %d retries (quota exhausted)",
                        self.model,
                        status_label,
                        attempt,
                    )
                    raise GeminiQuotaExhaustedError(
                        "Gemini API quota is exhausted (HTTP 429). "
                        "Check your Gemini usage limits or billing before retrying."
                    ) from exc
                retryable = _is_retryable(exc, last_status)
                if retryable and attempt < self.max_retries:
                    exponential_delay = 0.5 * (2**attempt)
                    backoff_delay = exponential_delay + random.uniform(
                        0, exponential_delay * 0.25
                    )
                    retry_after = (
                        _retry_after_seconds(exc) if last_status == 429 else None
                    )
                    delay = max(backoff_delay, retry_after or 0)
                    log.warning(
                        "Gemini model %s returned status %s; retry count %d/%d in %.2fs",
                        self.model,
                        status_label,
                        attempt + 1,
                        self.max_retries,
                        delay,
                    )
                    time.sleep(delay)
                    continue
                log.error(
                    "Gemini model %s failed with status %s after %d retries",
                    self.model,
                    status_label,
                    attempt,
                )
                break

        message = str(last_error) if last_error else "Unknown Gemini error."
        if isinstance(last_error, json.JSONDecodeError):
            detail = "Gemini returned invalid JSON."
        elif isinstance(last_error, ValidationError):
            detail = "Gemini response did not match the required structured output."
        elif isinstance(last_error, ValueError) and "empty response" in message.lower():
            detail = "Gemini returned an empty response."
        elif last_error and _is_auth_error(last_error, last_status):
            detail = (
                "Gemini rejected the API key or permissions (HTTP 401/403). "
                "Check GEMINI_API_KEY and its access."
            )
        elif last_error and _is_retryable(last_error, last_status):
            if last_status == 429 or last_status == "RESOURCE_EXHAUSTED":
                detail = (
                    "Gemini is temporarily rate-limited (HTTP 429). "
                    "Please wait a moment and retry."
                )
            elif last_status == 503 or last_status == "UNAVAILABLE":
                detail = (
                    "Gemini is temporarily unavailable (HTTP 503). "
                    "Please wait a moment and retry."
                )
            elif last_status == 504:
                detail = (
                    "Gemini timed out while processing the request (HTTP 504). "
                    "Please wait a moment and retry."
                )
            else:
                detail = (
                    "Gemini could not reach the service because of a temporary network "
                    "problem. Please check your connection and retry."
                )
            raise GeminiUnavailableError(detail) from last_error
        elif last_error:
            status_label = _status_label(last_status, last_error)
            detail = f"Gemini request failed with status {status_label}."
        else:
            detail = "Gemini request failed for an unknown reason."
        raise RuntimeError(detail) from last_error

    def generate_text(self, prompt: str, **kwargs) -> str:
        result = self.generate(prompt, **kwargs)
        if not isinstance(result, str):
            raise TypeError("Gemini text generation returned a structured response.")
        return result

    def generate_structured(self, prompt: str, response_schema: type[T], **kwargs) -> T:
        result = self.generate(prompt, response_schema=response_schema, **kwargs)
        if not isinstance(result, response_schema):
            raise TypeError(
                f"Gemini response is not a valid {response_schema.__name__} instance."
            )
        return result


@lru_cache(maxsize=4)
def get_gemini_client(
    api_key: str,
    chat_model: str,
    max_retries: int,
    timeout_seconds: float,
) -> GeminiClient:
    cfg = Settings(
        gemini_api_key=api_key,
        chat_model=chat_model,
        gemini_max_retries=max_retries,
        gemini_timeout_seconds=timeout_seconds,
    )
    return GeminiClient(cfg)


def generate(
    prompt: str,
    *,
    system_instruction: str = "",
    temperature: float = 0.2,
    max_output_tokens: int = 2048,
    response_schema: type[BaseModel] | None = None,
    cfg: Settings = settings,
) -> str | BaseModel:
    """Generate text or a Pydantic-validated response using the shared Gemini client."""
    client = get_gemini_client(
        cfg.gemini_api_key,
        cfg.chat_model,
        cfg.gemini_max_retries,
        cfg.gemini_timeout_seconds,
    )
    return client.generate(
        prompt,
        system_instruction=system_instruction,
        temperature=temperature,
        max_output_tokens=max_output_tokens,
        response_schema=response_schema,
    )


def generate_text(
    prompt: str,
    *,
    system_instruction: str = "",
    temperature: float = 0.2,
    max_output_tokens: int = 2048,
    cfg: Settings = settings,
) -> str:
    client = get_gemini_client(
        cfg.gemini_api_key,
        cfg.chat_model,
        cfg.gemini_max_retries,
        cfg.gemini_timeout_seconds,
    )
    return client.generate_text(
        prompt,
        system_instruction=system_instruction,
        temperature=temperature,
        max_output_tokens=max_output_tokens,
    )


def generate_structured(
    prompt: str,
    response_schema: type[T],
    *,
    system_instruction: str = "",
    temperature: float = 0.2,
    max_output_tokens: int = 2048,
    cfg: Settings = settings,
) -> T:
    client = get_gemini_client(
        cfg.gemini_api_key,
        cfg.chat_model,
        cfg.gemini_max_retries,
        cfg.gemini_timeout_seconds,
    )
    return client.generate_structured(
        prompt,
        response_schema,
        system_instruction=system_instruction,
        temperature=temperature,
        max_output_tokens=max_output_tokens,
    )
