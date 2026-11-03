from __future__ import annotations

import json
import os
import time
import asyncio
import random
from dataclasses import dataclass
from typing import Any

from dotenv import load_dotenv
from openai import (
    APIConnectionError,
    APITimeoutError,
    AsyncOpenAI,
    BadRequestError,
    InternalServerError,
    OpenAI,
    PermissionDeniedError,
    RateLimitError,
    UnprocessableEntityError,
)
from typing import cast

from rt4chart.trace import CaseTrace


class OpenAIJsonError(RuntimeError):
    pass


class ContentFilterError(OpenAIJsonError):
    pass


class DailyBudgetExhaustedError(OpenAIJsonError):
    pass


@dataclass(frozen=True)
class OpenAIJsonClientConfig:
    model: str
    temperature: float = 0.0
    base_url: str | None = None
    max_retries: int = 8
    min_retry_sleep_s: float = 1.0
    max_retry_sleep_s: float = 120.0
    retry_jitter: bool = True
    request_timeout_s: float = 60.0


def _load_openai_api_key() -> str:
    load_dotenv(override=False)
    api_key = os.getenv("GROQ_API_KEY") or os.getenv("MISTRAL_API_KEY") or os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise OpenAIJsonError("Missing env var: GROQ_API_KEY (or MISTRAL_API_KEY)")
    return api_key


def _load_all_api_keys() -> list[str]:
    load_dotenv(override=False)
    keys: list[str] = []
    primary = os.getenv("GROQ_API_KEY")
    if primary:
        keys.append(primary)
    for i in range(1, 10):
        k = os.getenv(f"GROQ_API_KEY_{i}")
        if k:
            keys.append(k)
    if not keys:
        fallback = os.getenv("MISTRAL_API_KEY") or os.getenv("OPENAI_API_KEY")
        if fallback:
            keys.append(fallback)
    if not keys:
        raise OpenAIJsonError("Missing env var: GROQ_API_KEY (or GROQ_API_KEY_1, GROQ_API_KEY_2, ...)")
    return keys


import re

_RETRY_AFTER_RE = re.compile(r"try again in (?:(\d+)m)?(\d+(?:\.\d+)?)s")


def _parse_retry_after_from_body(exc: Exception) -> float | None:
    msg = str(exc)
    m = _RETRY_AFTER_RE.search(msg)
    if not m:
        return None
    minutes = float(m.group(1)) if m.group(1) else 0.0
    seconds = float(m.group(2))
    return minutes * 60 + seconds


def _load_openai_base_url() -> str | None:
    load_dotenv(override=False)
    raw = os.getenv("GROQ_BASE_URL") or os.getenv("MISTRAL_BASE_URL") or os.getenv("OPENAI_BASE_URL")
    if not raw:
        # Fall back to Groq's default if a GROQ_API_KEY is present but no
        # base URL was set. Prevents AsyncOpenAI from silently targeting
        # api.openai.com with a groq key (which 401s) and keeps single-
        # provider setups working without explicit env config.
        if os.getenv("GROQ_API_KEY") or any(os.getenv(f"GROQ_API_KEY_{i}") for i in range(1, 10)):
            return "https://api.groq.com/openai/v1"
        return None
    url = raw.strip()
    return url or None


def _uses_reasoning_effort(model: str) -> bool:
    return model.strip().lower().startswith("gpt-5")


def _is_content_filter_error(exc: Exception) -> bool:
    if isinstance(exc, BadRequestError):
        body = getattr(exc, "body", None)
        if isinstance(body, dict):
            err = body.get("error")
            if isinstance(err, dict) and err.get("code") == "content_filter":
                return True
        # Fallback to message-based detection; Azure-compatible layers sometimes only surface text.
        if "content_filter" in str(exc):
            return True
    return "content_filter" in str(exc)


def _maybe_extract_retry_after_s(exc: Exception) -> float | None:
    """
    Best-effort parse of HTTP Retry-After headers from OpenAI exceptions.

    The OpenAI Python SDK may attach an HTTP response object to exceptions; if present and a Retry-After header
    exists, this returns it as seconds.
    """
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if not headers:
        return None
    try:
        raw = headers.get("retry-after") or headers.get("Retry-After")
    except Exception:  # noqa: BLE001 - best-effort
        return None
    if raw is None:
        return None
    try:
        return float(raw)
    except Exception:  # noqa: BLE001 - best-effort
        return None


def _is_tpd_exhaustion(exc: Exception) -> bool:
    msg = str(exc).lower()
    return "tokens per day" in msg or "(tpd)" in msg


def _is_fatal_client_error(exc: Exception) -> bool:
    if isinstance(exc, BadRequestError):
        msg = str(exc).lower()
        if "invalid model" in msg or "invalid_model" in msg:
            return True
    if isinstance(exc, PermissionDeniedError):
        return True
    if isinstance(exc, UnprocessableEntityError):
        return True
    return False


def _is_retryable_error(exc: Exception) -> bool:
    if _is_fatal_client_error(exc):
        return False
    if isinstance(exc, (APITimeoutError, APIConnectionError, RateLimitError, InternalServerError)):
        return True

    # OpenAI SDK uses httpx under the hood; allow direct httpx timeouts/connection errors too.
    try:
        import httpx

        if isinstance(exc, (httpx.TimeoutException, httpx.ConnectError, httpx.NetworkError)):
            return True
    except Exception:  # noqa: BLE001 - optional dependency surface
        pass

    if isinstance(exc, (TimeoutError, asyncio.TimeoutError)):
        return True
    msg = str(exc).lower()
    return "timed out" in msg or "timeout" in msg


def _compute_retry_sleep_s(*, attempt: int, cfg: OpenAIJsonClientConfig, retry_after_s: float | None) -> float:
    base_s = cfg.min_retry_sleep_s * (2 ** (attempt - 1))
    base_s = min(base_s, cfg.max_retry_sleep_s)
    if retry_after_s is not None:
        base_s = max(base_s, min(retry_after_s + 1.0, cfg.max_retry_sleep_s))
    if not cfg.retry_jitter:
        return base_s
    return (base_s / 2.0) + (random.random() * (base_s / 2.0))


class OpenAIJsonClient:
    def __init__(self, config: OpenAIJsonClientConfig):
        self._config = config
        base_url = config.base_url if config.base_url is not None else _load_openai_base_url()
        self._client = OpenAI(api_key=_load_openai_api_key(), base_url=base_url)

    @property
    def model(self) -> str:
        return self._config.model

    def complete_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        json_schema_hint: str,
        seed: int | None = None,
        trace: CaseTrace | None = None,
        component: str | None = None,
        temperature: float | None = None,
    ) -> dict[str, Any]:
        """
        Return a JSON object (dict) from OpenAI, retrying on invalid JSON.

        json_schema_hint: short textual hint of required keys/types, embedded in retry prompts.
        """
        last_error: Exception | None = None
        for attempt in range(1, self._config.max_retries + 1):
            try:
                if trace is not None:
                    trace.emit(
                        "llm.request",
                        {
                            "component": component or "unknown",
                            "attempt": attempt,
                            "model": self._config.model,
                            "temperature": self._config.temperature if temperature is None else temperature,
                            "seed": seed,
                            "system_prompt": system_prompt,
                            "user_prompt": user_prompt,
                            "response_format": {"type": "json_object"},
                        },
                    )
                kwargs: dict[str, Any] = {
                    "model": self._config.model,
                    "temperature": self._config.temperature if temperature is None else temperature,
                    "timeout": self._config.request_timeout_s,
                    "response_format": {"type": "json_object"},
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                }
                if seed is not None:
                    kwargs["seed"] = seed
                if _uses_reasoning_effort(self._config.model):
                    kwargs["reasoning_effort"] = "high"
                create = cast(Any, self._client.chat.completions.create)
                resp = create(**kwargs)
                content = resp.choices[0].message.content or ""
                if trace is not None:
                    usage_obj = getattr(resp, "usage", None)
                    usage: Any | None = None
                    if usage_obj is not None and hasattr(usage_obj, "model_dump"):
                        usage = cast(Any, usage_obj).model_dump()
                    trace.emit(
                        "llm.response",
                        {
                            "component": component or "unknown",
                            "attempt": attempt,
                            "raw_content": content,
                            "usage": usage,
                        },
                    )
                parsed = json.loads(content)
                if not isinstance(parsed, dict):
                    raise OpenAIJsonError(f"Expected JSON object; got {type(parsed).__name__}")
                return parsed
            except Exception as exc:  # noqa: BLE001 - boundary wrapper
                last_error = exc
                if _is_content_filter_error(exc):
                    if trace is not None:
                        trace.emit(
                            "llm.content_filter",
                            {
                                "component": component or "unknown",
                                "attempt": attempt,
                                "error_type": type(exc).__name__,
                                "error": str(exc),
                            },
                        )
                    raise ContentFilterError(
                        f"content_filter (component={component or 'unknown'}, attempt={attempt}): {exc}"
                    ) from exc
                augment_prompt = isinstance(exc, (json.JSONDecodeError, OpenAIJsonError))
                retryable = augment_prompt or _is_retryable_error(exc)
                if trace is not None:
                    trace.emit(
                        "llm.error",
                        {
                            "component": component or "unknown",
                            "attempt": attempt,
                            "error_type": type(exc).__name__,
                            "error": str(exc),
                            "schema_hint": json_schema_hint,
                            "retryable": retryable,
                        },
                    )
                if attempt >= self._config.max_retries or not retryable:
                    break
                retry_after_s = _maybe_extract_retry_after_s(exc)
                sleep_s = _compute_retry_sleep_s(attempt=attempt, cfg=self._config, retry_after_s=retry_after_s)
                if trace is not None:
                    trace.emit(
                        "llm.retry",
                        {
                            "component": component or "unknown",
                            "attempt": attempt,
                            "sleep_s": sleep_s,
                            "retry_after_s": retry_after_s,
                            "error_type": type(exc).__name__,
                            "error": str(exc),
                        },
                    )
                time.sleep(sleep_s)
                if augment_prompt:
                    system_prompt = (
                        system_prompt
                        + "\n\nYou MUST return valid JSON only. Do not include code fences.\n"
                        + f"Schema hint: {json_schema_hint}\n"
                        + f"Previous error: {type(exc).__name__}: {exc}"
                    )

        raise OpenAIJsonError(f"OpenAI JSON completion failed after retries: {last_error}")


_PROVIDER_UNSUPPORTED_PARAMS: dict[str, set[str]] = {
    "mistral": {"seed"},
    "cerebras": {"seed"},
}


class AsyncOpenAIJsonClient:
    def __init__(self, config: OpenAIJsonClientConfig, *, api_keys: list[str] | None = None, provider: str | None = None):
        self._config = config
        base_url = config.base_url if config.base_url is not None else _load_openai_base_url()
        self._provider = provider or _detect_provider(base_url)
        keys = api_keys if api_keys is not None else _load_all_api_keys()
        self._clients = [AsyncOpenAI(api_key=k, base_url=base_url) for k in keys]
        self._client = self._clients[0]
        self._key_index = 0
        self._exhausted_keys: set[int] = set()
        self._total_tokens = 0

    def _strip_unsupported(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        unsupported = _PROVIDER_UNSUPPORTED_PARAMS.get(self._provider, set())
        for k in unsupported:
            kwargs.pop(k, None)
        return kwargs

    @property
    def total_tokens(self) -> int:
        return self._total_tokens

    def _rotate_key(self) -> None:
        if len(self._clients) <= 1:
            return
        self._key_index = (self._key_index + 1) % len(self._clients)
        self._client = self._clients[self._key_index]

    def _mark_key_exhausted(self) -> bool:
        self._exhausted_keys.add(self._key_index)
        if len(self._exhausted_keys) >= len(self._clients):
            return False
        for i in range(len(self._clients)):
            candidate = (self._key_index + 1 + i) % len(self._clients)
            if candidate not in self._exhausted_keys:
                self._key_index = candidate
                self._client = self._clients[candidate]
                return True
        return False

    def _track_usage(self, resp: Any) -> None:
        usage_obj = getattr(resp, "usage", None)
        if usage_obj is not None:
            total = getattr(usage_obj, "total_tokens", 0)
            if total:
                self._total_tokens += total

    @property
    def model(self) -> str:
        return self._config.model

    async def acomplete_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        json_schema_hint: str,
        seed: int | None = None,
        trace: CaseTrace | None = None,
        component: str | None = None,
        temperature: float | None = None,
    ) -> dict[str, Any]:
        last_error: Exception | None = None
        for attempt in range(1, self._config.max_retries + 1):
            try:
                if trace is not None:
                    trace.emit(
                        "llm.request",
                        {
                            "component": component or "unknown",
                            "attempt": attempt,
                            "model": self._config.model,
                            "temperature": self._config.temperature if temperature is None else temperature,
                            "seed": seed,
                            "system_prompt": system_prompt,
                            "user_prompt": user_prompt,
                            "response_format": {"type": "json_object"},
                        },
                    )

                kwargs: dict[str, Any] = {
                    "model": self._config.model,
                    "temperature": self._config.temperature if temperature is None else temperature,
                    "timeout": self._config.request_timeout_s,
                    "response_format": {"type": "json_object"},
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                }
                if seed is not None:
                    kwargs["seed"] = seed
                if _uses_reasoning_effort(self._config.model):
                    kwargs["reasoning_effort"] = "high"
                self._strip_unsupported(kwargs)
                create = cast(Any, self._client.chat.completions.create)
                resp = await create(**kwargs)
                self._track_usage(resp)
                content = resp.choices[0].message.content or ""
                if trace is not None:
                    usage_obj = getattr(resp, "usage", None)
                    usage: Any | None = None
                    if usage_obj is not None and hasattr(usage_obj, "model_dump"):
                        usage = cast(Any, usage_obj).model_dump()
                    trace.emit(
                        "llm.response",
                        {
                            "component": component or "unknown",
                            "attempt": attempt,
                            "raw_content": content,
                            "usage": usage,
                            "cumulative_tokens": self._total_tokens,
                        },
                    )
                parsed = json.loads(content)
                if not isinstance(parsed, dict):
                    raise OpenAIJsonError(f"Expected JSON object; got {type(parsed).__name__}")
                return parsed
            except Exception as exc:  # noqa: BLE001 - boundary wrapper
                last_error = exc
                if _is_content_filter_error(exc):
                    if trace is not None:
                        trace.emit(
                            "llm.content_filter",
                            {
                                "component": component or "unknown",
                                "attempt": attempt,
                                "error_type": type(exc).__name__,
                                "error": str(exc),
                            },
                        )
                    raise ContentFilterError(
                        f"content_filter (component={component or 'unknown'}, attempt={attempt}): {exc}"
                    ) from exc
                if isinstance(exc, RateLimitError) and _is_tpd_exhaustion(exc):
                    if not self._mark_key_exhausted():
                        raise DailyBudgetExhaustedError(
                            f"All API keys exhausted daily token budget: {exc}"
                        ) from exc
                    continue
                augment_prompt = isinstance(exc, (json.JSONDecodeError, OpenAIJsonError))
                retryable = augment_prompt or _is_retryable_error(exc)
                if trace is not None:
                    trace.emit(
                        "llm.error",
                        {
                            "component": component or "unknown",
                            "attempt": attempt,
                            "error_type": type(exc).__name__,
                            "error": str(exc),
                            "schema_hint": json_schema_hint,
                            "retryable": retryable,
                        },
                    )
                if attempt >= self._config.max_retries or not retryable:
                    break
                retry_after_s = _maybe_extract_retry_after_s(exc) or _parse_retry_after_from_body(exc)
                if isinstance(exc, RateLimitError):
                    self._rotate_key()
                sleep_s = _compute_retry_sleep_s(attempt=attempt, cfg=self._config, retry_after_s=retry_after_s)
                if trace is not None:
                    trace.emit(
                        "llm.retry",
                        {
                            "component": component or "unknown",
                            "attempt": attempt,
                            "sleep_s": sleep_s,
                            "retry_after_s": retry_after_s,
                            "error_type": type(exc).__name__,
                            "error": str(exc),
                        },
                    )
                await asyncio.sleep(sleep_s)
                if augment_prompt:
                    system_prompt = (
                        system_prompt
                        + "\n\nYou MUST return valid JSON only. Do not include code fences.\n"
                        + f"Schema hint: {json_schema_hint}\n"
                        + f"Previous error: {type(exc).__name__}: {exc}"
                    )

        raise OpenAIJsonError(f"OpenAI JSON completion failed after retries: {last_error}")

    async def acomplete_json_schema(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        schema_name: str,
        json_schema: dict[str, Any],
        seed: int | None = None,
        trace: CaseTrace | None = None,
        component: str | None = None,
        temperature: float | None = None,
        strict: bool = True,
    ) -> dict[str, Any]:
        last_error: Exception | None = None
        response_format = {
            "type": "json_schema",
            "json_schema": {
                "name": schema_name,
                "schema": json_schema,
                "strict": strict,
            },
        }
        for attempt in range(1, self._config.max_retries + 1):
            try:
                if trace is not None:
                    trace.emit(
                        "llm.request",
                        {
                            "component": component or "unknown",
                            "attempt": attempt,
                            "model": self._config.model,
                            "temperature": self._config.temperature if temperature is None else temperature,
                            "seed": seed,
                            "system_prompt": system_prompt,
                            "user_prompt": user_prompt,
                            "response_format": response_format,
                        },
                    )
                kwargs: dict[str, Any] = {
                    "model": self._config.model,
                    "temperature": self._config.temperature if temperature is None else temperature,
                    "timeout": self._config.request_timeout_s,
                    "response_format": response_format,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                }
                if seed is not None:
                    kwargs["seed"] = seed
                if _uses_reasoning_effort(self._config.model):
                    kwargs["reasoning_effort"] = "high"
                self._strip_unsupported(kwargs)
                create = cast(Any, self._client.chat.completions.create)
                resp = await create(**kwargs)
                self._track_usage(resp)
                content = resp.choices[0].message.content or ""
                if trace is not None:
                    usage_obj = getattr(resp, "usage", None)
                    usage: Any | None = None
                    if usage_obj is not None and hasattr(usage_obj, "model_dump"):
                        usage = cast(Any, usage_obj).model_dump()
                    trace.emit(
                        "llm.response",
                        {
                            "component": component or "unknown",
                            "attempt": attempt,
                            "raw_content": content,
                            "usage": usage,
                            "cumulative_tokens": self._total_tokens,
                        },
                    )
                parsed = json.loads(content)
                if not isinstance(parsed, dict):
                    raise OpenAIJsonError(f"Expected JSON object; got {type(parsed).__name__}")
                return parsed
            except Exception as exc:  # noqa: BLE001 - boundary wrapper
                last_error = exc
                if _is_content_filter_error(exc):
                    if trace is not None:
                        trace.emit(
                            "llm.content_filter",
                            {
                                "component": component or "unknown",
                                "attempt": attempt,
                                "error_type": type(exc).__name__,
                                "error": str(exc),
                            },
                        )
                    raise ContentFilterError(
                        f"content_filter (component={component or 'unknown'}, attempt={attempt}): {exc}"
                    ) from exc
                if isinstance(exc, RateLimitError) and _is_tpd_exhaustion(exc):
                    if not self._mark_key_exhausted():
                        raise DailyBudgetExhaustedError(
                            f"All API keys exhausted daily token budget: {exc}"
                        ) from exc
                    continue
                retryable = isinstance(exc, (json.JSONDecodeError, OpenAIJsonError)) or _is_retryable_error(exc)
                if trace is not None:
                    trace.emit(
                        "llm.error",
                        {
                            "component": component or "unknown",
                            "attempt": attempt,
                            "error_type": type(exc).__name__,
                            "error": str(exc),
                            "schema_name": schema_name,
                            "retryable": retryable,
                        },
                    )
                if attempt >= self._config.max_retries or not retryable:
                    break
                retry_after_s = _maybe_extract_retry_after_s(exc) or _parse_retry_after_from_body(exc)
                if isinstance(exc, RateLimitError):
                    self._rotate_key()
                sleep_s = _compute_retry_sleep_s(attempt=attempt, cfg=self._config, retry_after_s=retry_after_s)
                if trace is not None:
                    trace.emit(
                        "llm.retry",
                        {
                            "component": component or "unknown",
                            "attempt": attempt,
                            "sleep_s": sleep_s,
                            "retry_after_s": retry_after_s,
                            "error_type": type(exc).__name__,
                            "error": str(exc),
                        },
                    )
                await asyncio.sleep(sleep_s)

        raise OpenAIJsonError(f"OpenAI JSON-schema completion failed after retries: {last_error}")

    async def acomplete_text(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        seed: int | None = None,
        trace: CaseTrace | None = None,
        component: str | None = None,
        temperature: float | None = None,
    ) -> str:
        last_error: Exception | None = None
        for attempt in range(1, self._config.max_retries + 1):
            try:
                if trace is not None:
                    trace.emit(
                        "llm.request",
                        {
                            "component": component or "unknown",
                            "attempt": attempt,
                            "model": self._config.model,
                            "temperature": self._config.temperature if temperature is None else temperature,
                            "seed": seed,
                            "system_prompt": system_prompt,
                            "user_prompt": user_prompt,
                        },
                    )
                reasoning_effort = "high" if _uses_reasoning_effort(self._config.model) else None
                extra: dict[str, Any] = {}
                if seed is not None:
                    extra["seed"] = seed
                if reasoning_effort is not None:
                    extra["reasoning_effort"] = reasoning_effort
                self._strip_unsupported(extra)
                resp = await self._client.chat.completions.create(
                    model=self._config.model,
                    temperature=self._config.temperature if temperature is None else temperature,
                    timeout=self._config.request_timeout_s,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    **extra,
                )
                self._track_usage(resp)
                content = (resp.choices[0].message.content or "").strip()
                if trace is not None:
                    usage_obj = getattr(resp, "usage", None)
                    usage: Any | None = None
                    if usage_obj is not None and hasattr(usage_obj, "model_dump"):
                        usage = cast(Any, usage_obj).model_dump()
                    trace.emit(
                        "llm.response",
                        {
                            "component": component or "unknown",
                            "attempt": attempt,
                            "raw_content": content,
                            "usage": usage,
                            "cumulative_tokens": self._total_tokens,
                        },
                    )
                if not content:
                    raise OpenAIJsonError("Empty text completion")
                return content
            except Exception as exc:  # noqa: BLE001 - boundary wrapper
                last_error = exc
                if _is_content_filter_error(exc):
                    if trace is not None:
                        trace.emit(
                            "llm.content_filter",
                            {
                                "component": component or "unknown",
                                "attempt": attempt,
                                "error_type": type(exc).__name__,
                                "error": str(exc),
                            },
                        )
                    raise ContentFilterError(
                        f"content_filter (component={component or 'unknown'}, attempt={attempt}): {exc}"
                    ) from exc
                if isinstance(exc, RateLimitError) and _is_tpd_exhaustion(exc):
                    if not self._mark_key_exhausted():
                        raise DailyBudgetExhaustedError(
                            f"All API keys exhausted daily token budget: {exc}"
                        ) from exc
                    continue
                retryable = isinstance(exc, OpenAIJsonError) or _is_retryable_error(exc)
                if trace is not None:
                    trace.emit(
                        "llm.error",
                        {
                            "component": component or "unknown",
                            "attempt": attempt,
                            "error_type": type(exc).__name__,
                            "error": str(exc),
                            "retryable": retryable,
                        },
                    )
                if attempt >= self._config.max_retries or not retryable:
                    break
                retry_after_s = _maybe_extract_retry_after_s(exc) or _parse_retry_after_from_body(exc)
                if isinstance(exc, RateLimitError):
                    self._rotate_key()
                sleep_s = _compute_retry_sleep_s(attempt=attempt, cfg=self._config, retry_after_s=retry_after_s)
                if trace is not None:
                    trace.emit(
                        "llm.retry",
                        {
                            "component": component or "unknown",
                            "attempt": attempt,
                            "sleep_s": sleep_s,
                            "retry_after_s": retry_after_s,
                            "error_type": type(exc).__name__,
                            "error": str(exc),
                        },
                    )
                await asyncio.sleep(sleep_s)

        raise OpenAIJsonError(f"OpenAI text completion failed after retries (acomplete_text): {last_error}")

    async def acomplete_text_user_only(
        self,
        *,
        user_prompt: str,
        seed: int | None = None,
        trace: CaseTrace | None = None,
        component: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> str:
        """
        Return a text completion from OpenAI, using ONLY a user message (no system prompt).

        This is needed to mirror upstream prompt-only baselines that rely on a single user prompt.
        """
        last_error: Exception | None = None
        for attempt in range(1, self._config.max_retries + 1):
            try:
                if trace is not None:
                    trace.emit(
                        "llm.request",
                        {
                            "component": component or "unknown",
                            "attempt": attempt,
                            "model": self._config.model,
                            "temperature": self._config.temperature if temperature is None else temperature,
                            "seed": seed,
                            "system_prompt": None,
                            "user_prompt": user_prompt,
                            "max_tokens": max_tokens,
                        },
                    )
                kwargs: dict[str, Any] = {
                    "model": self._config.model,
                    "temperature": self._config.temperature if temperature is None else temperature,
                    "timeout": self._config.request_timeout_s,
                    "max_tokens": max_tokens,
                    "messages": [
                        {"role": "user", "content": user_prompt},
                    ],
                }
                if seed is not None:
                    kwargs["seed"] = seed
                self._strip_unsupported(kwargs)
                create = cast(Any, self._client.chat.completions.create)
                resp = await create(**kwargs)
                self._track_usage(resp)
                self._track_usage(resp)
                content = (resp.choices[0].message.content or "").strip()
                if trace is not None:
                    usage_obj = getattr(resp, "usage", None)
                    usage: Any | None = None
                    if usage_obj is not None and hasattr(usage_obj, "model_dump"):
                        usage = cast(Any, usage_obj).model_dump()
                    trace.emit(
                        "llm.response",
                        {
                            "component": component or "unknown",
                            "attempt": attempt,
                            "raw_content": content,
                            "usage": usage,
                            "cumulative_tokens": self._total_tokens,
                        },
                    )
                if not content:
                    raise OpenAIJsonError("Empty text completion")
                return content
            except Exception as exc:  # noqa: BLE001 - boundary wrapper
                last_error = exc
                if _is_content_filter_error(exc):
                    if trace is not None:
                        trace.emit(
                            "llm.content_filter",
                            {
                                "component": component or "unknown",
                                "attempt": attempt,
                                "error_type": type(exc).__name__,
                                "error": str(exc),
                            },
                        )
                    raise ContentFilterError(
                        f"content_filter (component={component or 'unknown'}, attempt={attempt}): {exc}"
                    ) from exc
                if isinstance(exc, RateLimitError) and _is_tpd_exhaustion(exc):
                    if not self._mark_key_exhausted():
                        raise DailyBudgetExhaustedError(
                            f"All API keys exhausted daily token budget: {exc}"
                        ) from exc
                    continue
                retryable = isinstance(exc, OpenAIJsonError) or _is_retryable_error(exc)
                if trace is not None:
                    trace.emit(
                        "llm.error",
                        {
                            "component": component or "unknown",
                            "attempt": attempt,
                            "error_type": type(exc).__name__,
                            "error": str(exc),
                            "retryable": retryable,
                        },
                    )
                if attempt >= self._config.max_retries or not retryable:
                    break
                retry_after_s = _maybe_extract_retry_after_s(exc) or _parse_retry_after_from_body(exc)
                if isinstance(exc, RateLimitError):
                    self._rotate_key()
                sleep_s = _compute_retry_sleep_s(attempt=attempt, cfg=self._config, retry_after_s=retry_after_s)
                if trace is not None:
                    trace.emit(
                        "llm.retry",
                        {
                            "component": component or "unknown",
                            "attempt": attempt,
                            "sleep_s": sleep_s,
                            "retry_after_s": retry_after_s,
                            "error_type": type(exc).__name__,
                            "error": str(exc),
                        },
                    )
                await asyncio.sleep(sleep_s)

        raise OpenAIJsonError(f"OpenAI text completion failed after retries (acomplete_text_user_only): {last_error}")


# Canonical model IDs are provider-agnostic and use only open-weight, non-proprietary
# families (Meta Llama / Mistral / Qwen). Free-tier accessible on Groq. Deliberately
# no OpenAI-branded IDs (gpt-oss-*, gpt-*): user policy is open-source only, and the
# `openai/gpt-oss-120b` route on Groq is paid-tier-locked (403 tier_not_allowed) which
# previously stalled Gate 1 runs.
_PROVIDER_MODEL_MAP: dict[str, dict[str, str]] = {
    "groq": {
        "llama-3.1-8b": "llama-3.1-8b-instant",
        "llama-3.3-70b": "llama-3.3-70b-versatile",
        "qwen3-32b": "qwen/qwen3-32b",
    },
    "mistral": {
        "llama-3.1-8b": "mistral-small-latest",
        "llama-3.3-70b": "open-mistral-nemo",
        "qwen3-32b": "mistral-small-latest",
    },
    "together": {
        "llama-3.1-8b": "meta-llama/Llama-3.1-8B-Instruct-Turbo",
        "llama-3.3-70b": "meta-llama/Llama-3.3-70B-Instruct-Turbo",
        "qwen3-32b": "Qwen/Qwen2.5-32B-Instruct-Turbo",
    },
    "cerebras": {
        "llama-3.1-8b": "llama3.1-8b",
        "llama-3.3-70b": "llama-3.3-70b",
        "qwen3-32b": "llama-3.3-70b",
    },
}


def _detect_provider(base_url: str | None) -> str:
    # base_url can be None when no *_BASE_URL env is set; default to groq
    # since every supported provider in this codebase speaks OpenAI JSON mode
    # and groq is the free-tier default we ship with.
    if not base_url:
        return "groq"
    url = base_url.lower()
    if "groq" in url:
        return "groq"
    if "mistral" in url:
        return "mistral"
    if "together" in url:
        return "together"
    if "cerebras" in url:
        return "cerebras"
    return "groq"


def _map_model(model: str, provider: str) -> str:
    provider_map = _PROVIDER_MODEL_MAP.get(provider, {})
    return provider_map.get(model, model)


def _load_provider_configs() -> list[tuple[str, list[str], str]]:
    load_dotenv(override=False)
    providers: list[tuple[str, list[str], str]] = []

    groq_keys: list[str] = []
    primary = os.getenv("GROQ_API_KEY")
    if primary:
        groq_keys.append(primary)
    for i in range(1, 10):
        k = os.getenv(f"GROQ_API_KEY_{i}")
        if k:
            groq_keys.append(k)
    groq_url = os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1")
    if groq_keys:
        providers.append((groq_url, groq_keys, "groq"))

    mistral_key = os.getenv("MISTRAL_API_KEY")
    mistral_url = os.getenv("MISTRAL_BASE_URL", "https://api.mistral.ai/v1")
    if mistral_key:
        providers.append((mistral_url, [mistral_key], "mistral"))

    together_key = os.getenv("TOGETHER_API_KEY")
    together_url = os.getenv("TOGETHER_BASE_URL", "https://api.together.xyz/v1")
    if together_key:
        providers.append((together_url, [together_key], "together"))

    cerebras_key = os.getenv("CEREBRAS_API_KEY")
    cerebras_url = os.getenv("CEREBRAS_BASE_URL", "https://api.cerebras.ai/v1")
    if cerebras_key:
        providers.append((cerebras_url, [cerebras_key], "cerebras"))

    return providers


class MultiProviderClient:
    def __init__(self, config: OpenAIJsonClientConfig):
        provider_cfgs = _load_provider_configs()
        if not provider_cfgs:
            raise OpenAIJsonError("No API keys configured for any provider")

        self._clients: list[AsyncOpenAIJsonClient] = []
        self._provider_names: list[str] = []
        for base_url, keys, provider_name in provider_cfgs:
            mapped_model = _map_model(config.model, provider_name)
            cfg = OpenAIJsonClientConfig(
                model=mapped_model,
                temperature=config.temperature,
                base_url=base_url,
                max_retries=config.max_retries,
                min_retry_sleep_s=config.min_retry_sleep_s,
                max_retry_sleep_s=config.max_retry_sleep_s,
                retry_jitter=config.retry_jitter,
                request_timeout_s=config.request_timeout_s,
            )
            self._clients.append(AsyncOpenAIJsonClient(cfg, api_keys=keys, provider=provider_name))
            self._provider_names.append(provider_name)
        self._active_index = 0
        print(f"MultiProvider: {len(self._clients)} providers — "
              + ", ".join(f"{n}({c.model})" for n, c in zip(self._provider_names, self._clients)))

    @property
    def model(self) -> str:
        return self._clients[self._active_index].model

    @property
    def total_tokens(self) -> int:
        return sum(c.total_tokens for c in self._clients)

    def _should_failover(self, exc: Exception) -> bool:
        if isinstance(exc, DailyBudgetExhaustedError):
            return True
        if isinstance(exc, OpenAIJsonError):
            return True
        if _is_fatal_client_error(exc):
            return True
        return False

    async def acomplete_json(self, **kwargs: Any) -> dict[str, Any]:
        last_exc: Exception | None = None
        for i in range(len(self._clients)):
            idx = (self._active_index + i) % len(self._clients)
            try:
                result = await self._clients[idx].acomplete_json(**kwargs)
                self._active_index = idx
                return result
            except Exception as exc:
                last_exc = exc
                if self._should_failover(exc) and i < len(self._clients) - 1:
                    continue
                raise
        raise last_exc  # type: ignore[misc]

    async def acomplete_text(self, **kwargs: Any) -> str:
        last_exc: Exception | None = None
        for i in range(len(self._clients)):
            idx = (self._active_index + i) % len(self._clients)
            try:
                result = await self._clients[idx].acomplete_text(**kwargs)
                self._active_index = idx
                return result
            except Exception as exc:
                last_exc = exc
                if self._should_failover(exc) and i < len(self._clients) - 1:
                    continue
                raise
        raise last_exc  # type: ignore[misc]

    async def acomplete_json_schema(self, **kwargs: Any) -> dict[str, Any]:
        last_exc: Exception | None = None
        for i in range(len(self._clients)):
            idx = (self._active_index + i) % len(self._clients)
            try:
                result = await self._clients[idx].acomplete_json_schema(**kwargs)
                self._active_index = idx
                return result
            except Exception as exc:
                last_exc = exc
                if self._should_failover(exc) and i < len(self._clients) - 1:
                    continue
                raise
        raise last_exc  # type: ignore[misc]

    async def acomplete_text_user_only(self, **kwargs: Any) -> str:
        last_exc: Exception | None = None
        for i in range(len(self._clients)):
            idx = (self._active_index + i) % len(self._clients)
            try:
                result = await self._clients[idx].acomplete_text_user_only(**kwargs)
                self._active_index = idx
                return result
            except Exception as exc:
                last_exc = exc
                if self._should_failover(exc) and i < len(self._clients) - 1:
                    continue
                raise
        raise last_exc  # type: ignore[misc]
