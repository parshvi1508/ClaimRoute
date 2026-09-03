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
    RateLimitError,
)
from typing import cast

from rt4chart.trace import CaseTrace


class OpenAIJsonError(RuntimeError):
    pass


class ContentFilterError(OpenAIJsonError):
    pass


@dataclass(frozen=True)
class OpenAIJsonClientConfig:
    model: str
    temperature: float = 0.0
    base_url: str | None = None
    max_retries: int = 3
    min_retry_sleep_s: float = 0.5
    max_retry_sleep_s: float = 8.0
    retry_jitter: bool = True
    request_timeout_s: float = 60.0


def _load_openai_api_key() -> str:
    load_dotenv(override=False)
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise OpenAIJsonError("Missing env var: OPENAI_API_KEY")
    return api_key


def _load_openai_base_url() -> str | None:
    """
    Optional OpenAI-compatible base URL override.

    This enables routing through OpenAI-compatible gateways/proxies (e.g., for non-OpenAI models)
    without changing call sites.
    """
    load_dotenv(override=False)
    raw = os.getenv("OPENAI_BASE_URL")
    if not raw:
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


def _is_retryable_error(exc: Exception) -> bool:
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
        base_s = max(base_s, retry_after_s)
    if not cfg.retry_jitter:
        return base_s
    # Equal-jitter backoff: [base/2, base]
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


class AsyncOpenAIJsonClient:
    def __init__(self, config: OpenAIJsonClientConfig):
        self._config = config
        base_url = config.base_url if config.base_url is not None else _load_openai_base_url()
        self._client = AsyncOpenAI(api_key=_load_openai_api_key(), base_url=base_url)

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
                create = cast(Any, self._client.chat.completions.create)
                resp = await create(**kwargs)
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
                create = cast(Any, self._client.chat.completions.create)
                resp = await create(**kwargs)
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
                await asyncio.sleep(sleep_s)

        raise OpenAIJsonError(f"OpenAI text completion failed after retries: {last_error}")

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
                create = cast(Any, self._client.chat.completions.create)
                resp = await create(**kwargs)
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
                await asyncio.sleep(sleep_s)

        raise OpenAIJsonError(f"OpenAI text completion failed after retries: {last_error}")
