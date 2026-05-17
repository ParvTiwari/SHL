"""Groq client wrapper with JSON-mode and retries.

We isolate all SDK contact here so the agent stays pure: build a prompt,
call ``chat_json``, get back a parsed dict (or a raised exception). The
agent then runs deterministic post-processing on that dict.
"""
from __future__ import annotations

import json
import logging
from typing import Any

from groq import APIError, APIStatusError, Groq
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from .config import get_settings

log = logging.getLogger(__name__)


class LLMError(RuntimeError):
    """Raised when we cannot get a usable JSON response from the LLM."""


_client_singleton: Groq | None = None


def _client() -> Groq:
    global _client_singleton
    if _client_singleton is None:
        settings = get_settings()
        if not settings.groq_api_key:
            raise LLMError("GROQ_API_KEY is not set.")
        _client_singleton = Groq(api_key=settings.groq_api_key, timeout=settings.llm_timeout_seconds)
    return _client_singleton


@retry(
    reraise=True,
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=0.5, min=0.5, max=4),
    retry=retry_if_exception_type((APIError, APIStatusError)),
)
def _do_call(messages: list[dict], temperature: float, max_tokens: int) -> str:
    settings = get_settings()
    resp = _client().chat.completions.create(
        model=settings.groq_model,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
        response_format={"type": "json_object"},
    )
    return resp.choices[0].message.content or ""


def chat_json(
    system: str,
    user: str,
    *,
    temperature: float = 0.2,
    max_tokens: int = 800,
) -> dict[str, Any]:
    """Single round-trip JSON call. Returns a parsed dict.

    Raises ``LLMError`` if the model returns unparseable JSON after retries.
    """
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    try:
        raw = _do_call(messages, temperature=temperature, max_tokens=max_tokens)
    except Exception as e:  # noqa: BLE001 — Groq SDK may raise httpx exceptions too
        log.warning("LLM call failed: %s", e)
        raise LLMError(f"LLM call failed: {e}") from e

    raw = raw.strip()
    if not raw:
        raise LLMError("LLM returned empty response.")
    try:
        return json.loads(raw)
    except json.JSONDecodeError as e:
        # Sometimes JSON mode wraps things in markdown despite our best efforts.
        # Try to extract the largest JSON object substring.
        start = raw.find("{")
        end = raw.rfind("}")
        if start != -1 and end > start:
            try:
                return json.loads(raw[start : end + 1])
            except json.JSONDecodeError:
                pass
        log.warning("LLM returned non-JSON: %r", raw[:200])
        raise LLMError(f"LLM returned non-JSON: {e}") from e
