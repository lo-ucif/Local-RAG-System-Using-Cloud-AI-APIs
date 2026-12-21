"""Dedicated cloud LLM client built on LangChain's official `ChatGroq` integration.

Provides:
- Validated `ChatGroq` initialization with safe token/timeout defaults.
- Controlled exponential-backoff retries for transient errors only.
- Robust extraction for string and structured `AIMessage.content` responses.
- Detailed, secret-free diagnostic logging (provider, model, status, finish reason,
  token usage including reasoning tokens).
"""

from __future__ import annotations

import logging
import sys
import time
from collections.abc import Sequence
from typing import Any

from groq import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    RateLimitError,
)
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_groq import ChatGroq
from pydantic import SecretStr

from app.core.config import Settings, get_settings

logger = logging.getLogger(__name__)

DEFAULT_TEST_PROMPT = "Reply with a short confirmation that the API connection is working."
BASE_RETRY_DELAY_SECONDS = 0.5


class LLMClientError(Exception):
    """Base exception for cloud LLM client failures."""


class MissingAPIKeyError(LLMClientError):
    """Raised when the API key for the configured provider is missing."""


class InvalidAPIKeyError(LLMClientError):
    """Raised when the configured API key is rejected by the provider (401)."""


class InvalidModelError(LLMClientError):
    """Raised when the configured model is invalid or unavailable (400/404)."""


class LLMTokenLimitError(LLMClientError):
    """Raised when token limits prevent generating a visible answer."""


class LLMEmptyResponseError(LLMClientError):
    """Raised when the provider returns a None, empty, or whitespace-only answer."""


class LLMConnectionError(LLMClientError):
    """Raised when a network or timeout error prevents reaching the provider."""


class LLMRateLimitError(LLMClientError):
    """Raised when the provider rejects a request due to rate limiting (429)."""


class UnsupportedProviderError(LLMClientError):
    """Raised when the configured LLM_PROVIDER has no client implementation installed."""


def get_llm_client(
    settings: Settings | None = None,
    *,
    temperature: float | None = None,
    max_tokens: int | None = None,
    request_timeout: float | None = None,
) -> ChatGroq:
    """Create and return an authenticated `ChatGroq` client using `GROQ_API_KEY`.

    Note: `max_retries` is set to 0 on the underlying SDK client so that
    `invoke_with_retry()` owns retry policy deterministically without double retries.
    """
    cfg = settings or get_settings()

    if cfg.llm_provider != "groq":
        raise UnsupportedProviderError(
            f"Provider '{cfg.llm_provider}' is not configured with an SDK yet. "
            "Set LLM_PROVIDER=groq in your .env file."
        )

    api_key = cfg.get_api_key_for_provider("groq")
    if not api_key:
        raise MissingAPIKeyError(
            "Missing GROQ_API_KEY. Set GROQ_API_KEY in your local .env file "
            "before calling the Groq API."
        )

    model_name = cfg.get_groq_model()
    resolved_temp = cfg.llm_temperature if temperature is None else temperature
    resolved_max_tokens = cfg.llm_max_tokens if max_tokens is None else max_tokens
    resolved_timeout = cfg.llm_request_timeout if request_timeout is None else request_timeout

    return ChatGroq(
        model=model_name,
        api_key=SecretStr(api_key),
        temperature=resolved_temp,
        max_tokens=resolved_max_tokens,
        request_timeout=resolved_timeout,
        max_retries=0,
    )


def _is_transient_error(exc: Exception) -> bool:
    if isinstance(exc, (RateLimitError, APIConnectionError, APITimeoutError)):
        return True
    if isinstance(exc, APIStatusError):
        return exc.status_code >= 500
    return False


def translate_groq_error(exc: Exception, provider: str = "groq", model: str = "") -> LLMClientError:
    """Map Groq SDK exceptions to detailed `LLMClientError` subclasses."""
    status_code = getattr(exc, "status_code", None)
    model_hint = f", model='{model}'" if model else ""

    if isinstance(exc, AuthenticationError) or status_code == 401:
        logger.warning(
            "LLM auth failure: provider=%s%s status=%s", provider, model_hint, status_code
        )
        return InvalidAPIKeyError(
            f"Invalid API key for provider '{provider}' (status 401). "
            "Verify GROQ_API_KEY in your .env file."
        )

    if isinstance(exc, RateLimitError) or status_code == 429:
        logger.warning(
            "LLM rate limit: provider=%s%s status=%s", provider, model_hint, status_code
        )
        return LLMRateLimitError(
            f"Rate limit reached for provider '{provider}' (status 429){model_hint}. "
            "Please wait and try again."
        )

    if isinstance(exc, APITimeoutError):
        logger.warning("LLM request timeout: provider=%s%s", provider, model_hint)
        return LLMConnectionError(
            f"Request to provider '{provider}' timed out{model_hint}."
        )

    if isinstance(exc, APIConnectionError):
        logger.warning("LLM connection error: provider=%s%s", provider, model_hint)
        return LLMConnectionError(
            f"Could not connect to provider '{provider}'{model_hint}: {exc}"
        )

    if isinstance(exc, APIStatusError):
        detail = str(getattr(exc, "message", exc))
        lower_detail = detail.lower()
        logger.warning(
            "LLM API status error: provider=%s%s status=%s",
            provider,
            model_hint,
            exc.status_code,
        )
        if exc.status_code in {400, 404}:
            if any(term in lower_detail for term in ("context length", "max_tokens", "token limit", "too large")):
                return LLMTokenLimitError(
                    f"Token limit exceeded for provider '{provider}' "
                    f"(status {exc.status_code}){model_hint}: {detail}"
                )
            if "model" in lower_detail and any(
                term in lower_detail for term in ("not found", "does not exist", "decommissioned", "invalid", "unsupported")
            ):
                return InvalidModelError(
                    f"Invalid or unavailable model for provider '{provider}' "
                    f"(status {exc.status_code}){model_hint}: {detail}"
                )
        return LLMClientError(
            f"API error from '{provider}' (status {exc.status_code}){model_hint}: {detail}"
        )

    return LLMClientError(f"LLM error from '{provider}'{model_hint}: {exc}")


def _validate_messages(messages: Sequence[BaseMessage]) -> list[BaseMessage]:
    if not messages:
        raise LLMClientError("Cannot invoke LLM with an empty message list.")

    validated = list(messages)
    for idx, msg in enumerate(validated):
        content = msg.content
        if isinstance(content, str) and not content.strip():
            raise LLMClientError(f"Message at index {idx} ({msg.type}) has empty content.")
        if content is None:
            raise LLMClientError(f"Message at index {idx} ({msg.type}) has None content.")
    return validated


def _extract_safe_metadata(response: Any) -> dict[str, Any]:
    raw_meta = getattr(response, "response_metadata", None) or {}
    token_usage = raw_meta.get("token_usage") or {}
    completion_details = token_usage.get("completion_tokens_details") or {}
    return {
        "model_name": raw_meta.get("model_name"),
        "finish_reason": raw_meta.get("finish_reason"),
        "service_tier": raw_meta.get("service_tier"),
        "prompt_tokens": token_usage.get("prompt_tokens"),
        "completion_tokens": token_usage.get("completion_tokens"),
        "total_tokens": token_usage.get("total_tokens"),
        "reasoning_tokens": completion_details.get("reasoning_tokens"),
    }


def extract_response_text(
    response: Any,
    *,
    provider: str = "groq",
    model: str = "",
) -> str:
    """Extract non-empty final answer text from an LLM response with diagnostics.

    Supports both plain-string `AIMessage.content` and structured list content
    blocks (joining only `text` blocks). Raises `LLMTokenLimitError` when a
    reasoning model exhausts `max_tokens` (`finish_reason='length'`) before
    emitting visible content, and `LLMEmptyResponseError` for other empty replies.
    """
    if response is None:
        raise LLMEmptyResponseError(f"Null response received from provider '{provider}'.")

    meta = _extract_safe_metadata(response)
    finish_reason = meta["finish_reason"]
    logger.debug(
        "LLM response received: provider=%s model=%s finish_reason=%s "
        "prompt_tokens=%s completion_tokens=%s total_tokens=%s reasoning_tokens=%s",
        provider,
        meta["model_name"] or model,
        finish_reason,
        meta["prompt_tokens"],
        meta["completion_tokens"],
        meta["total_tokens"],
        meta["reasoning_tokens"],
    )

    raw_content = getattr(response, "content", None)
    text = ""

    if isinstance(raw_content, str):
        text = raw_content.strip()
    elif isinstance(raw_content, list):
        parts: list[str] = []
        for block in raw_content:
            if isinstance(block, str):
                if block.strip():
                    parts.append(block.strip())
            elif isinstance(block, dict):
                block_type = str(block.get("type", "")).lower()
                if block_type in {"thinking", "reasoning"}:
                    continue
                if isinstance(block.get("text"), str) and block["text"].strip():
                    parts.append(block["text"].strip())
        text = "\n".join(parts).strip()
    elif raw_content is None:
        text = ""
    else:
        raise LLMClientError(
            f"Unexpected response content type '{type(raw_content).__name__}' "
            f"from provider '{provider}'."
        )

    if not text:
        reasoning_tokens = meta["reasoning_tokens"]
        if finish_reason == "length":
            raise LLMTokenLimitError(
                f"Provider '{provider}' (model='{meta['model_name'] or model}') hit token limit "
                f"(finish_reason='length', completion_tokens={meta['completion_tokens']}, "
                f"reasoning_tokens={reasoning_tokens}) before producing visible answer text. "
                "Increase LLM_MAX_TOKENS in your .env file."
            )
        raise LLMEmptyResponseError(
            f"Empty response received from provider '{provider}' "
            f"(model='{meta['model_name'] or model}', finish_reason={finish_reason!r}, "
            f"completion_tokens={meta['completion_tokens']}, "
            f"reasoning_tokens={reasoning_tokens})."
        )

    return text


def invoke_with_retry(
    client: Any,
    messages: Sequence[BaseMessage],
    *,
    provider: str = "groq",
    model: str = "",
    max_retries: int = 2,
    base_delay: float = BASE_RETRY_DELAY_SECONDS,
) -> Any:
    """Invoke the LLM client with exponential-backoff retries on transient errors only."""
    validated_messages = _validate_messages(messages)
    attempts = max(0, max_retries) + 1

    for attempt in range(1, attempts + 1):
        try:
            return client.invoke(validated_messages)
        except (
            AuthenticationError,
            RateLimitError,
            APIConnectionError,
            APITimeoutError,
            APIStatusError,
        ) as exc:
            if attempt < attempts and _is_transient_error(exc):
                delay = base_delay * (2 ** (attempt - 1))
                logger.warning(
                    "Transient LLM error (attempt %d/%d, provider=%s, model=%s, status=%s); "
                    "retrying in %.2fs",
                    attempt,
                    attempts,
                    provider,
                    model,
                    getattr(exc, "status_code", None),
                    delay,
                )
                time.sleep(delay)
                continue
            raise translate_groq_error(exc, provider=provider, model=model) from exc

    raise LLMClientError(f"LLM invocation exhausted retries for provider '{provider}'.")


def test_llm_connection(
    prompt: str = DEFAULT_TEST_PROMPT,
    settings: Settings | None = None,
) -> str:
    """Send a simple test request to Groq via `ChatGroq` and return the reply."""
    cfg = settings or get_settings()
    model_name = cfg.get_groq_model()
    # Reserve enough tokens for reasoning models (e.g. openai/gpt-oss-20b) to emit a reply.
    client = get_llm_client(cfg, temperature=0.0, max_tokens=max(512, cfg.llm_max_tokens))

    response = invoke_with_retry(
        client,
        [HumanMessage(content=prompt)],
        provider=cfg.llm_provider,
        model=model_name,
        max_retries=cfg.llm_max_retries,
    )
    return extract_response_text(response, provider=cfg.llm_provider, model=model_name)


def main() -> int:
    """CLI entrypoint to verify the configured Groq `ChatGroq` connection."""
    cfg = get_settings()
    print(f"Testing connection to provider='{cfg.llm_provider}', model='{cfg.get_groq_model()}'...")
    try:
        reply = test_llm_connection(settings=cfg)
    except LLMClientError as exc:
        print(f"Connection test FAILED: {exc}", file=sys.stderr)
        return 1

    print("Connection test SUCCEEDED.")
    print(f"Response: {reply}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
