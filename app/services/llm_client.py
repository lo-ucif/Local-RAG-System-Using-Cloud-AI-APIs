"""Dedicated cloud LLM client built on LangChain's official `ChatGroq` integration."""

from __future__ import annotations

import sys

from groq import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    RateLimitError,
)
from langchain_core.messages import HumanMessage
from langchain_groq import ChatGroq
from pydantic import SecretStr

from app.core.config import Settings, get_settings

DEFAULT_TEST_PROMPT = "Reply with a short confirmation that the API connection is working."


class LLMClientError(Exception):
    """Base exception for cloud LLM client failures."""


class MissingAPIKeyError(LLMClientError):
    """Raised when the API key for the configured provider is missing."""


class InvalidAPIKeyError(LLMClientError):
    """Raised when the configured API key is rejected by the provider."""


class LLMConnectionError(LLMClientError):
    """Raised when a network or timeout error prevents reaching the provider."""


class LLMRateLimitError(LLMClientError):
    """Raised when the provider rejects a request due to rate limiting."""


class UnsupportedProviderError(LLMClientError):
    """Raised when the configured LLM_PROVIDER has no client implementation installed."""


def get_llm_client(
    settings: Settings | None = None,
    *,
    temperature: float = 0.0,
    max_tokens: int = 512,
) -> ChatGroq:
    """Create and return an authenticated `ChatGroq` client using `GROQ_API_KEY`."""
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
    return ChatGroq(
        model=model_name,
        api_key=SecretStr(api_key),
        temperature=temperature,
        max_tokens=max_tokens,
    )


def translate_groq_error(exc: Exception, provider: str = "groq") -> LLMClientError:
    """Map Groq SDK exceptions to project-level `LLMClientError` subclasses."""
    if isinstance(exc, AuthenticationError):
        return InvalidAPIKeyError(
            f"Invalid API key for provider '{provider}'. "
            "Verify GROQ_API_KEY in your .env file."
        )
    if isinstance(exc, RateLimitError):
        return LLMRateLimitError(
            f"Rate limit reached for provider '{provider}'. Please wait and try again."
        )
    if isinstance(exc, (APIConnectionError, APITimeoutError)):
        return LLMConnectionError(
            f"Could not connect to provider '{provider}': {exc}"
        )
    if isinstance(exc, APIStatusError):
        return LLMClientError(
            f"API error from '{provider}' (status {exc.status_code}): {exc.message}"
        )
    return LLMClientError(f"LLM error from '{provider}': {exc}")


def test_llm_connection(
    prompt: str = DEFAULT_TEST_PROMPT,
    settings: Settings | None = None,
) -> str:
    """Send a simple test request to Groq via `ChatGroq` and return the reply."""
    cfg = settings or get_settings()
    client = get_llm_client(cfg, temperature=0.0, max_tokens=64)

    try:
        response = client.invoke([HumanMessage(content=prompt)])
    except (
        AuthenticationError,
        RateLimitError,
        APIConnectionError,
        APITimeoutError,
        APIStatusError,
    ) as exc:
        raise translate_groq_error(exc, cfg.llm_provider) from exc

    content = str(response.content).strip() if response.content else ""
    if not content:
        raise LLMClientError(f"Empty response received from provider '{cfg.llm_provider}'.")
    return content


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
