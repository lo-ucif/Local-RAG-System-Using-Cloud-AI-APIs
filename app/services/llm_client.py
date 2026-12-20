"""Dedicated cloud LLM API client module."""

import sys

from groq import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    Groq,
    RateLimitError,
)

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


def get_llm_client(settings: Settings | None = None) -> Groq:
    """Create and return an authenticated client for the configured provider."""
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

    return Groq(api_key=api_key)


def test_llm_connection(
    prompt: str = DEFAULT_TEST_PROMPT,
    settings: Settings | None = None,
) -> str:
    """Send a simple test request to the configured cloud AI API and return the reply."""
    cfg = settings or get_settings()
    client = get_llm_client(cfg)

    try:
        response = client.chat.completions.create(
            model=cfg.llm_model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=64,
            temperature=0,
        )
    except AuthenticationError as exc:
        raise InvalidAPIKeyError(
            f"Invalid API key for provider '{cfg.llm_provider}'. "
            "Verify GROQ_API_KEY in your .env file."
        ) from exc
    except RateLimitError as exc:
        raise LLMRateLimitError(
            f"Rate limit reached for provider '{cfg.llm_provider}'. "
            "Please wait and try again."
        ) from exc
    except (APIConnectionError, APITimeoutError) as exc:
        raise LLMConnectionError(
            f"Could not connect to provider '{cfg.llm_provider}': {exc}"
        ) from exc
    except APIStatusError as exc:
        raise LLMClientError(
            f"API error from '{cfg.llm_provider}' (status {exc.status_code}): {exc.message}"
        ) from exc

    content = response.choices[0].message.content if response.choices else None
    if not content:
        raise LLMClientError(f"Empty response received from provider '{cfg.llm_provider}'.")
    return content.strip()


def main() -> int:
    """CLI entrypoint to verify the configured cloud LLM API connection."""
    cfg = get_settings()
    print(f"Testing connection to provider='{cfg.llm_provider}', model='{cfg.llm_model}'...")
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
