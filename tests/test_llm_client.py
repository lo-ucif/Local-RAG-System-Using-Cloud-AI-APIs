"""Tests for hardened Groq LLM client, extraction, error mapping, and retries."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import httpx
import pytest
from groq import (
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    RateLimitError,
)
from langchain_core.messages import AIMessage, HumanMessage

from app.core.config import Settings
from app.services.llm_client import (
    InvalidAPIKeyError,
    InvalidModelError,
    LLMClientError,
    LLMConnectionError,
    LLMEmptyResponseError,
    LLMRateLimitError,
    LLMTokenLimitError,
    extract_response_text,
    get_llm_client,
    invoke_with_retry,
)


def _response(status_code: int) -> httpx.Response:
    req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    return httpx.Response(status_code=status_code, request=req)


def test_get_llm_client_defaults_support_reasoning_models() -> None:
    cfg = Settings(_env_file=None, LLM_PROVIDER="groq", GROQ_API_KEY="gsk-test-key")  # type: ignore[call-arg]
    client = get_llm_client(cfg)
    assert client.max_tokens == 2048
    assert client.request_timeout == 30.0
    assert client.max_retries == 0


def test_extract_response_text_handles_string_and_structured_blocks() -> None:
    plain = AIMessage(
        content="  Clean answer.  ",
        response_metadata={"finish_reason": "stop", "model_name": "openai/gpt-oss-20b"},
    )
    assert extract_response_text(plain) == "Clean answer."

    structured = AIMessage(
        content=[
            {"type": "reasoning", "text": "internal thought"},
            {"type": "text", "text": "Final answer line 1."},
            {"type": "text", "text": "Line 2."},
        ],
        response_metadata={"finish_reason": "stop"},
    )
    assert extract_response_text(structured) == "Final answer line 1.\nLine 2."


def test_extract_response_text_detects_token_limit_and_empty_responses() -> None:
    exhausted = AIMessage(
        content="",
        response_metadata={
            "finish_reason": "length",
            "model_name": "openai/gpt-oss-20b",
            "token_usage": {
                "completion_tokens": 128,
                "completion_tokens_details": {"reasoning_tokens": 126},
            },
        },
    )
    with pytest.raises(LLMTokenLimitError, match="reasoning_tokens=126"):
        extract_response_text(exhausted)

    empty_stop = AIMessage(
        content="   ",
        response_metadata={"finish_reason": "stop", "model_name": "openai/gpt-oss-20b"},
    )
    with pytest.raises(LLMEmptyResponseError, match="finish_reason='stop'"):
        extract_response_text(empty_stop)

    with pytest.raises(LLMEmptyResponseError):
        extract_response_text(None)

    weird = MagicMock(content=12345, response_metadata={})
    with pytest.raises(LLMClientError, match="Unexpected response content type"):
        extract_response_text(weird)


def test_invoke_with_retry_retries_transient_errors_with_backoff() -> None:
    mock_client = MagicMock()
    mock_client.invoke.side_effect = [
        RateLimitError("rate limit", response=_response(429), body=None),
        RateLimitError("rate limit", response=_response(429), body=None),
        AIMessage(content="Succeeded on attempt 3."),
    ]

    with patch("app.services.llm_client.time.sleep") as mock_sleep:
        res = invoke_with_retry(
            mock_client,
            [HumanMessage(content="Hello")],
            max_retries=2,
            base_delay=0.5,
        )

    assert res.content == "Succeeded on attempt 3."
    assert mock_client.invoke.call_count == 3
    assert [call.args[0] for call in mock_sleep.call_args_list] == [0.5, 1.0]


def test_invoke_with_retry_does_not_retry_auth_or_invalid_model() -> None:
    auth_client = MagicMock()
    auth_client.invoke.side_effect = AuthenticationError(
        "unauthorized", response=_response(401), body=None
    )
    with pytest.raises(InvalidAPIKeyError):
        invoke_with_retry(auth_client, [HumanMessage(content="Hi")], max_retries=2)
    assert auth_client.invoke.call_count == 1

    model_client = MagicMock()
    model_client.invoke.side_effect = APIStatusError(
        "The model 'bad-model' does not exist or you do not have access.",
        response=_response(404),
        body=None,
    )
    with pytest.raises(InvalidModelError):
        invoke_with_retry(model_client, [HumanMessage(content="Hi")], model="bad-model", max_retries=2)
    assert model_client.invoke.call_count == 1


def test_error_mapping_for_token_limit_rate_limit_and_timeout() -> None:
    token_client = MagicMock()
    token_client.invoke.side_effect = APIStatusError(
        "Please reduce the length of the messages (max_tokens exceeded).",
        response=_response(400),
        body=None,
    )
    with pytest.raises(LLMTokenLimitError):
        invoke_with_retry(token_client, [HumanMessage(content="Hi")], max_retries=0)

    rate_client = MagicMock()
    rate_client.invoke.side_effect = RateLimitError(
        "too many requests", response=_response(429), body=None
    )
    with pytest.raises(LLMRateLimitError):
        invoke_with_retry(rate_client, [HumanMessage(content="Hi")], max_retries=0)

    timeout_client = MagicMock()
    timeout_client.invoke.side_effect = APITimeoutError(request=_response(504).request)
    with pytest.raises(LLMConnectionError, match="timed out"):
        invoke_with_retry(timeout_client, [HumanMessage(content="Hi")], max_retries=0)


def test_validate_messages_rejects_empty_prompts() -> None:
    mock_client = MagicMock()
    with pytest.raises(LLMClientError, match="empty message list"):
        invoke_with_retry(mock_client, [])
    with pytest.raises(LLMClientError, match="empty content"):
        invoke_with_retry(mock_client, [HumanMessage(content="   ")])
