"""Tests for the GPT-6.2 Sol model."""

import json
from unittest.mock import patch

import pytest

from fence.models.openai import GPT4o, GPT62Sol
from fence.templates.messages import Message, Messages


def test_gpt62_sol_init():
    """Check that GPT-6.2 Sol is initialized correctly."""
    gpt = GPT62Sol(source="test", api_key="dummy_key")

    assert gpt.source == "test"
    assert gpt.model_id == "gpt-6.2-sol"
    assert gpt.model_name == "GPT 6.2 sol"


def test_gpt62_sol_default_parameters():
    """Check that unsupported parameters are removed."""
    gpt = GPT62Sol(api_key="dummy_key")

    assert "temperature" not in gpt.model_kwargs
    assert "max_tokens" not in gpt.model_kwargs
    assert gpt.model_kwargs["reasoning_effort"] is None
    assert gpt.model_kwargs["max_completion_tokens"] is None


@pytest.mark.parametrize("reasoning_effort", ["low", "medium", "high", "xhigh", "max"])
def test_gpt62_sol_reasoning_effort(reasoning_effort: str):
    """Check that supported reasoning efforts can be configured."""
    gpt = GPT62Sol(api_key="dummy_key", reasoning_effort=reasoning_effort)

    assert gpt.model_kwargs["reasoning_effort"] == reasoning_effort


@pytest.mark.parametrize("reasoning_effort", ["none", "minimal", "invalid"])
def test_gpt62_sol_invalid_reasoning_effort(reasoning_effort: str):
    """Check that unsupported reasoning efforts are rejected."""
    with pytest.raises(ValueError, match="Unsupported reasoning effort"):
        GPT62Sol(api_key="dummy_key", reasoning_effort=reasoning_effort)


def test_gpt62_sol_max_completion_tokens():
    """Check that the completion token limit can be configured."""
    gpt = GPT62Sol(api_key="dummy_key", max_completion_tokens=10000)

    assert gpt.model_kwargs["max_completion_tokens"] == 10000


def test_gpt62_sol_legacy_max_tokens():
    """Check compatibility with the existing max_tokens argument."""
    gpt = GPT62Sol(api_key="dummy_key", max_tokens=10000)

    assert gpt.model_kwargs["max_completion_tokens"] == 10000
    assert "max_tokens" not in gpt.model_kwargs


def test_gpt62_sol_explicit_token_limit_takes_precedence():
    """Check that max_completion_tokens overrides max_tokens."""
    gpt = GPT62Sol(api_key="dummy_key", max_tokens=10000, max_completion_tokens=20000)

    assert gpt.model_kwargs["max_completion_tokens"] == 20000


@pytest.fixture
def mock_openai_response():
    """Mock a successful OpenAI Chat Completions response."""
    with patch("fence.models.openai.gpt.requests.post") as mock_post:
        mock_post.return_value.status_code = 200
        mock_post.return_value.json.return_value = {
            "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            "choices": [{"message": {"content": "Mocked response"}}],
        }
        yield mock_post


def test_gpt62_sol_invoke_with_string(mock_openai_response):
    """Check request construction for a string prompt."""
    gpt = GPT62Sol(api_key="dummy_key")

    response = gpt.invoke(prompt="Hello")

    assert response == "Mocked response"
    assert mock_openai_response.call_args.kwargs["url"] == gpt.url
    request_body = json.loads(mock_openai_response.call_args.kwargs["data"])
    assert request_body == {
        "model": "gpt-6.2-sol",
        "messages": [{"role": "user", "content": "Hello"}],
    }


def test_gpt62_sol_invoke_with_parameters(mock_openai_response):
    """Check that configured parameters are sent to OpenAI."""
    gpt = GPT62Sol(
        api_key="dummy_key", reasoning_effort="low", max_completion_tokens=10000
    )

    gpt.invoke(prompt="Hello")

    request_body = json.loads(mock_openai_response.call_args.kwargs["data"])
    assert request_body["model"] == "gpt-6.2-sol"
    assert request_body["reasoning_effort"] == "low"
    assert request_body["max_completion_tokens"] == 10000
    assert "temperature" not in request_body
    assert "max_tokens" not in request_body


def test_gpt62_sol_invoke_with_messages(mock_openai_response):
    """Check compatibility with Fence Messages objects."""
    gpt = GPT62Sol(api_key="dummy_key")
    messages = Messages(
        system="Respond concisely.",
        messages=[Message(role="user", content="Hello")],
    )

    response = gpt.invoke(prompt=messages)

    assert response == "Mocked response"
    request_body = json.loads(mock_openai_response.call_args.kwargs["data"])
    assert request_body["model"] == "gpt-6.2-sol"
    assert request_body["messages"] == messages.model_dump_openai()


def test_gpt62_sol_invoke_with_legacy_parameters(mock_openai_response):
    """Check that legacy parameters are translated or omitted in requests."""
    gpt = GPT62Sol(api_key="dummy_key", temperature=0.7, max_tokens=10000)

    gpt.invoke(prompt="Hello")

    request_body = json.loads(mock_openai_response.call_args.kwargs["data"])
    assert request_body["max_completion_tokens"] == 10000
    assert "temperature" not in request_body
    assert "max_tokens" not in request_body
    assert "reasoning_effort" not in request_body


def test_gpt4o_request_parameters_unchanged(mock_openai_response):
    """Check that existing models retain their request parameters."""
    gpt = GPT4o(api_key="dummy_key", temperature=0.7, max_tokens=1000)

    gpt.invoke(prompt="Hello")

    request_body = json.loads(mock_openai_response.call_args.kwargs["data"])
    assert request_body == {
        "model": "gpt-4o",
        "messages": [{"role": "user", "content": "Hello"}],
        "temperature": 0.7,
        "max_tokens": 1000,
    }
