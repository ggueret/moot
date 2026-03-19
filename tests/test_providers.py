"""Tests for built-in providers (OpenAI, Anthropic)."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from moot.provider import Provider


class TestOpenAIProvider:
    def test_is_provider(self):
        from moot.providers import OpenAIProvider
        with patch("moot.providers._openai.AsyncOpenAI"):
            provider = OpenAIProvider(api_key="test-key")
        assert isinstance(provider, Provider)

    async def test_complete(self):
        from moot.providers import OpenAIProvider
        mock_client = AsyncMock()
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = "Hello from GPT"
        mock_client.chat.completions.create.return_value = mock_response
        with patch("moot.providers._openai.AsyncOpenAI", return_value=mock_client):
            provider = OpenAIProvider(api_key="test-key")
        result = await provider.complete("Say hello", "gpt-4.1")
        assert result == "Hello from GPT"
        mock_client.chat.completions.create.assert_called_once_with(
            model="gpt-4.1",
            messages=[{"role": "user", "content": "Say hello"}],
        )

    async def test_empty_content_returns_empty_string(self):
        from moot.providers import OpenAIProvider
        mock_client = AsyncMock()
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = None
        mock_client.chat.completions.create.return_value = mock_response
        with patch("moot.providers._openai.AsyncOpenAI", return_value=mock_client):
            provider = OpenAIProvider(api_key="test-key")
        result = await provider.complete("prompt", "model")
        assert result == ""

    def test_missing_sdk_raises(self):
        import moot.providers._openai as _mod
        from moot.providers._openai import OpenAIProvider as _OP

        original = _mod.AsyncOpenAI  # type: ignore[attr-defined]
        try:
            _mod.AsyncOpenAI = None  # type: ignore[attr-defined]
            with pytest.raises(ImportError):
                _OP(api_key="test")
        finally:
            _mod.AsyncOpenAI = original  # type: ignore[attr-defined]


class TestAnthropicProvider:
    def test_is_provider(self):
        from moot.providers import AnthropicProvider
        with patch("moot.providers._anthropic.AsyncAnthropic"):
            provider = AnthropicProvider(api_key="test-key")
        assert isinstance(provider, Provider)

    async def test_complete(self):
        from moot.providers import AnthropicProvider
        mock_client = AsyncMock()
        mock_response = MagicMock()
        mock_response.content = [MagicMock()]
        mock_response.content[0].text = "Hello from Claude"
        mock_client.messages.create.return_value = mock_response
        with patch("moot.providers._anthropic.AsyncAnthropic", return_value=mock_client):
            provider = AnthropicProvider(api_key="test-key")
        result = await provider.complete("Say hello", "claude-sonnet-4-6")
        assert result == "Hello from Claude"
        mock_client.messages.create.assert_called_once_with(
            model="claude-sonnet-4-6",
            max_tokens=4096,
            messages=[{"role": "user", "content": "Say hello"}],
        )

    def test_custom_max_tokens(self):
        from moot.providers import AnthropicProvider
        with patch("moot.providers._anthropic.AsyncAnthropic"):
            provider = AnthropicProvider(api_key="test-key", max_tokens=8192)
        assert provider._max_tokens == 8192

    def test_missing_sdk_raises(self):
        import moot.providers._anthropic as _mod
        from moot.providers._anthropic import AnthropicProvider as _AP

        original = _mod.AsyncAnthropic  # type: ignore[attr-defined]
        try:
            _mod.AsyncAnthropic = None  # type: ignore[attr-defined]
            with pytest.raises(ImportError):
                _AP(api_key="test")
        finally:
            _mod.AsyncAnthropic = original  # type: ignore[attr-defined]
