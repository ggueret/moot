"""Anthropic provider implementation."""

from __future__ import annotations

try:
    from anthropic import AsyncAnthropic  # type: ignore[import-not-found]
except ImportError:
    AsyncAnthropic = None


class AnthropicProvider:
    """Provider for Anthropic models via the anthropic SDK.

    Requires: ``pip install moot[anthropic]``

    Args:
        api_key: Anthropic API key. Defaults to ``ANTHROPIC_API_KEY`` env var.
        max_tokens: Maximum tokens for completions. Defaults to 4096.
    """

    def __init__(
        self, api_key: str | None = None, max_tokens: int = 4096
    ) -> None:
        if AsyncAnthropic is None:
            raise ImportError(
                "anthropic package is required for AnthropicProvider. "
                "Install it with: pip install moot[anthropic]"
            )
        self._client = AsyncAnthropic(api_key=api_key)
        self._max_tokens = max_tokens

    async def complete(self, prompt: str, model: str) -> str:
        response = await self._client.messages.create(
            model=model,
            max_tokens=self._max_tokens,
            messages=[{"role": "user", "content": prompt}],
        )
        return str(response.content[0].text)
