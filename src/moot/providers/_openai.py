"""OpenAI provider implementation."""

from __future__ import annotations

try:
    from openai import AsyncOpenAI  # type: ignore[import-not-found]
except ImportError:
    AsyncOpenAI = None


class OpenAIProvider:
    """Provider for OpenAI models via the openai SDK.

    Requires: ``pip install moot[openai]``

    Args:
        api_key: OpenAI API key. Defaults to ``OPENAI_API_KEY`` env var.
    """

    def __init__(self, api_key: str | None = None) -> None:
        if AsyncOpenAI is None:
            raise ImportError(
                "openai package is required for OpenAIProvider. "
                "Install it with: pip install moot[openai]"
            )
        self._client = AsyncOpenAI(api_key=api_key)

    async def complete(self, prompt: str, model: str) -> str:
        response = await self._client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
        )
        return response.choices[0].message.content or ""
