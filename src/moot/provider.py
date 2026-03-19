"""Provider protocol for LLM backends."""

from __future__ import annotations

from typing import Protocol, runtime_checkable


@runtime_checkable
class Provider(Protocol):
    """Interface that LLM backends must implement.

    Built-in providers: ``OpenAIProvider``, ``AnthropicProvider``.

    Example::

        class MyProvider:
            async def complete(self, prompt: str, model: str) -> str:
                return await my_api_call(prompt, model)
    """

    async def complete(self, prompt: str, model: str) -> str:
        """Send a prompt to a model and return the completion text."""
        ...
