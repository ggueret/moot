"""Provider protocol for LLM backends."""

from __future__ import annotations

from typing import Protocol, runtime_checkable


@runtime_checkable
class Provider(Protocol):
    """Interface that LLM backends must implement.

    Built-in providers (planned): ``OpenAIProvider``, ``AnthropicProvider``,
    ``GoogleProvider``, ``OpenRouterProvider``, ``OllamaProvider``.

    Example::

        class MyProvider(Provider):
            def complete(self, prompt: str, model: str) -> str:
                return my_api_call(prompt, model)
    """

    def complete(self, prompt: str, model: str) -> str:
        """Send a prompt to a model and return the completion text."""
        ...
