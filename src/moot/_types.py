"""Core types for the moot deliberation framework."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from moot.provider import Provider


@dataclass(frozen=True)
class Model:
    """A model identified by ``provider/model-name`` shorthand.

    Examples::

        Model("anthropic/claude-sonnet-4-6")
        Model("openai/gpt-4.1")
        Model("my-model", provider=my_provider)
    """

    id: str
    provider: Provider | None = field(default=None, repr=False)

    @property
    def provider_name(self) -> str:
        """Extract the provider segment from the model id."""
        if "/" in self.id:
            return self.id.split("/", 1)[0]
        return ""

    @property
    def model_name(self) -> str:
        """Extract the model name segment from the model id."""
        if "/" in self.id:
            return self.id.split("/", 1)[1]
        return self.id


@dataclass(frozen=True)
class Response:
    """A single model response within a deliberation round."""

    model_id: str
    content: str
    summary: str = ""


@dataclass(frozen=True)
class Round:
    """A single round (phase execution) in a deliberation trace."""

    stage: str
    responses: tuple[Response, ...] = ()


@dataclass(frozen=True)
class Verdict:
    """The outcome of a deliberation session.

    Attributes:
        confidence: A float in the range [0.0, 1.0] representing consensus strength.
    """

    decision: str
    confidence: float
    dissents: tuple[str, ...] = ()
    trace: tuple[Round, ...] = ()
