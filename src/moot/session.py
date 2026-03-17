"""Deliberation session."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from moot._types import Model, Round, Verdict
from moot.phases import Blind, Challenge, Converge, Review
from moot.protocol import Protocol


def _default_protocol() -> Protocol:
    return Protocol(phases=(Blind(), Review(), Challenge(), Converge()))


@dataclass
class Session:
    """Orchestrates a deliberation between multiple models.

    Example::

        session = Session(
            models=[
                Model("anthropic/claude-sonnet-4-6"),
                Model("openai/gpt-4.1"),
                Model("google/gemini-2.5-pro"),
            ],
            judge="anthropic/claude-opus-4-6",
        )

        verdict = session.deliberate("Which approach is best?")
    """

    models: list[Model]
    judge: str | Callable[[list[Round]], Verdict] | None = None
    protocol: Protocol = field(default_factory=_default_protocol)

    def deliberate(self, prompt: str, protocol: Protocol | None = None) -> Verdict:
        """Run a full deliberation and return the verdict.

        Args:
            prompt: The question or topic to deliberate on.
            protocol: Optional protocol override for this deliberation.

        Returns:
            The final verdict with decision, confidence, dissents, and trace.
        """
        raise NotImplementedError
