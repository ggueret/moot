"""Deliberation protocol and phase definitions."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from moot._types import Model, Round


class Phase(ABC):
    """Base class for deliberation phases."""

    @abstractmethod
    def execute(self, prompt: str, models: list[Model], history: list[Round]) -> Round:
        """Run this phase and return the resulting round."""
        raise NotImplementedError


@dataclass(frozen=True)
class Protocol:
    """A deliberation protocol composed of ordered phases.

    Example::

        from moot import Protocol, phases

        protocol = Protocol(
            phases=[
                phases.Blind(),
                phases.Review(),
                phases.Challenge(rounds=3, challenger="rotating"),
                phases.Converge(strategy="majority-vote"),
            ]
        )
    """

    phases: tuple[Phase, ...] = ()
