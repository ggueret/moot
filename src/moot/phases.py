"""Built-in deliberation phases."""

from __future__ import annotations

from typing import Literal

from moot._types import Model, Round
from moot.protocol import Phase

ChallengerStrategy = Literal["rotating", "random"]
ConvergeStrategy = Literal["scored", "judge", "majority-vote", "unanimous", "custom"]


class Blind(Phase):
    """Each model responds independently with zero visibility of other outputs."""

    def execute(self, prompt: str, models: list[Model], history: list[Round]) -> Round:
        raise NotImplementedError


class Review(Phase):
    """Peer critique and cross-examination of all blind responses."""

    def execute(self, prompt: str, models: list[Model], history: list[Round]) -> Round:
        raise NotImplementedError


class Challenge(Phase):
    """Adversarial rounds targeting weak reasoning.

    Args:
        rounds: Number of adversarial rounds.
        challenger: Strategy for selecting the challenger.
    """

    def __init__(self, rounds: int = 1, challenger: ChallengerStrategy = "rotating") -> None:
        self.rounds = rounds
        self.challenger = challenger

    def execute(self, prompt: str, models: list[Model], history: list[Round]) -> Round:
        raise NotImplementedError


class Converge(Phase):
    """Synthesis and final verification.

    Args:
        strategy: Convergence strategy.
    """

    def __init__(self, strategy: ConvergeStrategy = "scored") -> None:
        self.strategy = strategy

    def execute(self, prompt: str, models: list[Model], history: list[Round]) -> Round:
        raise NotImplementedError
