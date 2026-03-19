"""Built-in deliberation phases."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Literal

from moot._types import Model, Response, Round, Verdict
from moot.protocol import Phase
from moot.provider import Provider


async def _call_model(model: Model, prompt: str, providers: dict[str, Provider]) -> str:
    """Resolve a model's provider and call complete()."""
    if model.provider is not None:
        return await model.provider.complete(prompt, model.model_name)
    return await providers[model.provider_name].complete(prompt, model.model_name)

ChallengerStrategy = Literal["rotating", "random"]
ConvergeStrategy = Literal["scored", "judge", "majority-vote", "unanimous", "custom"]


class Blind(Phase):
    """Each model responds independently with zero visibility of other outputs."""

    async def execute(
        self,
        prompt: str,
        models: list[Model],
        history: list[Round],
        providers: dict[str, Provider],
    ) -> Round:
        tasks = [_call_model(m, prompt, providers) for m in models]
        results = await asyncio.gather(*tasks)
        return Round(
            stage="blind",
            responses=tuple(
                Response(model_id=m.id, content=text)
                for m, text in zip(models, results)
            ),
        )


class Review(Phase):
    """Peer critique and cross-examination of all blind responses."""

    async def execute(
        self,
        prompt: str,
        models: list[Model],
        history: list[Round],
        providers: dict[str, Provider],
    ) -> Round:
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

    async def execute(
        self,
        prompt: str,
        models: list[Model],
        history: list[Round],
        providers: dict[str, Provider],
    ) -> Round:
        raise NotImplementedError


class Converge(Phase):
    """Synthesis and final verdict.

    Args:
        strategy: Convergence strategy.
        judge: Model id (for judge strategy) or callable (for custom strategy).
    """

    def __init__(
        self,
        strategy: ConvergeStrategy = "scored",
        judge: str | Callable[[list[Round]], Verdict] | None = None,
    ) -> None:
        self.strategy = strategy
        self.judge = judge

    async def execute(
        self,
        prompt: str,
        models: list[Model],
        history: list[Round],
        providers: dict[str, Provider],
    ) -> Round:
        raise NotImplementedError
