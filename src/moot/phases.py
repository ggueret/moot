"""Built-in deliberation phases."""

from __future__ import annotations

import asyncio
import json
import random
from collections.abc import Callable
from typing import Literal

from moot._prompts import (
    challenger_prompt,
    converge_prompt,
    defender_prompt,
    review_prompt,
    vote_prompt,
)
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
                for m, text in zip(models, results, strict=True)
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
        blind_round = next((r for r in history if r.stage == "blind"), None)
        if blind_round is None:
            raise ValueError("Blind round not found in history")
        review_text = review_prompt(prompt, blind_round.responses)
        tasks = [_call_model(m, review_text, providers) for m in models]
        results = await asyncio.gather(*tasks)
        return Round(
            stage="review",
            responses=tuple(
                Response(model_id=m.id, content=text)
                for m, text in zip(models, results, strict=True)
            ),
        )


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
        if len(models) < 2:
            raise ValueError("At least two models are required for Challenge phase")
        working_history = list(history)
        all_responses: list[Response] = []
        for i in range(self.rounds):
            if self.challenger == "rotating":
                challenger_idx = i % len(models)
            else:
                challenger_idx = random.randrange(len(models))
            challenger_model = models[challenger_idx]
            defenders = [m for j, m in enumerate(models) if j != challenger_idx]
            challenge_text = challenger_prompt(prompt, working_history)
            challenger_response = await _call_model(challenger_model, challenge_text, providers)
            all_responses.append(Response(model_id=challenger_model.id, content=challenger_response))
            defend_text = defender_prompt(challenger_response)
            defend_tasks = [_call_model(m, defend_text, providers) for m in defenders]
            defend_results = await asyncio.gather(*defend_tasks)
            for m, text in zip(defenders, defend_results, strict=True):
                all_responses.append(Response(model_id=m.id, content=text))
            round_responses = tuple(
                Response(model_id=m.id, content=challenger_response if m is challenger_model else text)
                for m, text in zip(
                    [challenger_model, *defenders],
                    [challenger_response, *defend_results],
                    strict=True,
                )
            )
            working_history.append(Round(stage="challenge", responses=round_responses))
        return Round(stage="challenge", responses=tuple(all_responses))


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

    def _resolve_scorer(self, models: list[Model]) -> Model:
        """Resolve which model to use for scored/judge strategies."""
        if self.strategy == "judge" and isinstance(self.judge, str):
            for m in models:
                if m.id == self.judge:
                    return m
        return models[0]

    async def execute(
        self,
        prompt: str,
        models: list[Model],
        history: list[Round],
        providers: dict[str, Provider],
    ) -> Round:
        if self.strategy == "custom":
            if not callable(self.judge):
                raise ValueError("A callable judge is required for custom strategy")
            verdict = self.judge(history)
            content = json.dumps({
                "decision": verdict.decision,
                "confidence": verdict.confidence,
                "dissents": list(verdict.dissents),
            })
            return Round(
                stage="converge",
                responses=(Response(model_id="custom", content=content),),
            )
        if self.strategy in ("majority-vote", "unanimous"):
            vote_text = vote_prompt(prompt, history)
            tasks = [_call_model(m, vote_text, providers) for m in models]
            results = await asyncio.gather(*tasks)
            return Round(
                stage="converge",
                responses=tuple(
                    Response(model_id=m.id, content=text)
                    for m, text in zip(models, results, strict=True)
                ),
            )
        # scored or judge
        scorer = self._resolve_scorer(models)
        score_text = converge_prompt(prompt, history)
        result = await _call_model(scorer, score_text, providers)
        return Round(
            stage="converge",
            responses=(Response(model_id=scorer.id, content=result),),
        )
