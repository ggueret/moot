"""Deliberation session."""

from __future__ import annotations

import asyncio
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass

from moot._prompts import parse_verdict_json
from moot._types import Model, Round, Verdict
from moot.phases import Blind, Challenge, Converge, Review
from moot.protocol import Protocol
from moot.provider import Provider


def _default_protocol(
    judge: str | Callable[[list[Round]], Verdict] | None = None,
) -> Protocol:
    if callable(judge):
        converge = Converge(strategy="custom", judge=judge)
    elif isinstance(judge, str):
        converge = Converge(strategy="judge", judge=judge)
    else:
        converge = Converge(strategy="scored")
    return Protocol(phases=(Blind(), Review(), Challenge(), converge))


@dataclass
class Session:
    """Orchestrates a deliberation between multiple models.

    Example::

        session = Session(
            models=[
                Model("anthropic/claude-sonnet-4-6"),
                Model("openai/gpt-4.1"),
            ],
            providers={
                "anthropic": AnthropicProvider(),
                "openai": OpenAIProvider(),
            },
        )

        verdict = await session.deliberate("Which approach is best?")
    """

    models: list[Model]
    providers: dict[str, Provider]
    judge: str | Callable[[list[Round]], Verdict] | None = None
    protocol: Protocol | None = None

    def __post_init__(self) -> None:
        if self.protocol is None:
            self.protocol = _default_protocol(self.judge)

        for model in self.models:
            if model.provider is not None:
                continue
            if not model.provider_name:
                raise ValueError(
                    f"Model '{model.id}' has no provider prefix (expected 'provider/model') "
                    f"and no explicit provider instance"
                )
            if model.provider_name not in self.providers:
                raise ValueError(
                    f"No provider registered for '{model.provider_name}' "
                    f"(required by model '{model.id}')"
                )

    async def deliberate(
        self, prompt: str, protocol: Protocol | None = None
    ) -> Verdict:
        """Run a full deliberation and return the verdict."""
        active = protocol or self.protocol
        if active is None:
            raise ValueError("No protocol configured")

        history: list[Round] = []

        for phase in active.phases:
            if isinstance(phase, Converge) and phase.strategy == "custom":
                if not callable(phase.judge):
                    raise ValueError("custom strategy requires a callable judge")
                verdict = phase.judge(history)
                return Verdict(
                    decision=verdict.decision,
                    confidence=verdict.confidence,
                    dissents=verdict.dissents,
                    trace=tuple(history),
                )

            round = await phase.execute(
                prompt, self.models, history, self.providers
            )
            history.append(round)

        return self._build_verdict(history, active)

    def _build_verdict(self, history: list[Round], protocol: Protocol) -> Verdict:
        """Build a Verdict from the completed deliberation history."""
        trace = tuple(history)
        last = history[-1]

        converge = self._find_converge(protocol)
        if converge and converge.strategy in ("majority-vote", "unanimous"):
            return self._aggregate_votes(last, trace, converge.strategy)

        data = parse_verdict_json(last.responses[0].content)
        return Verdict(
            decision=str(data["decision"]),
            confidence=float(data["confidence"]),  # type: ignore[arg-type]
            dissents=tuple(str(d) for d in data["dissents"]),  # type: ignore[attr-defined]
            trace=trace,
        )

    @staticmethod
    def _find_converge(protocol: Protocol) -> Converge | None:
        """Find the Converge phase in the given protocol."""
        for phase in protocol.phases:
            if isinstance(phase, Converge):
                return phase
        return None

    def _aggregate_votes(
        self, last: Round, trace: tuple[Round, ...], strategy: str
    ) -> Verdict:
        """Aggregate vote responses into a Verdict."""
        votes = [r.content.strip().lower() for r in last.responses]
        counter = Counter(votes)
        winner, count = counter.most_common(1)[0]
        total = len(votes)

        if strategy == "unanimous" and count < total:
            return Verdict(
                decision="No consensus reached",
                confidence=0.0,
                dissents=tuple(
                    r.content.strip()
                    for r in last.responses
                    if r.content.strip().lower() != winner
                ),
                trace=trace,
            )

        original_winner = next(
            r.content.strip() for r in last.responses if r.content.strip().lower() == winner
        )
        return Verdict(
            decision=original_winner,
            confidence=count / total,
            dissents=tuple(
                r.content.strip()
                for r in last.responses
                if r.content.strip().lower() != winner
            ),
            trace=trace,
        )


def deliberate_sync(
    session: Session, prompt: str, protocol: Protocol | None = None
) -> Verdict:
    """Synchronous wrapper around Session.deliberate()."""
    return asyncio.run(session.deliberate(prompt, protocol=protocol))
