"""Tests for protocol and phases."""

from __future__ import annotations

import pytest

from moot import Blind, Challenge, Converge, Protocol, Review
from moot._types import Model, Round
from moot.provider import Provider


class TestPhases:
    def test_blind(self):
        phase = Blind()
        assert isinstance(phase, Blind)

    def test_review(self):
        phase = Review()
        assert isinstance(phase, Review)

    def test_challenge_defaults(self):
        phase = Challenge()
        assert phase.rounds == 1
        assert phase.challenger == "rotating"

    def test_challenge_custom(self):
        phase = Challenge(rounds=3, challenger="random")
        assert phase.rounds == 3
        assert phase.challenger == "random"

    def test_converge_defaults(self):
        phase = Converge()
        assert phase.strategy == "scored"
        assert phase.judge is None

    def test_converge_custom(self):
        phase = Converge(strategy="majority-vote")
        assert phase.strategy == "majority-vote"

    def test_converge_with_judge_model(self):
        phase = Converge(strategy="judge", judge="anthropic/claude-opus-4-6")
        assert phase.judge == "anthropic/claude-opus-4-6"

    def test_converge_with_custom_callable(self):
        from moot._types import Verdict

        def my_judge(history: list[Round]) -> Verdict:
            return Verdict(decision="test", confidence=1.0)

        phase = Converge(strategy="custom", judge=my_judge)
        assert callable(phase.judge)


class TestProtocol:
    def test_default_empty(self):
        p = Protocol()
        assert p.phases == ()

    def test_custom_phases(self):
        p = Protocol(phases=(Blind(), Review(), Challenge(rounds=2), Converge()))
        assert len(p.phases) == 4

    def test_frozen(self):
        p = Protocol(phases=(Blind(),))
        with pytest.raises(AttributeError):
            p.phases = ()  # type: ignore[misc]
