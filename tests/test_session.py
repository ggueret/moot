"""Tests for session."""

from __future__ import annotations

import json

import pytest

from moot import Model, Session
from moot._types import Round, Verdict
from moot.phases import Blind, Challenge, Converge, Review
from moot.protocol import Protocol
from tests.conftest import FakeProvider


class TestSessionValidation:
    def test_valid_providers(self):
        provider = FakeProvider()
        session = Session(
            models=[Model("prov/m1"), Model("prov/m2")],
            providers={"prov": provider},
        )
        assert len(session.models) == 2

    def test_missing_provider_raises(self):
        with pytest.raises(ValueError, match="prov"):
            Session(models=[Model("prov/m1")], providers={})

    def test_inline_provider_needs_no_registry(self):
        inline = FakeProvider()
        session = Session(
            models=[Model("custom", provider=inline)],
            providers={},
        )
        assert len(session.models) == 1

    def test_bare_model_without_provider_raises(self):
        with pytest.raises(ValueError, match="custom"):
            Session(models=[Model("custom")], providers={})

    def test_default_protocol_created(self):
        provider = FakeProvider()
        session = Session(
            models=[Model("prov/m1"), Model("prov/m2")],
            providers={"prov": provider},
        )
        assert session.protocol is not None
        assert len(session.protocol.phases) == 4


class TestSessionDefaultProtocolWithJudge:
    def test_string_judge_creates_judge_strategy(self):
        provider = FakeProvider()
        session = Session(
            models=[Model("prov/m1")],
            providers={"prov": provider},
            judge="prov/judge",
        )
        assert session.protocol is not None
        converge = session.protocol.phases[-1]
        assert isinstance(converge, Converge)
        assert converge.strategy == "judge"
        assert converge.judge == "prov/judge"

    def test_callable_judge_creates_custom_strategy(self):
        provider = FakeProvider()
        def my_judge(history: list[Round]) -> Verdict:
            return Verdict(decision="X", confidence=1.0)
        session = Session(
            models=[Model("prov/m1")],
            providers={"prov": provider},
            judge=my_judge,
        )
        assert session.protocol is not None
        converge = session.protocol.phases[-1]
        assert isinstance(converge, Converge)
        assert converge.strategy == "custom"

    def test_no_judge_uses_scored(self):
        provider = FakeProvider()
        session = Session(
            models=[Model("prov/m1")],
            providers={"prov": provider},
        )
        assert session.protocol is not None
        converge = session.protocol.phases[-1]
        assert isinstance(converge, Converge)
        assert converge.strategy == "scored"


class TestDeliberate:
    async def test_end_to_end_scored(self):
        verdict_json = json.dumps(
            {"decision": "Use X", "confidence": 0.85, "dissents": ["Y is ok too"]}
        )
        provider = FakeProvider(default=verdict_json)
        session = Session(
            models=[Model("prov/m1"), Model("prov/m2")],
            providers={"prov": provider},
        )
        verdict = await session.deliberate("What should we use?")
        assert verdict.decision == "Use X"
        assert verdict.confidence == 0.85
        assert verdict.dissents == ("Y is ok too",)
        assert len(verdict.trace) == 4

    async def test_end_to_end_majority_vote(self):
        provider = FakeProvider(
            responses={"m1": "PostgreSQL", "m2": "PostgreSQL", "m3": "MySQL"},
            default="PostgreSQL",
        )
        session = Session(
            models=[Model("prov/m1"), Model("prov/m2"), Model("prov/m3")],
            providers={"prov": provider},
            protocol=Protocol(phases=(
                Blind(), Review(), Challenge(), Converge(strategy="majority-vote"),
            )),
        )
        verdict = await session.deliberate("Which DB?")
        assert verdict.decision.lower() == "postgresql"
        assert verdict.confidence > 0.5

    async def test_end_to_end_custom_judge(self):
        provider = FakeProvider(default="response")
        def my_judge(history: list[Round]) -> Verdict:
            return Verdict(decision="Custom result", confidence=0.99)
        session = Session(
            models=[Model("prov/m1"), Model("prov/m2")],
            providers={"prov": provider},
            judge=my_judge,
        )
        verdict = await session.deliberate("Q?")
        assert verdict.decision == "Custom result"

    async def test_trace_captures_all_rounds(self):
        verdict_json = json.dumps({"decision": "X", "confidence": 0.9, "dissents": []})
        provider = FakeProvider(default=verdict_json)
        session = Session(
            models=[Model("prov/m1"), Model("prov/m2")],
            providers={"prov": provider},
        )
        verdict = await session.deliberate("Q?")
        stages = [r.stage for r in verdict.trace]
        assert stages == ["blind", "review", "challenge", "converge"]

    async def test_protocol_override(self):
        verdict_json = json.dumps({"decision": "X", "confidence": 0.9, "dissents": []})
        provider = FakeProvider(default=verdict_json)
        session = Session(
            models=[Model("prov/m1"), Model("prov/m2")],
            providers={"prov": provider},
        )
        short_protocol = Protocol(phases=(Blind(), Converge()))
        verdict = await session.deliberate("Q?", protocol=short_protocol)
        assert len(verdict.trace) == 2


class TestDeliberateSync:
    def test_sync_wrapper(self):
        from moot.session import deliberate_sync
        verdict_json = json.dumps({"decision": "X", "confidence": 0.9, "dissents": []})
        provider = FakeProvider(default=verdict_json)
        session = Session(
            models=[Model("prov/m1"), Model("prov/m2")],
            providers={"prov": provider},
        )
        verdict = deliberate_sync(session, "Q?")
        assert verdict.decision == "X"
