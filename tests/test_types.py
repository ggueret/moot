"""Tests for core types."""

import pytest

from moot import Model, Response, Round, Verdict


class TestModel:
    def test_parse_provider_model(self):
        m = Model("anthropic/claude-sonnet-4-6")
        assert m.provider_name == "anthropic"
        assert m.model_name == "claude-sonnet-4-6"

    def test_bare_model_name(self):
        m = Model("my-local-model")
        assert m.provider_name == ""
        assert m.model_name == "my-local-model"

    def test_custom_provider(self):
        class FakeProvider:
            async def complete(self, prompt: str, model: str) -> str:
                return "ok"

        m = Model("custom/model", provider=FakeProvider())
        assert m.provider is not None

    def test_frozen(self):
        m = Model("openai/gpt-4o")
        with pytest.raises(AttributeError):
            m.id = "other"  # type: ignore[misc]


class TestResponse:
    def test_create(self):
        r = Response(model_id="openai/gpt-4o", content="The answer is 42.", summary="42")
        assert r.model_id == "openai/gpt-4o"
        assert r.summary == "42"

    def test_default_summary(self):
        r = Response(model_id="m", content="c")
        assert r.summary == ""


class TestRound:
    def test_create_with_responses(self):
        r = Round(
            stage="blind",
            responses=(
                Response(model_id="a", content="x"),
                Response(model_id="b", content="y"),
            ),
        )
        assert r.stage == "blind"
        assert len(r.responses) == 2


class TestVerdict:
    def test_create(self):
        v = Verdict(decision="Use PostgreSQL", confidence=0.85)
        assert v.decision == "Use PostgreSQL"
        assert v.confidence == 0.85
        assert v.dissents == ()
        assert v.trace == ()

    def test_with_trace(self):
        trace = (Round(stage="blind"), Round(stage="review"))
        v = Verdict(decision="x", confidence=0.9, trace=trace)
        assert len(v.trace) == 2
