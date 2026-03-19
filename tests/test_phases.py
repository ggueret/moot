"""Tests for phase implementations."""

from __future__ import annotations

import json

import pytest

from moot._types import Model, Response, Round
from tests.conftest import FakeProvider


class TestBlind:
    async def test_returns_round_with_correct_stage(self):
        from moot.phases import Blind
        provider = FakeProvider(default="response")
        models = [Model("prov/m1"), Model("prov/m2")]
        round = await Blind().execute("Q?", models, [], {"prov": provider})
        assert round.stage == "blind"

    async def test_one_response_per_model(self):
        from moot.phases import Blind
        provider = FakeProvider(responses={"m1": "A1", "m2": "A2"})
        models = [Model("prov/m1"), Model("prov/m2")]
        round = await Blind().execute("Q?", models, [], {"prov": provider})
        assert len(round.responses) == 2
        assert round.responses[0].model_id == "prov/m1"
        assert round.responses[0].content == "A1"
        assert round.responses[1].model_id == "prov/m2"
        assert round.responses[1].content == "A2"

    async def test_passes_raw_prompt(self):
        from moot.phases import Blind
        provider = FakeProvider()
        models = [Model("prov/m1")]
        await Blind().execute("My exact prompt", models, [], {"prov": provider})
        assert provider.calls[0][0] == "My exact prompt"

    async def test_calls_correct_model_name(self):
        from moot.phases import Blind
        provider = FakeProvider()
        models = [Model("prov/m1")]
        await Blind().execute("Q?", models, [], {"prov": provider})
        assert provider.calls[0][1] == "m1"

    async def test_model_with_inline_provider(self):
        from moot.phases import Blind
        inline = FakeProvider(default="inline answer")
        models = [Model("custom", provider=inline)]
        round = await Blind().execute("Q?", models, [], {})
        assert round.responses[0].content == "inline answer"


class TestReview:
    async def test_returns_review_round(self):
        from moot.phases import Review
        provider = FakeProvider(default="critique")
        models = [Model("prov/m1"), Model("prov/m2")]
        blind = Round(
            stage="blind",
            responses=(
                Response(model_id="prov/m1", content="Answer 1"),
                Response(model_id="prov/m2", content="Answer 2"),
            ),
        )
        round = await Review().execute("Q?", models, [blind], {"prov": provider})
        assert round.stage == "review"
        assert len(round.responses) == 2

    async def test_prompt_includes_blind_responses(self):
        from moot.phases import Review
        provider = FakeProvider(default="critique")
        models = [Model("prov/m1"), Model("prov/m2")]
        blind = Round(
            stage="blind",
            responses=(
                Response(model_id="prov/m1", content="Answer 1"),
                Response(model_id="prov/m2", content="Answer 2"),
            ),
        )
        await Review().execute("Q?", models, [blind], {"prov": provider})
        prompt_sent = provider.calls[0][0]
        assert "Answer 1" in prompt_sent
        assert "Answer 2" in prompt_sent

    async def test_prompt_has_anti_conformity(self):
        from moot.phases import Review
        provider = FakeProvider(default="critique")
        models = [Model("prov/m1")]
        blind = Round(
            stage="blind",
            responses=(Response(model_id="prov/m1", content="X"),),
        )
        await Review().execute("Q?", models, [blind], {"prov": provider})
        prompt_sent = provider.calls[0][0]
        assert "Do not seek agreement" in prompt_sent

    async def test_requires_blind_round_in_history(self):
        from moot.phases import Review
        provider = FakeProvider(default="critique")
        models = [Model("prov/m1")]
        with pytest.raises(ValueError, match="[Bb]lind"):
            await Review().execute("Q?", models, [], {"prov": provider})


class TestChallenge:
    async def test_returns_challenge_round(self):
        from moot.phases import Challenge
        provider = FakeProvider(default="argument")
        models = [Model("prov/m1"), Model("prov/m2"), Model("prov/m3")]
        blind = Round(stage="blind", responses=(
            Response(model_id="prov/m1", content="A1"),
            Response(model_id="prov/m2", content="A2"),
            Response(model_id="prov/m3", content="A3"),
        ))
        round = await Challenge().execute("Q?", models, [blind], {"prov": provider})
        assert round.stage == "challenge"

    async def test_rotating_challenger_selects_first_model(self):
        from moot.phases import Challenge
        provider = FakeProvider(default="response")
        models = [Model("prov/m1"), Model("prov/m2"), Model("prov/m3")]
        blind = Round(stage="blind", responses=(
            Response(model_id="prov/m1", content="A1"),
            Response(model_id="prov/m2", content="A2"),
            Response(model_id="prov/m3", content="A3"),
        ))
        await Challenge(rounds=1, challenger="rotating").execute("Q?", models, [blind], {"prov": provider})
        called_models = [call[1] for call in provider.calls]
        assert called_models[0] == "m1"

    async def test_defenders_respond_to_challenger(self):
        from moot.phases import Challenge
        provider = FakeProvider(responses={"m1": "I challenge!", "m2": "I defend", "m3": "I concede"})
        models = [Model("prov/m1"), Model("prov/m2"), Model("prov/m3")]
        blind = Round(stage="blind", responses=(
            Response(model_id="prov/m1", content="A1"),
            Response(model_id="prov/m2", content="A2"),
            Response(model_id="prov/m3", content="A3"),
        ))
        await Challenge(rounds=1, challenger="rotating").execute("Q?", models, [blind], {"prov": provider})
        assert len(provider.calls) >= 2
        defender_prompts = [call[0] for call in provider.calls[1:]]
        for p in defender_prompts:
            assert "I challenge!" in p

    async def test_multiple_rounds(self):
        from moot.phases import Challenge
        provider = FakeProvider(default="response")
        models = [Model("prov/m1"), Model("prov/m2")]
        blind = Round(stage="blind", responses=(
            Response(model_id="prov/m1", content="A1"),
            Response(model_id="prov/m2", content="A2"),
        ))
        await Challenge(rounds=2, challenger="rotating").execute("Q?", models, [blind], {"prov": provider})
        assert len(provider.calls) == 4

    async def test_requires_at_least_two_models(self):
        from moot.phases import Challenge
        provider = FakeProvider(default="response")
        models = [Model("prov/m1")]
        blind = Round(stage="blind", responses=(Response(model_id="prov/m1", content="A1"),))
        with pytest.raises(ValueError, match="[Aa]t least"):
            await Challenge().execute("Q?", models, [blind], {"prov": provider})


class TestConverge:
    async def test_scored_calls_first_model(self):
        from moot.phases import Converge
        verdict_json = json.dumps({"decision": "X", "confidence": 0.9, "dissents": []})
        provider = FakeProvider(responses={"m1": verdict_json})
        models = [Model("prov/m1"), Model("prov/m2")]
        blind = Round(stage="blind", responses=(
            Response(model_id="prov/m1", content="A1"),
            Response(model_id="prov/m2", content="A2"),
        ))
        round = await Converge(strategy="scored").execute("Q?", models, [blind], {"prov": provider})
        assert round.stage == "converge"
        assert len(round.responses) == 1
        assert provider.calls[0][1] == "m1"

    async def test_judge_uses_judge_model(self):
        from moot.phases import Converge
        verdict_json = json.dumps({"decision": "X", "confidence": 0.85, "dissents": ["Y"]})
        provider = FakeProvider(responses={"judge-model": verdict_json})
        models = [Model("prov/m1"), Model("prov/m2")]
        judge_model = Model("prov/judge-model")
        blind = Round(stage="blind", responses=(
            Response(model_id="prov/m1", content="A1"),
            Response(model_id="prov/m2", content="A2"),
        ))
        round = await Converge(strategy="judge", judge="prov/judge-model").execute(
            "Q?", models + [judge_model], [blind], {"prov": provider}
        )
        assert provider.calls[0][1] == "judge-model"

    async def test_scored_prompt_includes_history(self):
        from moot.phases import Converge
        verdict_json = json.dumps({"decision": "X", "confidence": 0.9, "dissents": []})
        provider = FakeProvider(default=verdict_json)
        models = [Model("prov/m1")]
        blind = Round(stage="blind", responses=(Response(model_id="prov/m1", content="My answer"),))
        await Converge(strategy="scored").execute("Q?", models, [blind], {"prov": provider})
        prompt_sent = provider.calls[0][0]
        assert "My answer" in prompt_sent
        assert "JSON" in prompt_sent

    async def test_majority_vote_all_models_vote(self):
        from moot.phases import Converge
        provider = FakeProvider(responses={"m1": "PostgreSQL", "m2": "PostgreSQL", "m3": "MySQL"})
        models = [Model("prov/m1"), Model("prov/m2"), Model("prov/m3")]
        blind = Round(stage="blind", responses=(
            Response(model_id="prov/m1", content="A1"),
            Response(model_id="prov/m2", content="A2"),
            Response(model_id="prov/m3", content="A3"),
        ))
        round = await Converge(strategy="majority-vote").execute("Q?", models, [blind], {"prov": provider})
        assert len(round.responses) == 3

    async def test_unanimous_all_models_vote(self):
        from moot.phases import Converge
        provider = FakeProvider(default="Same answer")
        models = [Model("prov/m1"), Model("prov/m2")]
        blind = Round(stage="blind", responses=(
            Response(model_id="prov/m1", content="A1"),
            Response(model_id="prov/m2", content="A2"),
        ))
        round = await Converge(strategy="unanimous").execute("Q?", models, [blind], {"prov": provider})
        assert len(round.responses) == 2

    async def test_custom_invokes_callable(self):
        from moot._types import Verdict
        from moot.phases import Converge
        def my_judge(history: list[Round]) -> Verdict:
            return Verdict(decision="Custom", confidence=0.99, dissents=("nope",))
        round = await Converge(strategy="custom", judge=my_judge).execute("Q?", [Model("prov/m1")], [], {})
        assert round.stage == "converge"
        data = json.loads(round.responses[0].content)
        assert data["decision"] == "Custom"

    async def test_custom_without_callable_raises(self):
        from moot.phases import Converge
        with pytest.raises(ValueError, match="callable"):
            await Converge(strategy="custom").execute("Q?", [], [], {})
