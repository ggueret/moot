"""Tests for phase implementations."""

from __future__ import annotations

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
