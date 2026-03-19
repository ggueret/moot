"""Shared test fixtures."""

from __future__ import annotations

import pytest

from moot._types import Response, Round


class FakeProvider:
    """A fake provider returning canned responses for testing."""

    def __init__(
        self,
        responses: dict[str, str] | None = None,
        default: str = "fake response",
    ) -> None:
        self._responses = responses or {}
        self._default = default
        self.calls: list[tuple[str, str]] = []

    async def complete(self, prompt: str, model: str) -> str:
        self.calls.append((prompt, model))
        return self._responses.get(model, self._default)


@pytest.fixture
def fake_provider() -> FakeProvider:
    return FakeProvider()


@pytest.fixture
def blind_round() -> Round:
    """A pre-built blind round for phases that need history."""
    return Round(
        stage="blind",
        responses=(
            Response(model_id="prov/model-a", content="Answer A"),
            Response(model_id="prov/model-b", content="Answer B"),
        ),
    )
