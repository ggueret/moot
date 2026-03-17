"""Tests for session."""

import pytest

from moot import Model, Session


class TestSession:
    def test_create(self):
        session = Session(
            models=[
                Model("anthropic/claude-sonnet-4-6"),
                Model("openai/gpt-4o"),
            ],
            judge="anthropic/claude-opus-4-6",
        )
        assert len(session.models) == 2
        assert session.judge == "anthropic/claude-opus-4-6"

    def test_deliberate_not_implemented(self):
        session = Session(
            models=[Model("openai/gpt-4o")],
            judge="openai/gpt-4o",
        )
        with pytest.raises(NotImplementedError):
            session.deliberate("test prompt")

    def test_default_protocol(self):
        session = Session(models=[Model("openai/gpt-4o")])
        assert len(session.protocol.phases) == 4
