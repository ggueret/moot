"""Tests for provider protocol."""

from moot import Provider


class TestProvider:
    def test_runtime_checkable(self):
        class MyProvider:
            def complete(self, prompt: str, model: str) -> str:
                return "response"

        assert isinstance(MyProvider(), Provider)

    def test_non_provider(self):
        class NotAProvider:
            pass

        assert not isinstance(NotAProvider(), Provider)
