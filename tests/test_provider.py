"""Tests for provider protocol."""

from moot import Provider


class TestProvider:
    def test_runtime_checkable(self):
        class MyProvider:
            async def complete(self, prompt: str, model: str) -> str:
                return "response"

        assert isinstance(MyProvider(), Provider)

    def test_non_provider(self):
        class NotAProvider:
            pass

        assert not isinstance(NotAProvider(), Provider)

    async def test_fake_provider(self, fake_provider):
        result = await fake_provider.complete("hello", "test-model")
        assert result == "fake response"
        assert fake_provider.calls == [("hello", "test-model")]

    async def test_fake_provider_custom_responses(self):
        from tests.conftest import FakeProvider

        provider = FakeProvider(responses={"gpt-4": "custom answer"})
        result = await provider.complete("prompt", "gpt-4")
        assert result == "custom answer"
