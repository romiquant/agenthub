"""LLM provider selection: fail fast without a key, explicit fake for eval."""

import pytest

from app.agent.factory import create_llm_provider
from app.agent.llm import FakeLLMProvider, OpenAICompatibleProvider
from app.config import Settings


def test_fake_mode_returns_fake_provider():
    assert isinstance(create_llm_provider(Settings(llm_mode="fake")), FakeLLMProvider)


def test_auto_without_key_fails_fast(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    with pytest.raises(ValueError, match="no LLM API key"):
        create_llm_provider(Settings(llm_mode="auto", llm_api_key=None, openai_api_key=None))


def test_openai_without_key_fails_fast(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    with pytest.raises(ValueError, match="no LLM API key"):
        create_llm_provider(Settings(llm_mode="openai", llm_api_key=None, openai_api_key=None))


def test_auto_with_key_uses_openai_compatible():
    provider = create_llm_provider(Settings(llm_mode="auto", llm_api_key="k"))
    assert isinstance(provider, OpenAICompatibleProvider)


def test_openai_api_key_fallback():
    provider = create_llm_provider(Settings(llm_mode="openai", openai_api_key="k"))
    assert isinstance(provider, OpenAICompatibleProvider)