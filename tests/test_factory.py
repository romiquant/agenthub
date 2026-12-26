import os
import sys
from types import SimpleNamespace

from app.config import DEFAULT_MEM0_CUSTOM_INSTRUCTIONS, Settings
from app.memory import factory


class FakeMemory:
    received_config = None
    instance = object()

    @classmethod
    def from_config(cls, config):
        cls.received_config = config
        return cls.instance


def test_factory_builds_configured_mem0_oss_provider(tmp_path, monkeypatch):
    monkeypatch.delenv("MEM0_TELEMETRY", raising=False)
    monkeypatch.setitem(sys.modules, "mem0", SimpleNamespace(Memory=FakeMemory))
    history_path = tmp_path / "history" / "mem0.db"
    settings = Settings(
        openai_api_key="test-key",
        mem0_telemetry=False,
        mem0_history_db_path=str(history_path),
        postgres_host="db",
        postgres_port=5432,
        postgres_db="agenthub_test",
        postgres_user="agenthub",
        postgres_password="test-password",
        mem0_collection="test_memories",
        embedding_model="text-embedding-3-small",
        embedding_dims=1536,
        mem0_llm_model="gpt-5-mini",
    )

    provider = factory.create_memory_provider(settings)

    assert isinstance(provider, factory.Mem0Provider)
    assert provider._memory is FakeMemory.instance
    assert os.environ["MEM0_TELEMETRY"] == "false"
    assert history_path.parent.is_dir()

    config = FakeMemory.received_config
    assert config["llm"]["config"]["model"] == "gpt-5-mini"
    assert config["embedder"]["config"]["model"] == "text-embedding-3-small"
    assert config["vector_store"]["provider"] == "pgvector"
    assert config["vector_store"]["config"]["host"] == "db"
    assert config["vector_store"]["config"]["embedding_model_dims"] == 1536
    assert config["history_db_path"] == str(history_path)
    assert config["custom_instructions"] == DEFAULT_MEM0_CUSTOM_INSTRUCTIONS
    assert "temporary task state" in config["custom_instructions"]


def test_factory_accepts_custom_memory_extraction_policy(tmp_path, monkeypatch):
    monkeypatch.delenv("MEM0_TELEMETRY", raising=False)
    monkeypatch.setitem(sys.modules, "mem0", SimpleNamespace(Memory=FakeMemory))
    settings = Settings(
        openai_api_key="test-key",
        mem0_history_db_path=str(tmp_path / "history.db"),
        mem0_custom_instructions="Store only explicitly approved long-term facts.",
    )

    factory.create_memory_provider(settings)

    assert FakeMemory.received_config["custom_instructions"] == (
        "Store only explicitly approved long-term facts."
    )


def test_factory_uses_default_policy_when_compose_passes_empty_value(tmp_path, monkeypatch):
    monkeypatch.delenv("MEM0_TELEMETRY", raising=False)
    monkeypatch.setitem(sys.modules, "mem0", SimpleNamespace(Memory=FakeMemory))
    settings = Settings(
        openai_api_key="test-key",
        mem0_history_db_path=str(tmp_path / "history.db"),
        mem0_custom_instructions="",
    )

    factory.create_memory_provider(settings)

    assert FakeMemory.received_config["custom_instructions"] == DEFAULT_MEM0_CUSTOM_INSTRUCTIONS
