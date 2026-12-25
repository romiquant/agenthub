from app.memory.provider import Mem0Provider


class FakeMem0:
    def __init__(self):
        self.calls = []

    def add(self, messages, **kwargs):
        self.calls.append(("add", messages, kwargs))
        return {"results": []}

    def search(self, query, **kwargs):
        self.calls.append(("search", query, kwargs))
        return {"results": []}

    def get_all(self, **kwargs):
        self.calls.append(("get_all", kwargs))
        return {"results": []}

    def get(self, memory_id):
        self.calls.append(("get", memory_id))
        return {"id": memory_id, "user_id": "scope"}

    def update(self, **kwargs):
        self.calls.append(("update", kwargs))
        return {"ok": True}

    def delete(self, memory_id):
        self.calls.append(("delete", memory_id))
        return {"ok": True}

    def close(self):
        self.calls.append(("close",))


def test_mem0_adapter_uses_oss_signatures():
    raw = FakeMem0()
    provider = Mem0Provider(raw)
    messages = [{"role": "user", "content": "hello"}]

    source_metadata = {"agenthub_source": {"type": "conversation", "id": "conv-1"}}
    provider.add(messages, scope="scope", metadata=source_metadata, infer=False)
    provider.search("query", scope="scope", top_k=5)
    provider.get_all(
        scope="scope",
        top_k=12,
        filters={"agenthub_fact_key": "profile.language", "user_id": "attacker"},
    )
    provider.get("memory-1")
    provider.update(
        "memory-1",
        text="changed",
        metadata={"agenthub_fact_key": "profile.language"},
    )
    provider.delete("memory-1")
    provider.close()
    provider.close()  # close is idempotent

    assert raw.calls[0] == (
        "add",
        messages,
        {"user_id": "scope", "metadata": source_metadata, "infer": False},
    )
    assert raw.calls[1] == (
        "search",
        "query",
        {"filters": {"user_id": "scope"}, "top_k": 5},
    )
    assert raw.calls[2] == (
        "get_all",
        {
            "filters": {"agenthub_fact_key": "profile.language", "user_id": "scope"},
            "top_k": 12,
        },
    )
    assert raw.calls[3] == ("get", "memory-1")
    assert raw.calls[4] == (
        "update",
        {
            "memory_id": "memory-1",
            "text": "changed",
            "metadata": {"agenthub_fact_key": "profile.language"},
        },
    )
    assert raw.calls[5] == ("delete", "memory-1")
    assert raw.calls[6] == ("close",)
