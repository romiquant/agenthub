from app.memory.service import MemoryService


def test_fact_source_merge_deduplicates_legacy_and_repeated_references():
    source_a = {"type": "conversation", "id": "conv-1"}
    source_b = {"type": "task", "id": "task-2"}
    merged = MemoryService._merge_fact_sources(
        {
            "agenthub_sources": [source_a, source_b, source_a],
            "agenthub_source": source_a,
        },
        source_b,
    )
    assert merged == [source_a, source_b]
