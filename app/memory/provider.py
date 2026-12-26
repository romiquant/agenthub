from typing import Any, Protocol


class MemoryProvider(Protocol):
    """Storage/engine port consumed by the application service."""

    def add(
        self,
        messages: list[dict[str, str]],
        *,
        scope: str,
        metadata: dict[str, Any] | None = None,
        infer: bool = True,
    ) -> dict[str, Any]: ...

    def search(self, query: str, *, scope: str, top_k: int) -> dict[str, Any]: ...

    def get_all(
        self,
        *,
        scope: str,
        top_k: int,
        filters: dict[str, Any] | None = None,
    ) -> dict[str, Any]: ...

    def get(self, memory_id: str) -> dict[str, Any] | None: ...

    def update(
        self,
        memory_id: str,
        *,
        text: str,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]: ...

    def delete(self, memory_id: str) -> dict[str, Any]: ...

    def close(self) -> None: ...


class Mem0Provider:
    """Adapter for the self-hosted Mem0 OSS Memory API (not the hosted MemoryClient)."""

    def __init__(self, memory: Any):
        self._memory = memory

    def add(
        self,
        messages: list[dict[str, str]],
        *,
        scope: str,
        metadata: dict[str, Any] | None = None,
        infer: bool = True,
    ) -> dict[str, Any]:
        return self._memory.add(
            messages,
            user_id=scope,
            metadata=metadata,
            infer=infer,
        )

    def search(self, query: str, *, scope: str, top_k: int) -> dict[str, Any]:
        return self._memory.search(query, filters={"user_id": scope}, top_k=top_k)

    def get_all(
        self,
        *,
        scope: str,
        top_k: int,
        filters: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        # The authenticated user scope always overrides any caller-supplied value.
        effective_filters = dict(filters or {})
        effective_filters["user_id"] = scope
        return self._memory.get_all(filters=effective_filters, top_k=top_k)

    def get(self, memory_id: str) -> dict[str, Any] | None:
        return self._memory.get(memory_id)

    def update(
        self,
        memory_id: str,
        *,
        text: str,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return self._memory.update(memory_id=memory_id, text=text, metadata=metadata)

    def delete(self, memory_id: str) -> dict[str, Any]:
        return self._memory.delete(memory_id)

    def close(self) -> None:
        # Memory.close() closes the SQLite history connection. Dropping the final
        # Memory reference also lets PGVector.__del__ close its psycopg pool.
        memory, self._memory = self._memory, None
        if memory is not None:
            memory.close()
