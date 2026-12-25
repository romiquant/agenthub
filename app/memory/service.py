from typing import Any

from app.auth import Principal
from app.memory.provider import MemoryProvider


class MemoryNotFound(Exception):
    pass


class MemoryService:
    def __init__(self, provider: MemoryProvider):
        self._provider = provider

    @staticmethod
    def _scope(principal: Principal) -> str:
        # Namespacing prevents two tenants with the same user ID sharing Mem0 records.
        return f"tenant:{principal.tenant_id}:user:{principal.user_id}"

    def add(self, principal: Principal, messages: list[dict[str, str]]) -> dict[str, Any]:
        return self._provider.add(messages, scope=self._scope(principal))

    def search(self, principal: Principal, query: str, limit: int) -> dict[str, Any]:
        return self._provider.search(query, scope=self._scope(principal), limit=limit)

    def get_all(self, principal: Principal) -> dict[str, Any]:
        return self._provider.get_all(scope=self._scope(principal))

    def update(self, principal: Principal, memory_id: str, data: str) -> dict[str, Any]:
        try:
            return self._provider.update(memory_id, data, scope=self._scope(principal))
        except KeyError:
            raise MemoryNotFound(memory_id) from None

    def delete(self, principal: Principal, memory_id: str) -> dict[str, Any]:
        try:
            return self._provider.delete(memory_id, scope=self._scope(principal))
        except KeyError:
            raise MemoryNotFound(memory_id) from None
