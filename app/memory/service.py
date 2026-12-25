import hashlib
from typing import Any

from app.auth import Principal
from app.memory.provider import MemoryProvider


class MemoryNotFound(Exception):
    """Raised when a memory is absent or not owned by the current principal."""


class MemoryService:
    def __init__(self, provider: MemoryProvider):
        self._provider = provider

    @staticmethod
    def _scope(principal: Principal) -> str:
        """Build a stable, opaque Mem0 user_id from the authenticated tenant/user pair."""
        tenant = principal.tenant_id.encode("utf-8")
        user = principal.user_id.encode("utf-8")
        payload = len(tenant).to_bytes(4, "big") + tenant + len(user).to_bytes(4, "big") + user
        return "ah_" + hashlib.sha256(payload).hexdigest()

    @staticmethod
    def _require_owned(record: dict[str, Any] | None, scope: str) -> dict[str, Any]:
        if not isinstance(record, dict) or record.get("user_id") != scope:
            # Hide the distinction between a missing ID and another tenant's record.
            raise MemoryNotFound
        return record

    def add(
        self,
        principal: Principal,
        messages: list[dict[str, str]],
        source: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        metadata = {"agenthub_source": source} if source else None
        return self._provider.add(messages, scope=self._scope(principal), metadata=metadata)

    @staticmethod
    def _require_scoped_results(result: dict[str, Any], scope: str) -> dict[str, Any]:
        rows = result.get("results") if isinstance(result, dict) else None
        if not isinstance(rows, list):
            raise TypeError("Memory provider returned an invalid result envelope")
        if any(not isinstance(row, dict) or row.get("user_id") != scope for row in rows):
            raise RuntimeError("Memory provider returned a record outside the requested scope")
        return result

    def search(self, principal: Principal, query: str, limit: int) -> dict[str, Any]:
        scope = self._scope(principal)
        result = self._provider.search(query, scope=scope, top_k=limit)
        return self._require_scoped_results(result, scope)

    def get_all(self, principal: Principal, limit: int) -> dict[str, Any]:
        scope = self._scope(principal)
        result = self._provider.get_all(scope=scope, top_k=limit)
        return self._require_scoped_results(result, scope)

    def get(self, principal: Principal, memory_id: str) -> dict[str, Any]:
        scope = self._scope(principal)
        return self._require_owned(self._provider.get(memory_id), scope)

    def update(self, principal: Principal, memory_id: str, text: str) -> dict[str, Any]:
        scope = self._scope(principal)
        self._require_owned(self._provider.get(memory_id), scope)
        self._provider.update(memory_id, text=text)
        # Mem0 OSS returns an acknowledgement, not the updated record.
        return self._require_owned(self._provider.get(memory_id), scope)

    def delete(self, principal: Principal, memory_id: str) -> dict[str, Any]:
        scope = self._scope(principal)
        self._require_owned(self._provider.get(memory_id), scope)
        return self._provider.delete(memory_id)

    def close(self) -> None:
        close = getattr(self._provider, "close", None)
        if callable(close):
            close()
