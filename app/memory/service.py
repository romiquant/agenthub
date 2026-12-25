import hashlib
from contextlib import AbstractContextManager, nullcontext
from typing import Any, Protocol

from app.auth import Principal
from app.memory.provider import MemoryProvider
from app.memory.policy import MemoryWritePolicy


class MemoryNotFound(Exception):
    """Raised when a memory is absent or not owned by the current principal."""


class MemoryConflict(Exception):
    """Raised when a supposedly unique fact key already maps to multiple memories."""


class FactLock(Protocol):
    def hold(self, scope: str, fact_key: str) -> AbstractContextManager[None]: ...


class MemoryService:
    def __init__(
        self,
        provider: MemoryProvider,
        fact_lock: FactLock | None = None,
        write_policy: MemoryWritePolicy | None = None,
    ):
        self._provider = provider
        self._fact_lock = fact_lock
        self._write_policy = write_policy or MemoryWritePolicy()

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

    def _assert_write_allowed(
        self,
        *,
        text: str,
        write_intent: str,
        user_confirmed: bool,
        memory_type: str,
    ) -> None:
        self._write_policy.assert_allowed(
            text=text,
            write_intent=write_intent,
            user_confirmed=user_confirmed,
            memory_type=memory_type,
        )

    def add(
        self,
        principal: Principal,
        messages: list[dict[str, str]],
        source: dict[str, Any] | None = None,
        *,
        write_intent: str = "runtime_recommendation",
        user_confirmed: bool = False,
        memory_type: str = "semantic",
    ) -> dict[str, Any]:
        content = "\n".join(message.get("content", "") for message in messages)
        self._assert_write_allowed(
            text=content,
            write_intent=write_intent,
            user_confirmed=user_confirmed,
            memory_type=memory_type,
        )
        metadata = {
            "agenthub_memory_type": memory_type,
            "agenthub_write_intent": write_intent,
            "agenthub_user_confirmed": user_confirmed,
        }
        if source:
            metadata["agenthub_source"] = source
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

    def _fact_write_lock(self, scope: str, record: dict[str, Any]):
        fact_key = self._record_metadata(record).get("agenthub_fact_key")
        if not fact_key:
            return nullcontext()
        if self._fact_lock is None:
            raise RuntimeError("Mutating a fact-key memory requires a configured distributed lock")
        return self._fact_lock.hold(scope, fact_key)

    def update(self, principal: Principal, memory_id: str, text: str) -> dict[str, Any]:
        scope = self._scope(principal)
        current = self._require_owned(self._provider.get(memory_id), scope)
        memory_type = self._record_metadata(current).get("agenthub_memory_type", "semantic")
        self._assert_write_allowed(
            text=text,
            write_intent="explicit_user_request",
            user_confirmed=True,
            memory_type=memory_type,
        )
        with self._fact_write_lock(scope, current):
            # Re-read after acquiring the lock to avoid acting on stale ownership/state.
            current = self._require_owned(self._provider.get(memory_id), scope)
            self._provider.update(memory_id, text=text)
            # Mem0 OSS returns an acknowledgement, not the updated record.
            return self._require_owned(self._provider.get(memory_id), scope)

    def delete(self, principal: Principal, memory_id: str) -> dict[str, Any]:
        scope = self._scope(principal)
        current = self._require_owned(self._provider.get(memory_id), scope)
        with self._fact_write_lock(scope, current):
            current = self._require_owned(self._provider.get(memory_id), scope)
            return self._provider.delete(memory_id)

    @staticmethod
    def _record_metadata(record: dict[str, Any]) -> dict[str, Any]:
        metadata = record.get("metadata")
        return metadata if isinstance(metadata, dict) else {}

    @staticmethod
    def _merge_fact_sources(
        existing_metadata: dict[str, Any],
        source: dict[str, Any],
    ) -> list[dict[str, Any]]:
        sources: list[dict[str, Any]] = []
        existing_sources = existing_metadata.get("agenthub_sources")
        if isinstance(existing_sources, list):
            for item in existing_sources:
                if isinstance(item, dict) and item not in sources:
                    sources.append(item)

        # Preserve the original single-source field written by the initial API.
        legacy_source = existing_metadata.get("agenthub_source")
        if isinstance(legacy_source, dict) and legacy_source not in sources:
            sources.append(legacy_source)

        if source not in sources:
            sources.append(source)
        return sources

    def upsert_fact(
        self,
        principal: Principal,
        fact_key: str,
        text: str,
        source: dict[str, Any],
        *,
        write_intent: str = "runtime_recommendation",
        user_confirmed: bool = False,
        memory_type: str = "semantic",
    ) -> dict[str, Any]:
        """Create or update one caller-keyed fact, serialized across concurrent requests.

        This is deterministic upsert by a caller-provided key. It does not infer
        entities or resolve arbitrary natural-language conflicts.
        """
        self._assert_write_allowed(
            text=text,
            write_intent=write_intent,
            user_confirmed=user_confirmed,
            memory_type=memory_type,
        )
        if self._fact_lock is None:
            raise RuntimeError("Fact upsert requires a configured distributed lock")

        scope = self._scope(principal)
        with self._fact_lock.hold(scope, fact_key):
            found = self._provider.get_all(
                scope=scope,
                top_k=2,
                filters={"agenthub_fact_key": fact_key},
            )
            self._require_scoped_results(found, scope)
            records = [
                record
                for record in found["results"]
                if self._record_metadata(record).get("agenthub_fact_key") == fact_key
            ]

            if len(records) > 1:
                raise MemoryConflict(f"Fact key '{fact_key}' maps to multiple memories")

            if records:
                existing = records[0]
                memory_id = existing["id"]
                metadata = self._record_metadata(existing)
                existing_type = metadata.get("agenthub_memory_type", memory_type)
                if existing_type != memory_type:
                    raise MemoryConflict(f"Fact key '{fact_key}' cannot change memory type")
                updated_metadata = {
                    "agenthub_fact_key": fact_key,
                    "agenthub_memory_type": memory_type,
                    "agenthub_write_intent": write_intent,
                    "agenthub_user_confirmed": user_confirmed,
                    "agenthub_sources": self._merge_fact_sources(metadata, source),
                }
                self._provider.update(memory_id, text=text, metadata=updated_metadata)
                updated = self._require_owned(self._provider.get(memory_id), scope)
                if self._record_metadata(updated).get("agenthub_fact_key") != fact_key:
                    raise RuntimeError("Updated memory lost its fact key metadata")
                return {"action": "updated", "memory": updated}

            created = self._provider.add(
                [{"role": "user", "content": text}],
                scope=scope,
                metadata={
                    "agenthub_fact_key": fact_key,
                    "agenthub_memory_type": memory_type,
                    "agenthub_write_intent": write_intent,
                    "agenthub_user_confirmed": user_confirmed,
                    "agenthub_sources": [source],
                },
                infer=False,
            )
            results = created.get("results") if isinstance(created, dict) else None
            if not isinstance(results, list) or len(results) != 1:
                raise RuntimeError("Mem0 did not create exactly one fact memory")
            memory_id = results[0].get("id")
            if not isinstance(memory_id, str) or not memory_id:
                raise RuntimeError("Mem0 fact creation returned no memory ID")
            memory = self._require_owned(self._provider.get(memory_id), scope)
            if self._record_metadata(memory).get("agenthub_fact_key") != fact_key:
                raise RuntimeError("Created memory lost its fact key metadata")
            return {"action": "created", "memory": memory}

    def close(self) -> None:
        close = getattr(self._provider, "close", None)
        if callable(close):
            close()
