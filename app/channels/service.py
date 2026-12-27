"""Channel-agnostic conversation service.

Web Chat (Streamlit frontend) and Feishu (phase 2) are adapters over this
service: they render and deliver, they contain no agent logic. A user
message becomes one agent task; the assistant reply is written back into
the conversation when the task reaches a terminal state.

Approval semantics are fail-closed and channel-independent: one-time
token (sha256 at rest), bound to the initiator, expiry judged at decision
time, exactly one decision ever takes effect.
"""

import hashlib
import hmac
import secrets
import time
from collections.abc import Iterator
from datetime import datetime, timedelta, timezone
from typing import Any
from uuid import UUID

from app.auth import Principal
from app.channels.repository import (
    ApprovalNotFound,
    ChannelRepository,
    ConversationNotFound,
)
from app.runtime.repository import TaskNotFound
from app.observability import span
from app.runtime.service import TaskService

TERMINAL_STATES = {"SUCCEEDED", "FAILED", "CANCELLED"}
HISTORY_LIMIT = 20
APPROVAL_TTL = timedelta(hours=24)


class PermissionDenied(Exception):
    """Role does not allow this action (viewer is read-only)."""


class ApprovalRejected(Exception):
    """Decision refused fail-closed; `reason` is safe to surface."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


def _hash_token(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


class ConversationService:
    def __init__(
        self,
        repository: ChannelRepository,
        task_service: TaskService,
        *,
        task_type: str = "agent_execution",
        poll_interval_seconds: float = 0.5,
        max_polls: int = 240,
    ):
        self._repository = repository
        self._tasks = task_service
        self._task_type = task_type
        self._poll_interval = poll_interval_seconds
        self._max_polls = max_polls

    # -- conversations ---------------------------------------------------
    def create_conversation(
        self, principal: Principal, channel: str = "web", title: str = "",
        channel_conversation_key: str | None = None,
    ) -> dict[str, Any]:
        if principal.role == "viewer":
            raise PermissionDenied("viewer_read_only")
        return self._repository.create_conversation(
            principal, channel, title, channel_conversation_key
        )

    def list_conversations(self, principal: Principal) -> list[dict[str, Any]]:
        return self._repository.list_conversations(principal)

    def _require_conversation(
        self, principal: Principal, conversation_id: UUID
    ) -> dict[str, Any]:
        conversation = self._repository.get_conversation(principal, conversation_id)
        if conversation is None:
            raise ConversationNotFound
        return conversation

    def history(
        self, principal: Principal, conversation_id: UUID,
        limit: int = 50, offset: int = 0,
    ) -> list[dict[str, Any]]:
        self._require_conversation(principal, conversation_id)
        return self._repository.list_messages(
            principal, conversation_id, limit=limit, offset=offset
        )

    # -- messaging ---------------------------------------------------------
    def post_message(
        self, principal: Principal, conversation_id: UUID, content: str,
        channel_message_id: str | None = None,
    ) -> dict[str, Any]:
        with span(
            "channel_message",
            {
                "gen_ai.operation.name": "invoke_agent",
                "agenthub.tenant_id": principal.tenant_id,
                "agenthub.conversation_id": str(conversation_id),
            },
        ) as msg_span:
            result = self._post_message_inner(
                principal, conversation_id, content, channel_message_id
            )
            task = result.get("task") or {}
            msg_span.set_attribute("agenthub.task_id", task.get("id"))
            msg_span.set_attribute(
                "agenthub.deduplicated", result.get("deduplicated")
            )
            return result

    def _post_message_inner(
        self, principal: Principal, conversation_id: UUID, content: str,
        channel_message_id: str | None = None,
    ) -> dict[str, Any]:
        """Persist a user message and start one agent task for it.

        Channel redelivery (same channel_message_id) returns the existing
        message without starting a second task.
        """
        if principal.role == "viewer":
            raise PermissionDenied("viewer_read_only")
        self._require_conversation(principal, conversation_id)
        message, created = self._repository.add_message(
            principal, conversation_id, "user", content,
            channel_message_id=channel_message_id,
        )
        if not created:
            return {"message": message, "task": None, "deduplicated": True}
        history = self._repository.list_messages(
            principal, conversation_id, limit=HISTORY_LIMIT,
            offset=max(0, self._message_count(principal, conversation_id)
                       - HISTORY_LIMIT),
        )
        task = self._tasks.submit(
            principal,
            self._task_type,
            {
                "goal": content,
                "conversation_id": str(conversation_id),
                "history": [
                    {"role": item["role"], "content": item["content"]}
                    for item in history
                ],
            },
        )
        return {"message": message, "task": task, "deduplicated": False}

    def _message_count(self, principal: Principal, conversation_id: UUID) -> int:
        return len(self._repository.list_messages(
            principal, conversation_id, limit=100000
        ))

    def sync_task_result(
        self, principal: Principal, conversation_id: UUID, task_id: UUID
    ) -> dict[str, Any] | None:
        """Write the assistant reply once the task is terminal.

        Idempotent: the assistant message dedups on
        channel_message_id=f"task:{task_id}:assistant".
        """
        try:
            task = self._tasks.get(principal, task_id)
        except TaskNotFound:
            return None
        if task["state"] not in TERMINAL_STATES:
            return None
        if task["state"] == "SUCCEEDED":
            result = task.get("result") or {}
            content = result.get("summary") or ""
            findings = result.get("findings") or []
            if findings:
                content = content + "\n" + "\n".join(f"- {f}" for f in findings)
        else:
            error = task.get("error") or {}
            content = f"任务{task['state']}：{error.get('code', 'unknown')}"
        message, _ = self._repository.add_message(
            principal, conversation_id, "assistant", content,
            channel_message_id=f"task:{task_id}:assistant",
            task_id=task_id,
        )
        return message

    # -- approvals ---------------------------------------------------------
    def create_approval(
        self, principal: Principal, conversation_id: UUID | None,
        proposal: dict[str, Any],
        initiator_external_id: str | None = None,
        ttl: timedelta = APPROVAL_TTL,
    ) -> dict[str, Any]:
        """Create a pending approval; the plaintext token is returned once
        (it travels in the card/button), only its sha256 is stored."""
        if conversation_id is not None:
            self._require_conversation(principal, conversation_id)
        token = secrets.token_urlsafe(32)
        approval = self._repository.create_approval(
            principal, conversation_id, _hash_token(token), proposal,
            datetime.now(timezone.utc) + ttl,
            initiator_external_id=initiator_external_id,
        )
        return {**self._public_approval(approval), "token": token}

    @staticmethod
    def _public_approval(approval: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in approval.items() if k != "token_hash"}

    def decide_approval(
        self, principal: Principal, approval_id: UUID, token: str,
        decision: str,
        actor_external_id: str | None = None,
    ) -> dict[str, Any]:
        with span(
            "approval_decision",
            {
                "agenthub.tenant_id": principal.tenant_id,
                "agenthub.approval_id": str(approval_id),
                "agenthub.decision": decision,
            },
        ) as approval_span:
            try:
                result = self._decide_approval_inner(
                    principal, approval_id, token, decision,
                    actor_external_id=actor_external_id,
                )
            except ApprovalRejected as exc:
                approval_span.set_attribute("agenthub.decision_result", exc.reason)
                approval_span.set_status_error(exc.reason)
                raise
            approval_span.set_attribute("agenthub.decision_result", decision)
            return result

    def _decide_approval_inner(
        self, principal: Principal, approval_id: UUID, token: str,
        decision: str,
        actor_external_id: str | None = None,
    ) -> dict[str, Any]:
        """Apply one decision fail-closed.

        Wrong token, non-initiator actor, expiry, or an already-decided
        approval all refuse with zero writes beyond the expiry marker.
        """
        if principal.role == "viewer":
            raise ApprovalRejected("viewer_read_only")
        if decision not in ("approved", "rejected"):
            raise ApprovalRejected("invalid_decision")
        approval = self._repository.get_approval(principal, approval_id)
        if approval is None:
            raise ApprovalNotFound
        if approval["status"] != "pending":
            raise ApprovalRejected("already_decided")
        expires_at = approval["expires_at"]
        if isinstance(expires_at, str):
            expires_at = datetime.fromisoformat(expires_at)
        if datetime.now(timezone.utc) >= expires_at:
            self._repository.transition_approval(
                principal, approval_id, "pending", "expired"
            )
            raise ApprovalRejected("expired")
        if not hmac.compare_digest(_hash_token(token), approval["token_hash"]):
            raise ApprovalRejected("invalid_token")
        initiator = approval.get("initiator_external_id")
        if initiator is not None and actor_external_id != initiator:
            raise ApprovalRejected("not_initiator")
        updated = self._repository.transition_approval(
            principal, approval_id, "pending", decision
        )
        if updated is None:
            raise ApprovalRejected("already_decided")
        return self._public_approval(updated)

    def consume_approval(
        self, principal: Principal, approval_id: UUID
    ) -> dict[str, Any]:
        """Mark an approved approval consumed (the gated write ran)."""
        updated = self._repository.transition_approval(
            principal, approval_id, "approved", "consumed"
        )
        if updated is None:
            raise ApprovalRejected("not_approved")
        return self._public_approval(updated)

    # -- SSE events ----------------------------------------------------------
    def events(
        self, principal: Principal, conversation_id: UUID,
        task_id: UUID | None = None,
        since: str | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Yield channel events for one conversation/task.

        Event ids are deterministic (tool:<call_id>:start,
        approval:<id>, done:<task_id>), so a reconnect with
        Last-Event-ID/since skips everything up to that id and never
        re-sends done. Polls task state until terminal, then emits the
        assistant token + done (or error) and returns.
        """
        self._require_conversation(principal, conversation_id)
        seen: set[str] = set()
        skip_until = since
        for _ in range(self._max_polls):
            batch: list[dict[str, Any]] = []
            for approval in self._repository.list_pending_approvals(
                principal, conversation_id
            ):
                batch.append({
                    "id": f"approval:{approval['id']}",
                    "event": "approval_required",
                    "data": self._public_approval(approval),
                })
            task = None
            if task_id is not None:
                try:
                    task = self._tasks.get(principal, task_id)
                except TaskNotFound:
                    task = None
            if task is not None:
                result = task.get("result") or {}
                for call in result.get("tool_calls") or []:
                    call_id = call.get("tool_call_id")
                    batch.append({
                        "id": f"tool:{call_id}:start",
                        "event": "tool_start",
                        "data": {"tool": call.get("tool_name"),
                                 "tool_call_id": call_id},
                    })
                    batch.append({
                        "id": f"tool:{call_id}:end",
                        "event": "tool_end",
                        "data": {"tool": call.get("tool_name"),
                                 "tool_call_id": call_id},
                    })
                if task["state"] in TERMINAL_STATES:
                    message = self.sync_task_result(
                        principal, conversation_id, task_id
                    )
                    if task["state"] == "SUCCEEDED":
                        batch.append({
                            "id": f"token:{task_id}",
                            "event": "token",
                            "data": {"text": (message or {}).get("content", "")},
                        })
                        batch.append({
                            "id": f"done:{task_id}",
                            "event": "done",
                            "data": {"task_id": str(task_id),
                                     "state": task["state"]},
                        })
                    else:
                        batch.append({
                            "id": f"error:{task_id}",
                            "event": "error",
                            "data": {"task_id": str(task_id),
                                     "state": task["state"],
                                     "error": task.get("error")},
                        })
                    yield from self._emit(batch, seen, skip_until)
                    return
            yield from self._emit(batch, seen, skip_until)
            if task_id is None:
                return
            if self._poll_interval:
                time.sleep(self._poll_interval)

    @staticmethod
    def _emit(batch, seen, skip_until):
        for event in batch:
            if skip_until is not None:
                if event["id"] == skip_until:
                    skip_until = None
                seen.add(event["id"])
                continue
            if event["id"] in seen:
                continue
            seen.add(event["id"])
            yield event
