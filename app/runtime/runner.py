import logging
import threading
from typing import Any, Protocol
from uuid import UUID

from app.auth import Principal
from app.memory.policy import MemoryConfirmationRequired
from app.memory.service import MemoryService
from app.runtime.repository import (
    CancellationRequested,
    LeaseLost,
)
from app.runtime.tool_ledger import (
    SideEffectClass,
    ToolExecutionLedger,
    ToolOutcome,
    fingerprint_request,
)
from app.runtime.state import TaskStatus
from app.runtime.workspace import TaskWorkspace, WorkspaceManager
from app.runtime.worker import WorkerService


class TaskCancellationRequested(Exception):
    """Raised by a handler when the Runtime has requested cooperative cancellation."""


class WorkerLeaseLost(Exception):
    """Raised by a handler context after its lease can no longer be renewed."""


class RetryableTaskError(Exception):
    """Raised by a handler for a transient failure that may succeed on retry.

    Only the stable error code is persisted; raw messages never reach the
    task record. The Runtime schedules the next attempt with exponential
    backoff until the task's max_attempts is exhausted.
    """

    def __init__(self, code: str = "RETRYABLE_FAILURE"):
        super().__init__(code)
        self.code = code[:128]


class RetryPolicy:
    """Exponential backoff for retryable handler failures."""

    def __init__(
        self,
        *,
        base_delay_seconds: float = 5.0,
        max_delay_seconds: float = 300.0,
        multiplier: float = 2.0,
    ):
        if base_delay_seconds < 0 or max_delay_seconds < base_delay_seconds:
            raise ValueError("invalid retry delay bounds")
        if multiplier < 1:
            raise ValueError("retry multiplier must be at least 1")
        self.base_delay_seconds = base_delay_seconds
        self.max_delay_seconds = max_delay_seconds
        self.multiplier = multiplier

    def delay_for_attempt(self, attempt: int) -> float:
        return min(
            self.max_delay_seconds,
            self.base_delay_seconds * (self.multiplier ** max(0, attempt - 1)),
        )


class TaskHandler(Protocol):
    def __call__(
        self,
        task: dict[str, Any],
        context: "WorkerExecutionContext",
    ) -> dict[str, Any]: ...


class TaskHandlerRegistry:
    """Explicit allow-list of task handlers; task input cannot select import paths."""

    def __init__(self):
        self._handlers: dict[str, TaskHandler] = {}

    def register(self, task_type: str, handler: TaskHandler) -> None:
        if not task_type or len(task_type) > 128:
            raise ValueError("task_type must contain 1 to 128 characters")
        if task_type in self._handlers:
            raise ValueError(f"handler already registered for task_type '{task_type}'")
        if not callable(handler):
            raise TypeError("task handler must be callable")
        self._handlers[task_type] = handler

    def get(self, task_type: str) -> TaskHandler | None:
        return self._handlers.get(task_type)


class WorkerExecutionContext:
    """Lease-aware context passed to a trusted task handler."""

    def __init__(
        self,
        worker: WorkerService,
        worker_id: str,
        task: dict[str, Any],
        cancel_requested: threading.Event,
        lease_lost: threading.Event,
        tool_ledger: ToolExecutionLedger | None = None,
        memory_service: MemoryService | None = None,
        resume_checkpoint: dict[str, Any] | None = None,
        workspace: TaskWorkspace | None = None,
    ):
        self._worker = worker
        self._worker_id = worker_id
        self._task_id = UUID(task["id"])
        self._fencing_token = task["fencing_token"]
        self.task = task
        self._cancel_requested = cancel_requested
        self._lease_lost = lease_lost
        self._tool_ledger = tool_ledger
        self._memory_service = memory_service
        self.resume_checkpoint = resume_checkpoint
        self._workspace = workspace

    @property
    def workspace(self) -> TaskWorkspace:
        """This attempt's isolated directory; removed after the handler ends.

        Ephemeral by design: a recovered attempt gets a fresh directory, so
        artifacts that must survive belong in the database or object
        storage, never only in local files.
        """
        if self._workspace is None:
            raise RuntimeError("Task workspace is not configured for this Worker")
        return self._workspace

    @property
    def resume_state(self) -> dict[str, Any] | None:
        """Payload of the latest checkpoint from a previous attempt, if any."""
        if not self.resume_checkpoint:
            return None
        payload = self.resume_checkpoint.get("payload")
        return payload if isinstance(payload, dict) else None

    @property
    def is_resumed(self) -> bool:
        return self.resume_state is not None and self.attempt > 1

    def _memory_principal(self) -> Principal:
        if self._memory_service is None:
            raise RuntimeError("Memory Service is not configured for this Worker")
        tenant_id = self.task.get("tenant_id")
        user_id = self.task.get("user_id")
        if not isinstance(tenant_id, str) or not tenant_id:
            raise RuntimeError("Claimed task is missing its tenant identity")
        if not isinstance(user_id, str) or not user_id:
            raise RuntimeError("Claimed task is missing its user identity")
        return Principal(tenant_id=tenant_id, user_id=user_id)

    @property
    def task_id(self) -> UUID:
        return self._task_id

    @property
    def attempt(self) -> int:
        return int(self.task["attempt"])

    @property
    def worker_id(self) -> str:
        return self._worker_id

    @property
    def fencing_token(self) -> int:
        return int(self._fencing_token)

    def ensure_active(self) -> None:
        if self._lease_lost.is_set():
            raise WorkerLeaseLost
        if self._cancel_requested.is_set():
            raise TaskCancellationRequested

    def save_checkpoint(
        self,
        payload: dict[str, Any],
        *,
        checkpoint_type: str = "runtime_state",
        schema_version: int = 1,
    ) -> dict[str, Any]:
        self.ensure_active()
        return self._worker.save_checkpoint(
            self._task_id,
            self._worker_id,
            self._fencing_token,
            payload,
            checkpoint_type=checkpoint_type,
            schema_version=schema_version,
        )

    def get_latest_checkpoint(self) -> dict[str, Any] | None:
        self.ensure_active()
        return self._worker.get_latest_checkpoint(
            self._task_id,
            self._worker_id,
            self._fencing_token,
        )

    def search_memories(self, query: str, limit: int = 5) -> dict[str, Any]:
        """Search only the memory scope belonging to the claimed task owner."""
        self.ensure_active()
        if self._memory_service is None:
            raise RuntimeError("Memory Service is not configured for this Worker")
        result = self._memory_service.search(self._memory_principal(), query, limit)
        self.ensure_active()
        return result

    def remember_fact_from_user_request(
        self,
        *,
        fact_key: str,
        text: str,
        source: dict[str, Any],
        memory_type: str = "semantic",
    ) -> dict[str, Any]:
        """Persist a fact only when the trusted handler identified an explicit user request.

        Do not call this method for LLM recommendations. Those must go through
        propose_memory_fact and remain pending until a real user confirmation.
        """
        self.ensure_active()
        if self._memory_service is None:
            raise RuntimeError("Memory Service is not configured for this Worker")
        result = self._memory_service.upsert_fact(
            self._memory_principal(),
            fact_key,
            text,
            source,
            write_intent="explicit_user_request",
            user_confirmed=False,
            memory_type=memory_type,
        )
        self.ensure_active()
        return result

    def propose_memory_fact(
        self,
        *,
        fact_key: str,
        text: str,
        source: dict[str, Any],
        memory_type: str = "semantic",
    ) -> dict[str, Any]:
        """Evaluate an LLM/runtime candidate without treating it as user consent."""
        self.ensure_active()
        if self._memory_service is None:
            raise RuntimeError("Memory Service is not configured for this Worker")
        try:
            result = self._memory_service.upsert_fact(
                self._memory_principal(),
                fact_key,
                text,
                source,
                write_intent="runtime_recommendation",
                user_confirmed=False,
                memory_type=memory_type,
            )
        except MemoryConfirmationRequired as exc:
            return exc.response()
        self.ensure_active()
        return result

    def begin_tool_call(
        self,
        *,
        tool_call_id: str,
        tool_name: str,
        idempotency_key: str,
        side_effect_class: SideEffectClass,
        idempotency_supported: bool,
        request: dict[str, Any],
    ) -> dict[str, Any]:
        self.ensure_active()
        if self._tool_ledger is None:
            raise RuntimeError("Tool Execution Ledger is not configured for this Worker")
        return self._tool_ledger.begin_call(
            self._task_id,
            self._worker_id,
            self._fencing_token,
            tool_call_id=tool_call_id,
            tool_name=tool_name,
            idempotency_key=idempotency_key,
            side_effect_class=side_effect_class,
            idempotency_supported=idempotency_supported,
            request_fingerprint=fingerprint_request(request),
        )

    def complete_tool_call(
        self,
        *,
        tool_call_id: str,
        outcome: ToolOutcome,
        result: dict[str, Any] | None = None,
        error: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        self.ensure_active()
        if self._tool_ledger is None:
            raise RuntimeError("Tool Execution Ledger is not configured for this Worker")
        return self._tool_ledger.complete_call(
            self._task_id,
            self._worker_id,
            self._fencing_token,
            tool_call_id=tool_call_id,
            outcome=outcome,
            result=result,
            error=error,
        )

    def list_unknown_tool_calls(self) -> list[dict[str, Any]]:
        self.ensure_active()
        if self._tool_ledger is None:
            raise RuntimeError("Tool Execution Ledger is not configured for this Worker")
        return self._tool_ledger.list_unknown_calls(
            self._task_id, self._worker_id, self._fencing_token
        )

    def reconcile_tool_call(
        self,
        *,
        tool_call_id: str,
        outcome: str,
        result: dict[str, Any] | None = None,
        error: dict[str, Any] | None = None,
        resolution_source: str = "external_reconciliation",
    ) -> dict[str, Any]:
        self.ensure_active()
        if self._tool_ledger is None:
            raise RuntimeError("Tool Execution Ledger is not configured for this Worker")
        return self._tool_ledger.reconcile_call(
            self._task_id,
            self._worker_id,
            self._fencing_token,
            tool_call_id=tool_call_id,
            outcome=outcome,
            result=result,
            error=error,
            resolution_source=resolution_source,
        )


class WorkerLoop:
    """Single-task-at-a-time polling loop with lease heartbeat and handler dispatch."""

    def __init__(
        self,
        worker: WorkerService,
        handlers: TaskHandlerRegistry,
        worker_id: str,
        *,
        heartbeat_interval: float = 10.0,
        tool_ledger: ToolExecutionLedger | None = None,
        memory_service: MemoryService | None = None,
        retry_policy: RetryPolicy | None = None,
        recovery_backoff_seconds: float = 0.0,
        workspace_manager: WorkspaceManager | None = None,
    ):
        if not worker_id or len(worker_id) > 128:
            raise ValueError("worker_id must contain 1 to 128 characters")
        if heartbeat_interval <= 0 or heartbeat_interval >= worker.lease_seconds:
            raise ValueError("heartbeat_interval must be positive and shorter than the Worker lease")
        self._worker = worker
        self._handlers = handlers
        self._worker_id = worker_id
        self._heartbeat_interval = heartbeat_interval
        self._tool_ledger = tool_ledger
        self._memory_service = memory_service
        self._retry_policy = retry_policy or RetryPolicy()
        self._recovery_backoff_seconds = recovery_backoff_seconds
        self._workspace_manager = workspace_manager or WorkspaceManager()
        self._logger = logging.getLogger("agenthub.runtime.worker")

    def _heartbeat_loop(
        self,
        task_id: UUID,
        fencing_token: int,
        stop: threading.Event,
        cancel_requested: threading.Event,
        lease_lost: threading.Event,
    ) -> None:
        while not stop.wait(self._heartbeat_interval):
            try:
                lease = self._worker.heartbeat(task_id, self._worker_id, fencing_token)
                if lease.get("cancel_requested_at") is not None:
                    cancel_requested.set()
            except Exception:
                # Fail closed: the handler context will stop issuing new Runtime
                # mutations/connector calls when it next checks ensure_active().
                lease_lost.set()
                self._logger.warning("worker heartbeat failed; task lease is considered lost")
                return

    def _stop_heartbeat(
        self,
        stop: threading.Event,
        thread: threading.Thread,
        lease_lost: threading.Event,
    ) -> None:
        stop.set()
        thread.join(timeout=6.0)
        if thread.is_alive():
            lease_lost.set()

    def _acknowledge_cancel(
        self,
        task_id: UUID,
        fencing_token: int,
    ) -> dict[str, Any]:
        result = self._worker.acknowledge_cancellation(
            task_id,
            self._worker_id,
            fencing_token,
        )
        return {"status": "cancelled", "task": result}

    def _fail(
        self,
        task_id: UUID,
        fencing_token: int,
        code: str,
        error_type: str | None = None,
    ) -> dict[str, Any]:
        error: dict[str, Any] = {"code": code}
        if error_type:
            error["error_type"] = error_type[:128]
        result = self._worker.fail(
            task_id,
            self._worker_id,
            fencing_token,
            error,
        )
        return {"status": "failed", "task": result, "error": error}

    def run_once(self) -> dict[str, Any]:
        try:
            self._worker.reclaim_expired(
                backoff_base_seconds=self._recovery_backoff_seconds
            )
        except Exception:
            self._logger.warning("expired-lease reclamation failed", exc_info=True)
        task = self._worker.claim_next(self._worker_id)
        if task is None:
            return {"status": "idle"}

        task_id = UUID(task["id"])
        fencing_token = int(task["fencing_token"])
        handler = self._handlers.get(task["task_type"])
        if handler is None:
            try:
                return self._fail(
                    task_id,
                    fencing_token,
                    "UNSUPPORTED_TASK_TYPE",
                )
            except CancellationRequested:
                try:
                    return self._acknowledge_cancel(task_id, fencing_token)
                except (LeaseLost, ValueError):
                    return {"status": "lease_lost", "task_id": str(task_id)}
            except LeaseLost:
                return {"status": "lease_lost", "task_id": str(task_id)}

        stop_heartbeat = threading.Event()
        cancel_requested = threading.Event()
        lease_lost = threading.Event()
        heartbeat = threading.Thread(
            target=self._heartbeat_loop,
            args=(
                task_id,
                fencing_token,
                stop_heartbeat,
                cancel_requested,
                lease_lost,
            ),
            name=f"agenthub-heartbeat-{task_id}",
            daemon=True,
        )
        resume_checkpoint = None
        if int(task.get("attempt", 1)) > 1:
            try:
                resume_checkpoint = self._worker.get_latest_checkpoint(
                    task_id, self._worker_id, fencing_token
                )
            except LeaseLost:
                return {"status": "lease_lost", "task_id": str(task_id)}
        try:
            workspace = self._workspace_manager.create(
                task_id, int(task.get("attempt", 1))
            )
        except Exception:
            self._logger.warning("task workspace creation failed", exc_info=True)
            try:
                return self._fail(task_id, fencing_token, "WORKSPACE_UNAVAILABLE")
            except (CancellationRequested, LeaseLost):
                return {"status": "lease_lost", "task_id": str(task_id)}
        context = WorkerExecutionContext(
            self._worker,
            self._worker_id,
            task,
            cancel_requested,
            lease_lost,
            self._tool_ledger,
            self._memory_service,
            resume_checkpoint=resume_checkpoint,
            workspace=workspace,
        )
        heartbeat.start()

        handler_error: Exception | None = None
        result: dict[str, Any] | None = None
        try:
            result = handler(task, context)
            if not isinstance(result, dict):
                raise TypeError("task handler must return a JSON object")
            context.ensure_active()
        except Exception as exc:
            handler_error = exc
        finally:
            self._stop_heartbeat(stop_heartbeat, heartbeat, lease_lost)
            # Always remove the attempt workspace, whatever the outcome
            # (success, failure, cancellation, retry, lease loss), so files
            # never leak into the next task on this Worker.
            workspace.cleanup()

        if lease_lost.is_set():
            return {"status": "lease_lost", "task_id": str(task_id)}

        if cancel_requested.is_set() or isinstance(handler_error, TaskCancellationRequested):
            try:
                return self._acknowledge_cancel(task_id, fencing_token)
            except (LeaseLost, ValueError):
                return {"status": "lease_lost", "task_id": str(task_id)}

        if isinstance(handler_error, WorkerLeaseLost):
            return {"status": "lease_lost", "task_id": str(task_id)}

        if isinstance(handler_error, RetryableTaskError):
            delay = self._retry_policy.delay_for_attempt(int(task.get("attempt", 1)))
            try:
                updated = self._worker.schedule_retry(
                    task_id,
                    self._worker_id,
                    fencing_token,
                    delay_seconds=delay,
                    error={
                        "code": handler_error.code,
                        "error_type": type(handler_error).__name__,
                    },
                )
            except CancellationRequested:
                try:
                    return self._acknowledge_cancel(task_id, fencing_token)
                except (LeaseLost, ValueError):
                    return {"status": "lease_lost", "task_id": str(task_id)}
            except LeaseLost:
                return {"status": "lease_lost", "task_id": str(task_id)}
            if updated["state"] == TaskStatus.FAILED.value:
                return {
                    "status": "failed",
                    "task": updated,
                    "error": updated.get("error"),
                }
            return {
                "status": "retry_scheduled",
                "task": updated,
                "delay_seconds": delay,
            }

        if handler_error is not None:
            try:
                return self._fail(
                    task_id,
                    fencing_token,
                    "TASK_HANDLER_FAILED",
                    type(handler_error).__name__,
                )
            except CancellationRequested:
                try:
                    return self._acknowledge_cancel(task_id, fencing_token)
                except (LeaseLost, ValueError):
                    return {"status": "lease_lost", "task_id": str(task_id)}
            except LeaseLost:
                return {"status": "lease_lost", "task_id": str(task_id)}

        try:
            finished = self._worker.succeed(task_id, self._worker_id, fencing_token, result)
            return {"status": "succeeded", "task": finished}
        except CancellationRequested:
            try:
                return self._acknowledge_cancel(task_id, fencing_token)
            except (LeaseLost, ValueError):
                return {"status": "lease_lost", "task_id": str(task_id)}
        except LeaseLost:
            return {"status": "lease_lost", "task_id": str(task_id)}

    def run_forever(
        self,
        stop_event: threading.Event,
        *,
        idle_poll_interval: float = 1.0,
    ) -> None:
        if idle_poll_interval <= 0:
            raise ValueError("idle_poll_interval must be positive")
        while not stop_event.is_set():
            outcome = self.run_once()
            if outcome["status"] == "idle":
                stop_event.wait(idle_poll_interval)
