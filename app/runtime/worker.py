from uuid import UUID
from typing import Any

from app.runtime.repository import (
    WorkerRepository,
)
from app.runtime.state import TaskStatus


class WorkerService:
    """Internal Worker API; this service is not exposed as a user HTTP endpoint."""

    def __init__(self, repository: WorkerRepository, lease_seconds: int = 30):
        if not 5 <= lease_seconds <= 3600:
            raise ValueError("lease_seconds must be between 5 and 3600")
        self._repository = repository
        self._lease_seconds = lease_seconds

    @property
    def lease_seconds(self) -> int:
        return self._lease_seconds

    @staticmethod
    def _validate_worker_id(worker_id: str) -> None:
        if not worker_id or len(worker_id) > 128:
            raise ValueError("worker_id must contain 1 to 128 characters")

    def claim_next(self, worker_id: str) -> dict[str, Any] | None:
        self._validate_worker_id(worker_id)
        return self._repository.claim_next(worker_id, self._lease_seconds)

    def heartbeat(
        self,
        task_id: UUID,
        worker_id: str,
        fencing_token: int,
    ) -> dict[str, Any]:
        self._validate_worker_id(worker_id)
        return self._repository.heartbeat(
            task_id,
            worker_id,
            fencing_token,
            self._lease_seconds,
        )

    def succeed(
        self,
        task_id: UUID,
        worker_id: str,
        fencing_token: int,
        result: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        self._validate_worker_id(worker_id)
        return self._repository.finish_task(
            task_id,
            worker_id,
            fencing_token,
            TaskStatus.SUCCEEDED,
            result=result,
        )

    def fail(
        self,
        task_id: UUID,
        worker_id: str,
        fencing_token: int,
        error: dict[str, Any],
    ) -> dict[str, Any]:
        self._validate_worker_id(worker_id)
        return self._repository.finish_task(
            task_id,
            worker_id,
            fencing_token,
            TaskStatus.FAILED,
            error=error,
        )

    def acknowledge_cancellation(
        self,
        task_id: UUID,
        worker_id: str,
        fencing_token: int,
    ) -> dict[str, Any]:
        self._validate_worker_id(worker_id)
        return self._repository.finish_task(
            task_id,
            worker_id,
            fencing_token,
            TaskStatus.CANCELLED,
        )


    def save_checkpoint(
        self,
        task_id: UUID,
        worker_id: str,
        fencing_token: int,
        payload: dict[str, Any],
        *,
        checkpoint_type: str = "runtime_state",
        schema_version: int = 1,
    ) -> dict[str, Any]:
        self._validate_worker_id(worker_id)
        return self._repository.save_checkpoint(
            task_id,
            worker_id,
            fencing_token,
            checkpoint_type,
            schema_version,
            payload,
        )

    def get_latest_checkpoint(
        self,
        task_id: UUID,
        worker_id: str,
        fencing_token: int,
    ) -> dict[str, Any] | None:
        self._validate_worker_id(worker_id)
        return self._repository.get_latest_checkpoint(
            task_id,
            worker_id,
            fencing_token,
        )

    def reclaim_expired(self, *, backoff_base_seconds: float = 0.0) -> list[dict[str, Any]]:
        return self._repository.reclaim_expired_leases(
            backoff_base_seconds=backoff_base_seconds
        )

    def schedule_retry(
        self,
        task_id: UUID,
        worker_id: str,
        fencing_token: int,
        *,
        delay_seconds: float,
        error: dict[str, Any],
    ) -> dict[str, Any]:
        self._validate_worker_id(worker_id)
        return self._repository.schedule_retry(
            task_id,
            worker_id,
            fencing_token,
            delay_seconds=delay_seconds,
            error=error,
        )

