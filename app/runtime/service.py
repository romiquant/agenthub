from uuid import UUID
from typing import Any

from app.auth import Principal
from app.runtime.repository import TaskNotFound, TaskRepository


class TaskService:
    def __init__(self, repository: TaskRepository):
        self._repository = repository

    @staticmethod
    def _public_task(task: dict[str, Any]) -> dict[str, Any]:
        # Worker lease ownership and fencing tokens are internal coordination data.
        return {
            key: value
            for key, value in task.items()
            if key not in {
                "tenant_id",
                "user_id",
                "lease_owner",
                "lease_expires_at",
                "fencing_token",
            }
        }

    def submit(
        self,
        principal: Principal,
        task_type: str,
        task_input: dict[str, Any],
        *,
        max_attempts: int = 3,
    ) -> dict[str, Any]:
        return self._public_task(
            self._repository.create_task(
                principal, task_type, task_input, max_attempts=max_attempts
            )
        )

    def get(self, principal: Principal, task_id: UUID) -> dict[str, Any]:
        task = self._repository.get_task(principal, task_id)
        if task is None:
            raise TaskNotFound
        return self._public_task(task)

    def cancel(self, principal: Principal, task_id: UUID) -> dict[str, Any]:
        return self._public_task(self._repository.cancel_task(principal, task_id))
