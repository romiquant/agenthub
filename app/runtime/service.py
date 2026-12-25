from uuid import UUID
from typing import Any

from app.auth import Principal
from app.runtime.repository import TaskNotFound, TaskRepository


class TaskService:
    def __init__(self, repository: TaskRepository):
        self._repository = repository

    def submit(
        self,
        principal: Principal,
        task_type: str,
        task_input: dict[str, Any],
    ) -> dict[str, Any]:
        return self._repository.create_task(principal, task_type, task_input)

    def get(self, principal: Principal, task_id: UUID) -> dict[str, Any]:
        task = self._repository.get_task(principal, task_id)
        if task is None:
            raise TaskNotFound
        return task

    def cancel(self, principal: Principal, task_id: UUID) -> dict[str, Any]:
        return self._repository.cancel_task(principal, task_id)
