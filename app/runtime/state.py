from enum import StrEnum


class TaskStatus(StrEnum):
    PENDING = "PENDING"
    RUNNING = "RUNNING"
    WAITING_APPROVAL = "WAITING_APPROVAL"
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


TERMINAL_STATES = frozenset({TaskStatus.SUCCEEDED, TaskStatus.CANCELLED})

_ALLOWED_TRANSITIONS = {
    TaskStatus.PENDING: frozenset({TaskStatus.RUNNING, TaskStatus.CANCELLED}),
    TaskStatus.RUNNING: frozenset(
        {
            TaskStatus.PENDING,
            TaskStatus.WAITING_APPROVAL,
            TaskStatus.SUCCEEDED,
            TaskStatus.FAILED,
            TaskStatus.CANCELLED,
        }
    ),
    TaskStatus.WAITING_APPROVAL: frozenset({TaskStatus.PENDING, TaskStatus.CANCELLED}),
    TaskStatus.FAILED: frozenset({TaskStatus.PENDING}),
    TaskStatus.SUCCEEDED: frozenset(),
    TaskStatus.CANCELLED: frozenset(),
}


class IllegalTaskTransition(Exception):
    """Raised when a task state change is not part of the lifecycle."""


class TaskStateMachine:
    @staticmethod
    def can_transition(current: TaskStatus | str, target: TaskStatus | str) -> bool:
        try:
            current_state = TaskStatus(current)
            target_state = TaskStatus(target)
        except ValueError:
            return False
        return target_state in _ALLOWED_TRANSITIONS[current_state]

    @classmethod
    def assert_transition(cls, current: TaskStatus | str, target: TaskStatus | str) -> None:
        if not cls.can_transition(current, target):
            raise IllegalTaskTransition(f"Illegal task transition: {current} -> {target}")

    @staticmethod
    def is_terminal(state: TaskStatus | str) -> bool:
        try:
            return TaskStatus(state) in TERMINAL_STATES
        except ValueError:
            return False
