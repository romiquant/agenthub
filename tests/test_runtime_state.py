import pytest

from app.runtime.state import (
    IllegalTaskTransition,
    TaskStateMachine,
    TaskStatus,
)


@pytest.mark.parametrize(
    ("current", "target"),
    [
        (TaskStatus.PENDING, TaskStatus.RUNNING),
        (TaskStatus.PENDING, TaskStatus.CANCELLED),
        (TaskStatus.RUNNING, TaskStatus.WAITING_APPROVAL),
        (TaskStatus.RUNNING, TaskStatus.SUCCEEDED),
        (TaskStatus.RUNNING, TaskStatus.FAILED),
        (TaskStatus.RUNNING, TaskStatus.CANCELLED),
        (TaskStatus.WAITING_APPROVAL, TaskStatus.PENDING),
        (TaskStatus.WAITING_APPROVAL, TaskStatus.CANCELLED),
        (TaskStatus.FAILED, TaskStatus.PENDING),
    ],
)
def test_allowed_task_transitions(current, target):
    assert TaskStateMachine.can_transition(current, target)
    TaskStateMachine.assert_transition(current, target)


@pytest.mark.parametrize(
    ("current", "target"),
    [
        (TaskStatus.PENDING, TaskStatus.SUCCEEDED),
        (TaskStatus.SUCCEEDED, TaskStatus.PENDING),
        (TaskStatus.CANCELLED, TaskStatus.RUNNING),
        (TaskStatus.WAITING_APPROVAL, TaskStatus.SUCCEEDED),
    ],
)
def test_illegal_task_transitions_are_rejected(current, target):
    assert not TaskStateMachine.can_transition(current, target)
    with pytest.raises(IllegalTaskTransition):
        TaskStateMachine.assert_transition(current, target)


def test_only_succeeded_and_cancelled_are_terminal():
    assert TaskStateMachine.is_terminal(TaskStatus.SUCCEEDED)
    assert TaskStateMachine.is_terminal(TaskStatus.CANCELLED)
    assert not TaskStateMachine.is_terminal(TaskStatus.FAILED)
    assert not TaskStateMachine.is_terminal(TaskStatus.PENDING)
