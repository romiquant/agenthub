import os
import stat
from uuid import uuid4

import pytest

from app.auth import Principal
from app.runtime.repository import InMemoryTaskRepository
from app.runtime.runner import TaskHandlerRegistry, WorkerLoop
from app.runtime.service import TaskService
from app.runtime.worker import WorkerService
from app.runtime.workspace import WorkspaceError, WorkspaceManager


def create_loop(tmp_path, handler):
    repository = InMemoryTaskRepository()
    tasks = TaskService(repository)
    principal = Principal(tenant_id="ws-tenant", user_id="ws-user")
    worker = WorkerService(repository, lease_seconds=30)
    handlers = TaskHandlerRegistry()
    handlers.register("skill_execution", handler)
    loop = WorkerLoop(
        worker,
        handlers,
        "runner-ws",
        heartbeat_interval=0.05,
        workspace_manager=WorkspaceManager(tmp_path / "workspaces"),
    )
    return tasks, principal, loop


def test_task_b_cannot_see_task_a_files_and_workspace_is_removed(tmp_path):
    seen = {}

    def handler(task, context):
        workspace = context.workspace
        seen[task["input"]["name"]] = workspace.path
        existing = sorted(p.name for p in workspace.path.iterdir())
        (workspace.path / "secret.txt").write_text(task["input"]["name"])
        return {"existing": existing}

    tasks, principal, loop = create_loop(tmp_path, handler)
    tasks.submit(principal, "skill_execution", {"name": "A"})
    outcome_a = loop.run_once()
    tasks.submit(principal, "skill_execution", {"name": "B"})
    outcome_b = loop.run_once()

    assert outcome_a["status"] == "succeeded"
    assert outcome_b["status"] == "succeeded"
    # B started with an empty workspace: A's file was never visible.
    assert outcome_b["task"]["result"]["existing"] == []
    assert seen["A"] != seen["B"]
    # Both directories were removed after their tasks ended.
    assert not seen["A"].exists()
    assert not seen["B"].exists()


def test_workspace_cleaned_up_when_handler_raises(tmp_path):
    captured = {}

    def handler(_task, context):
        captured["path"] = context.workspace.path
        (context.workspace.path / "partial.txt").write_text("partial")
        raise RuntimeError("boom")

    tasks, principal, loop = create_loop(tmp_path, handler)
    tasks.submit(principal, "skill_execution", {})
    outcome = loop.run_once()

    assert outcome["status"] == "failed"
    assert not captured["path"].exists()


def test_workspace_permissions_and_attempt_directories(tmp_path):
    manager = WorkspaceManager(tmp_path / "workspaces")
    task_id = uuid4()
    first = manager.create(task_id, 1)
    second = manager.create(task_id, 2)
    try:
        assert first.path != second.path
        assert str(task_id) in first.path.name
        assert "attempt-1" in first.path.name
        assert "attempt-2" in second.path.name
        if os.name == "posix":
            mode = stat.S_IMODE(first.path.stat().st_mode)
            assert mode == 0o700
    finally:
        first.cleanup()
        second.cleanup()
    assert not first.path.exists()
    assert not second.path.exists()


def test_workspace_resolve_rejects_traversal_absolute_and_symlink_escape(tmp_path):
    manager = WorkspaceManager(tmp_path / "workspaces")
    workspace = manager.create(uuid4(), 1)
    try:
        inside = workspace.resolve("reports/out.txt")
        assert str(inside).startswith(str(workspace.path.resolve()))

        with pytest.raises(WorkspaceError):
            workspace.resolve("../escape.txt")
        with pytest.raises(WorkspaceError):
            workspace.resolve("a/../../escape.txt")
        with pytest.raises(WorkspaceError):
            workspace.resolve("/etc/passwd")

        outside = tmp_path / "outside"
        outside.mkdir()
        (outside / "secret.txt").write_text("secret")
        link = workspace.path / "link"
        try:
            link.symlink_to(outside, target_is_directory=True)
        except OSError:
            pytest.skip("symlinks not available")
        with pytest.raises(WorkspaceError):
            workspace.resolve("link/secret.txt")
    finally:
        workspace.cleanup()


def test_workspace_manager_rejects_bad_attempt(tmp_path):
    manager = WorkspaceManager(tmp_path / "workspaces")
    with pytest.raises(WorkspaceError):
        manager.create(uuid4(), 0)
