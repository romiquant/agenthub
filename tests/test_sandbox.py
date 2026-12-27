import shutil
from pathlib import Path

import pytest

from app.auth import Principal
from app.config import Settings
from app.connectors.base import ConnectorExecutionContext, ToolPermission
from app.connectors.code_execution import CodeExecutionArguments, CodeExecutionConnector
from app.connectors.factory import create_connector_runtime
from app.runtime.repository import InMemoryTaskRepository
from app.runtime.runner import TaskHandlerRegistry, WorkerLoop
from app.runtime.sandbox import (
    GVisorSandboxExecutor,
    SandboxLimits,
    SandboxUnavailable,
)
from app.runtime.service import TaskService
from app.runtime.worker import WorkerService
from app.runtime.workspace import WorkspaceManager

requires_runsc = pytest.mark.skipif(
    shutil.which("runsc") is None, reason="gVisor (runsc) not available"
)


def make_executor(**limit_overrides):
    limits = SandboxLimits(timeout_seconds=3, output_bytes=2000, **limit_overrides)
    return GVisorSandboxExecutor(limits=limits, ignore_cgroups=True)


@requires_runsc
def test_sandbox_cannot_see_host_filesystem_or_secrets(tmp_path, monkeypatch):
    monkeypatch.setenv("HOST_SECRET_FOR_TEST", "must-not-leak")
    result = make_executor().execute_python(
        "import os\n"
        "print(sorted(os.listdir('/')))\n"
        "print(os.path.exists('/etc/passwd'))\n"
        "print(os.environ.get('HOST_SECRET_FOR_TEST'))\n"
        "print(os.path.expanduser('~'))\n",
        tmp_path,
    )
    assert result.exit_code == 0
    assert "home" not in result.stdout
    assert "False" in result.stdout
    assert "must-not-leak" not in result.stdout
    assert "None" in result.stdout


@requires_runsc
def test_sandbox_has_no_network(tmp_path):
    result = make_executor().execute_python(
        "import socket\n"
        "s = socket.socket()\n"
        "s.settimeout(2)\n"
        "try:\n"
        "    s.connect(('1.1.1.1', 53))\n"
        "    print('connected')\n"
        "except OSError:\n"
        "    print('blocked')\n",
        tmp_path,
    )
    assert result.exit_code == 0
    assert "blocked" in result.stdout
    assert "connected" not in result.stdout


@requires_runsc
def test_sandbox_timeout_kills_process(tmp_path):
    result = make_executor().execute_python("import time; time.sleep(30)", tmp_path)
    assert result.timed_out is True
    assert result.exit_code is None
    assert result.duration_ms < 10_000


@requires_runsc
def test_sandbox_output_is_truncated(tmp_path):
    result = make_executor().execute_python("print('x' * 100000)", tmp_path)
    assert result.output_truncated is True
    assert len(result.stdout.encode()) <= 2000


@requires_runsc
def test_sandbox_workspace_read_write(tmp_path):
    executor = make_executor()
    result = executor.execute_python(
        "open('/workspace/artifact.txt', 'w').write('from sandbox')", tmp_path
    )
    assert result.exit_code == 0
    assert (tmp_path / "artifact.txt").read_text() == "from sandbox"


def test_sandbox_fails_closed_without_gvisor(tmp_path):
    executor = GVisorSandboxExecutor(runsc_path="runsc-does-not-exist-xyz")
    assert executor.available is False
    with pytest.raises(SandboxUnavailable):
        executor.execute_python("print('must not run bare')", tmp_path)


@requires_runsc
def test_code_tool_is_write_permission_and_not_in_readonly_allowlist():
    runtime = create_connector_runtime(Settings())
    definitions = {d.name: d for d in runtime.registry.list_tools()}
    assert definitions["code.execute_python"].permission == ToolPermission.WRITE

    from app.agent.factory import create_agent_runtime

    agent = create_agent_runtime(Settings(), runtime)
    assert "code.execute_python" not in agent._allowed_tools
    assert ToolPermission.WRITE not in agent._allowed_permissions

    granted = create_agent_runtime(
        Settings(agent_allow_code_execution=True), runtime
    )
    assert "code.execute_python" in granted._allowed_tools
    assert ToolPermission.WRITE in granted._allowed_permissions


@requires_runsc
def test_sandbox_artifacts_cleaned_with_task_workspace(tmp_path):
    repository = InMemoryTaskRepository()
    tasks = TaskService(repository)
    principal = Principal(tenant_id="sb-tenant", user_id="sb-user")
    worker = WorkerService(repository, lease_seconds=30)
    connector = CodeExecutionConnector(make_executor())
    captured = {}

    def handler(task, context):
        captured["workspace"] = context.workspace.path
        execution_context = ConnectorExecutionContext(
            task_id=context.task_id,
            tenant_id="sb-tenant",
            user_id="sb-user",
            attempt=context.attempt,
            worker_id=context.worker_id,
            fencing_token=context.fencing_token,
            workspace_path=context.workspace.path,
        )
        result = connector.invoke(
            CodeExecutionArguments(
                code="open('/workspace/artifact.txt','w').write('x')"
            ),
            execution_context,
        )
        assert (context.workspace.path / "artifact.txt").exists()
        return result

    handlers = TaskHandlerRegistry()
    handlers.register("skill_execution", handler)
    loop = WorkerLoop(
        worker,
        handlers,
        "runner-sb",
        heartbeat_interval=0.05,
        workspace_manager=WorkspaceManager(tmp_path / "workspaces"),
    )
    tasks.submit(principal, "skill_execution", {})
    outcome = loop.run_once()

    assert outcome["status"] == "succeeded"
    assert not captured["workspace"].exists()
    assert not Path(captured["workspace"], "artifact.txt").exists()
