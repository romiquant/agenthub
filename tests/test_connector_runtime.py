import base64
from uuid import uuid4

import httpx
import pytest

from app.connectors.base import (
    ConnectorExecutionContext,
    ConnectorExecutionError,
    ToolInputInvalid,
    ToolPermission,
    ToolPermissionDenied,
    ToolReconciliationRequired,
)
from app.connectors.github import GitHubConnector, GitHubFileArguments, GitHubArguments
from app.connectors.registry import ConnectorRegistry
from app.connectors.router import ToolRouter


def context():
    return ConnectorExecutionContext(
        task_id=uuid4(),
        tenant_id="tenant-a",
        user_id="alice",
        attempt=1,
        worker_id="worker-a",
        fencing_token=1,
    )


def test_github_repository_tool_uses_fixed_host_allowlist_and_optional_token():
    seen = []

    def handler(request):
        seen.append(request)
        assert str(request.url).startswith("https://api.github.com/")
        assert request.headers["Authorization"] == "Bearer test-token"
        return httpx.Response(
            200,
            json={
                "full_name": "romiquant/agenthub",
                "description": "Agent platform",
                "default_branch": "main",
                "private": False,
                "html_url": "https://github.com/romiquant/agenthub",
                "token": "this-must-not-be-returned",
                "authorization": "Bearer this-must-not-be-returned",
                "owner": {"login": "romiquant"},
            },
        )

    transport = httpx.MockTransport(handler)
    connector = GitHubConnector(
        allowed_repositories={"romiquant/agenthub"},
        token="test-token",
        transport=transport,
    )
    try:
        result = connector.invoke(
            GitHubArguments(repository="romiquant/agenthub"),
            context(),
        )
        assert result == {
            "full_name": "romiquant/agenthub",
            "description": "Agent platform",
            "default_branch": "main",
            "private": False,
            "html_url": "https://github.com/romiquant/agenthub",
        }
        assert "token" not in result
        assert "authorization" not in result
        assert "this-must-not-be-returned" not in str(result)
        assert len(seen) == 1
        assert seen[0].url.path == "/repos/romiquant/agenthub"
    finally:
        connector.close()


def test_github_connector_rejects_repository_outside_server_allowlist_before_http():
    called = []

    connector = GitHubConnector(
        allowed_repositories={"romiquant/agenthub"},
        transport=httpx.MockTransport(lambda request: called.append(request)),
    )
    try:
        with pytest.raises(ConnectorExecutionError) as exc:
            connector.invoke(GitHubArguments(repository="octocat/hello-world"), context())
        assert exc.value.code == "REPOSITORY_NOT_ALLOWLISTED"
        assert called == []
    finally:
        connector.close()


def test_github_file_tool_decodes_text_and_rejects_path_traversal():
    raw = b"def consume(message):\n    return message.value\n"
    encoded = base64.b64encode(raw).decode()

    def handler(request):
        assert request.url.path == "/repos/romiquant/agenthub/contents/app/worker.py"
        return httpx.Response(
            200,
            json={
                "type": "file",
                "encoding": "base64",
                "content": encoded,
                "sha": "abc123",
                "size": len(raw),
            },
        )

    connector = GitHubConnector(
        allowed_repositories={"romiquant/agenthub"},
        transport=httpx.MockTransport(handler),
    )
    try:
        result = connector.invoke(
            GitHubFileArguments(repository="romiquant/agenthub", path="app/worker.py"),
            context(),
        )
        assert result["content"] == raw.decode()
        assert result["sha"] == "abc123"
        with pytest.raises(ConnectorExecutionError) as exc:
            connector.invoke(
                GitHubFileArguments(repository="romiquant/agenthub", path="../secret.txt"),
                context(),
            )
        assert exc.value.code == "INVALID_REPOSITORY_PATH"
    finally:
        connector.close()


def test_github_connector_classifies_timeout_as_unknown_and_http_404_as_failed():
    def timeout_handler(_request):
        raise httpx.ReadTimeout("simulated timeout")

    timeout_connector = GitHubConnector(
        allowed_repositories={"romiquant/agenthub"},
        transport=httpx.MockTransport(timeout_handler),
    )
    try:
        with pytest.raises(ConnectorExecutionError) as timeout:
            timeout_connector.invoke(
                GitHubArguments(repository="romiquant/agenthub"),
                context(),
            )
        assert timeout.value.outcome.value == "UNKNOWN"
    finally:
        timeout_connector.close()

    missing_connector = GitHubConnector(
        allowed_repositories={"romiquant/agenthub"},
        transport=httpx.MockTransport(lambda _request: httpx.Response(404, json={"message": "Not Found"})),
    )
    try:
        with pytest.raises(ConnectorExecutionError) as missing:
            missing_connector.invoke(
                GitHubArguments(repository="romiquant/agenthub"),
                context(),
            )
        assert missing.value.code == "GITHUB_HTTP_404"
        assert missing.value.outcome.value == "FAILED"
    finally:
        missing_connector.close()


class FakeWorkerExecutionContext:
    def __init__(self, decision="EXECUTE"):
        self.task = {"tenant_id": "tenant-a", "user_id": "alice"}
        self.task_id = uuid4()
        self.attempt = 1
        self.worker_id = "worker-a"
        self.fencing_token = 7
        self.decision = decision
        self.calls = []
        self.cached = {"full_name": "romiquant/agenthub", "default_branch": "main"}

    def begin_tool_call(self, **kwargs):
        self.calls.append(("begin", kwargs))
        return {
            "decision": self.decision,
            "record": {
                "status": "SUCCEEDED" if self.decision == "CACHED_RESULT" else "STARTED",
                "result": self.cached if self.decision == "CACHED_RESULT" else None,
            },
        }

    def complete_tool_call(self, **kwargs):
        self.calls.append(("complete", kwargs))


def test_tool_router_validates_capability_and_dispatches_through_ledger():
    requested = []

    def handler(request):
        requested.append(request)
        return httpx.Response(
            200,
            json={
                "full_name": "romiquant/agenthub",
                "description": None,
                "default_branch": "main",
                "private": False,
                "html_url": "https://github.com/romiquant/agenthub",
            },
        )

    registry = ConnectorRegistry()
    connector = GitHubConnector(
        allowed_repositories={"romiquant/agenthub"},
        transport=httpx.MockTransport(handler),
    )
    connector.register(registry)
    router = ToolRouter(registry)
    worker_context = FakeWorkerExecutionContext()
    try:
        result = router.execute(
            tool_name="github.get_repository",
            arguments={"repository": "romiquant/agenthub"},
            tool_call_id="graph:node-1:call-0",
            idempotency_key="task-123:node-1:call-0",
            allowed_tools={"github.get_repository"},
            allowed_permissions={ToolPermission.READ},
            worker_context=worker_context,
        )
        assert result["default_branch"] == "main"
        assert len(requested) == 1
        assert [call[0] for call in worker_context.calls] == ["begin", "complete"]
        assert worker_context.calls[1][1]["outcome"] == "SUCCEEDED"

        with pytest.raises(ToolPermissionDenied):
            router.execute(
                tool_name="github.get_repository",
                arguments={"repository": "romiquant/agenthub"},
                tool_call_id="not-allowed",
                idempotency_key="not-allowed",
                allowed_tools=set(),
                allowed_permissions={ToolPermission.READ},
                worker_context=worker_context,
            )
        assert len(requested) == 1

        with pytest.raises(ToolInputInvalid):
            router.execute(
                tool_name="github.get_file",
                arguments={"repository": "romiquant/agenthub"},
                tool_call_id="invalid-input",
                idempotency_key="invalid-input",
                allowed_tools={"github.get_file"},
                allowed_permissions={ToolPermission.READ},
                worker_context=worker_context,
            )
        assert len(requested) == 1
    finally:
        connector.close()


def test_tool_router_returns_cached_result_without_connector_call():
    requests = []
    connector = GitHubConnector(
        allowed_repositories={"romiquant/agenthub"},
        transport=httpx.MockTransport(lambda request: requests.append(request)),
    )
    registry = ConnectorRegistry()
    connector.register(registry)
    router = ToolRouter(registry)
    worker_context = FakeWorkerExecutionContext(decision="CACHED_RESULT")
    try:
        result = router.execute(
            tool_name="github.get_repository",
            arguments={"repository": "romiquant/agenthub"},
            tool_call_id="cached-call",
            idempotency_key="cached-key",
            allowed_tools={"github.get_repository"},
            allowed_permissions={ToolPermission.READ},
            worker_context=worker_context,
        )
        assert result == worker_context.cached
        assert requests == []
        assert [call[0] for call in worker_context.calls] == ["begin"]
    finally:
        connector.close()


def test_tool_router_blocks_connector_dispatch_when_ledger_requires_reconciliation():
    requests = []
    connector = GitHubConnector(
        allowed_repositories={"romiquant/agenthub"},
        transport=httpx.MockTransport(lambda request: requests.append(request)),
    )
    registry = ConnectorRegistry()
    connector.register(registry)
    router = ToolRouter(registry)
    worker_context = FakeWorkerExecutionContext(decision="RECONCILIATION_REQUIRED")
    try:
        with pytest.raises(ToolReconciliationRequired):
            router.execute(
                tool_name="github.get_repository",
                arguments={"repository": "romiquant/agenthub"},
                tool_call_id="uncertain-call",
                idempotency_key="uncertain-key",
                allowed_tools={"github.get_repository"},
                allowed_permissions={ToolPermission.READ},
                worker_context=worker_context,
            )
        assert requests == []
        assert [call[0] for call in worker_context.calls] == ["begin"]
    finally:
        connector.close()



def test_tool_router_requires_both_tool_name_and_permission_grants():
    requests = []
    connector = GitHubConnector(
        allowed_repositories={"romiquant/agenthub"},
        transport=httpx.MockTransport(lambda request: requests.append(request)),
    )
    registry = ConnectorRegistry()
    connector.register(registry)
    router = ToolRouter(registry)
    worker_context = FakeWorkerExecutionContext()
    try:
        with pytest.raises(ToolPermissionDenied):
            router.execute(
                tool_name="github.get_repository",
                arguments={"repository": "romiquant/agenthub"},
                tool_call_id="permission-denied",
                idempotency_key="permission-denied",
                allowed_tools={"github.get_repository"},
                allowed_permissions=set(),
                worker_context=worker_context,
            )
        assert requests == []
        assert worker_context.calls == []
    finally:
        connector.close()
