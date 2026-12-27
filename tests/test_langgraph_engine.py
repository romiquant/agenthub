"""Optional LangGraph engine tests (offline fake LLM).

Skipped entirely when the optional ``agent-langgraph`` extra is not
installed; the native engine remains the default and fully tested.
"""

import sys
import threading
from datetime import datetime, timedelta, timezone
from uuid import UUID

import pytest

pytest.importorskip("langgraph")

from app.agent.factory import create_agent_runtime
from app.agent.langgraph_engine import LangGraphAgentRuntime
from app.agent.llm import FakeLLMProvider
from app.agent.runtime import AgentRuntime
from app.agent.skills import register_agent_skills
from app.auth import Principal
from app.config import Settings
from app.connectors.base import ToolDefinition, ToolPermission, ToolSideEffect
from app.connectors.factory import ConnectorRuntime
from app.connectors.github import GitHubArguments, GitHubFileArguments
from app.connectors.registry import ConnectorRegistry
from app.connectors.router import ToolRouter
from app.runtime.repository import InMemoryTaskRepository
from app.runtime.runner import (
    TaskHandlerRegistry,
    WorkerExecutionContext,
    WorkerLoop,
)
from app.runtime.service import TaskService
from app.runtime.tool_ledger import InMemoryToolExecutionLedger
from app.runtime.worker import WorkerService

PRINCIPAL = Principal(tenant_id="lg-tenant", user_id="lg-user")


class FakeGitHub:
    def __init__(self):
        self.calls = []

    def invoke(self, arguments, context):
        self.calls.append(type(arguments).__name__)
        if isinstance(arguments, GitHubFileArguments):
            return {
                "repository": arguments.repository,
                "path": arguments.path,
                "sha": "abc123",
                "size": 42,
                "content": "# AgentHub\n",
            }
        return {
            "full_name": arguments.repository,
            "description": "Agent platform",
            "default_branch": "main",
            "private": False,
            "html_url": f"https://github.com/{arguments.repository}",
        }


class RevisingLLM:
    name = "revising"

    def __init__(self):
        self.fake = FakeLLMProvider()
        self.reviews = 0

    def complete_json(self, *, system, user):
        if "ROLE: REVIEWER" in system:
            self.reviews += 1
            if self.reviews == 1:
                return {"approved": False, "issues": ["Summary needs more detail"]}
            return {"approved": True, "issues": []}
        return self.fake.complete_json(system=system, user=user)


def _registry(github):
    registry = ConnectorRegistry()
    for name, model in (
        ("github.get_repository", GitHubArguments),
        ("github.get_file", GitHubFileArguments),
    ):
        registry.register_tool(
            ToolDefinition(
                name=name,
                connector="github",
                description=name,
                arguments_model=model,
                permission=ToolPermission.READ,
                side_effect=ToolSideEffect.READ_ONLY,
            ),
            github,
        )
    return registry


def make_stack(runtime_cls=LangGraphAgentRuntime, llm=None):
    repository = InMemoryTaskRepository()
    tasks = TaskService(repository)
    worker = WorkerService(repository, lease_seconds=30)
    ledger = InMemoryToolExecutionLedger(repository)
    github = FakeGitHub()
    runtime = runtime_cls(
        llm=llm or FakeLLMProvider(),
        router=ToolRouter(_registry(github)),
        allowed_tools={"github.get_repository", "github.get_file"},
        allowed_permissions={ToolPermission.READ},
    )
    handlers = TaskHandlerRegistry()
    register_agent_skills(handlers, runtime)
    loop = WorkerLoop(
        worker, handlers, "worker-a", heartbeat_interval=0.05, tool_ledger=ledger
    )
    return repository, tasks, worker, ledger, github, handlers, loop


def submit(tasks, paths=("README.md",)):
    return tasks.submit(
        PRINCIPAL,
        "code_analysis",
        {
            "goal": "Analyze the repository structure",
            "repository": "romiquant/agenthub",
            "paths": list(paths),
        },
    )


def test_langgraph_end_to_end_offline():
    repository, tasks, _, _, github, _, loop = make_stack()
    task = submit(tasks)
    outcome = loop.run_once()

    assert outcome["status"] == "succeeded"
    result = outcome["task"]["result"]
    assert result["engine"] == "langgraph"
    assert result["review"]["approved"] is True
    assert len(result["tool_calls"]) == 2
    assert result["context_usage"]["total_used_tokens"] >= 0
    assert len(github.calls) == 2
    stages = [
        item["payload"]["stage"]
        for item in repository.checkpoints[UUID(task["id"])]
    ]
    assert stages[0] == "todos_updated"
    assert "tool_observed" in stages
    assert stages[-1] == "reviewed"


def test_langgraph_reviewer_rejection_triggers_revision():
    _, tasks, _, _, _, _, loop = make_stack(llm=RevisingLLM())
    submit(tasks, paths=())
    outcome = loop.run_once()
    assert outcome["status"] == "succeeded"
    assert "Revised after reviewer feedback" in outcome["task"]["result"]["summary"]


def test_langgraph_resume_without_repeating_tools():
    repository, tasks, worker, ledger, github, handlers, _ = make_stack()
    task = submit(tasks, paths=("README.md", "pyproject.toml"))
    claimed = worker.claim_next("worker-a")
    context = WorkerExecutionContext(
        worker, "worker-a", claimed, threading.Event(), threading.Event(), ledger, None
    )
    plan = {
        "goal": "Analyze",
        "steps": [
            {
                "id": "repo-metadata",
                "title": "repo",
                "tool_name": "github.get_repository",
                "arguments": {"repository": "romiquant/agenthub"},
            },
            {
                "id": "file-0",
                "title": "readme",
                "tool_name": "github.get_file",
                "arguments": {"repository": "romiquant/agenthub", "path": "README.md"},
            },
            {
                "id": "file-1",
                "title": "pyproject",
                "tool_name": "github.get_file",
                "arguments": {
                    "repository": "romiquant/agenthub",
                    "path": "pyproject.toml",
                },
            },
        ],
        "success_criteria": [],
    }
    router_result = ToolRouter(_registry(github)).execute(
        tool_name="github.get_repository",
        arguments={"repository": "romiquant/agenthub"},
        tool_call_id=f"{task['id']}:repo-metadata",
        idempotency_key=f"{task['id']}:repo-metadata",
        allowed_tools={"github.get_repository", "github.get_file"},
        allowed_permissions={ToolPermission.READ},
        worker_context=context,
    )
    context.save_checkpoint(
        {
            "stage": "tool_observed",
            "plan": plan,
            "observations": [
                {
                    "step_id": "repo-metadata",
                    "tool_name": "github.get_repository",
                    "arguments": {"repository": "romiquant/agenthub"},
                    "result": router_result,
                }
            ],
            "tool_calls": [
                {
                    "tool_call_id": f"{task['id']}:repo-metadata",
                    "tool_name": "github.get_repository",
                    "step_id": "repo-metadata",
                }
            ],
            "knowledge": {"citations": [], "snippets": [], "refused": False},
        },
        checkpoint_type="agent_state",
    )
    row = repository._rows[(PRINCIPAL.tenant_id, PRINCIPAL.user_id, UUID(task["id"]))]
    row["lease_expires_at"] = (
        datetime.now(timezone.utc) - timedelta(seconds=1)
    ).isoformat()

    loop = WorkerLoop(
        worker, handlers, "worker-b", heartbeat_interval=0.05, tool_ledger=ledger
    )
    outcome = loop.run_once()

    assert outcome["status"] == "succeeded"
    result = outcome["task"]["result"]
    assert result["engine"] == "langgraph"
    assert result["resumed"] is True
    assert result["attempt"] == 2
    # repo metadata once (attempt 1) + two files (attempt 2); never repeated.
    assert len(github.calls) == 3


def test_native_and_langgraph_engines_agree():
    results = {}
    for name, cls in (("native", AgentRuntime), ("langgraph", LangGraphAgentRuntime)):
        _, tasks, _, _, _, _, loop = make_stack(runtime_cls=cls)
        submit(tasks)
        outcome = loop.run_once()
        assert outcome["status"] == "succeeded"
        results[name] = outcome["task"]["result"]
    assert results["native"]["engine"] == "native"
    assert results["langgraph"]["engine"] == "langgraph"
    for key in ("summary", "findings", "citations", "review"):
        assert results["native"][key] == results["langgraph"][key]
    assert [c["tool_name"] for c in results["native"]["tool_calls"]] == [
        c["tool_name"] for c in results["langgraph"]["tool_calls"]
    ]
    assert (
        results["native"]["context_usage"]["total_used_tokens"]
        == results["langgraph"]["context_usage"]["total_used_tokens"]
    )


def _connector_runtime():
    return ConnectorRuntime(registry=_registry(FakeGitHub()), connectors=[])


def test_factory_engine_selection():
    native = create_agent_runtime(Settings(agent_engine="native"), _connector_runtime())
    assert type(native) is AgentRuntime
    graph = create_agent_runtime(
        Settings(agent_engine="langgraph"), _connector_runtime()
    )
    assert isinstance(graph, LangGraphAgentRuntime)


def test_factory_missing_langgraph_dependency_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "app.agent.langgraph_engine", None)
    with pytest.raises(ValueError, match="agent-langgraph"):
        create_agent_runtime(
            Settings(agent_engine="langgraph"), _connector_runtime()
        )
