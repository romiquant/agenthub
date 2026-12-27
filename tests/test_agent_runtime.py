"""End-to-end multi-agent execution tests (offline fake LLM)."""

import json
import threading
from datetime import datetime, timedelta, timezone
from uuid import UUID

import httpx
import pytest

from app.agent.llm import FakeLLMProvider, LLMError, OpenAICompatibleProvider
from app.agent.runtime import AgentRuntime
from app.agent.skills import register_agent_skills
from app.auth import Principal
from app.connectors.base import ToolDefinition, ToolPermission, ToolSideEffect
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

PRINCIPAL = Principal(tenant_id="agent-tenant", user_id="agent-user")


class FakeGitHub:
    def __init__(self):
        self.calls = []

    def invoke(self, arguments, context):
        self.calls.append((type(arguments).__name__, arguments.model_dump()))
        if isinstance(arguments, GitHubFileArguments):
            return {
                "repository": arguments.repository,
                "path": arguments.path,
                "sha": "abc123",
                "size": 42,
                "content": "# AgentHub\n\nAn extensible agent platform.\n",
            }
        return {
            "full_name": arguments.repository,
            "description": "Agent platform",
            "default_branch": "main",
            "private": False,
            "html_url": f"https://github.com/{arguments.repository}",
        }


class FakeMemory:
    def search(self, principal, query, limit):
        return {"results": [{"memory": "User prefers Python", "user_id": "scope"}]}


def make_stack(llm=None, knowledge=None):
    repository = InMemoryTaskRepository()
    tasks = TaskService(repository)
    worker = WorkerService(repository, lease_seconds=30)
    ledger = InMemoryToolExecutionLedger(repository)
    github = FakeGitHub()
    registry = ConnectorRegistry()
    registry.register_tool(
        ToolDefinition(
            name="github.get_repository",
            connector="github",
            description="repo",
            arguments_model=GitHubArguments,
            permission=ToolPermission.READ,
            side_effect=ToolSideEffect.READ_ONLY,
        ),
        github,
    )
    registry.register_tool(
        ToolDefinition(
            name="github.get_file",
            connector="github",
            description="file",
            arguments_model=GitHubFileArguments,
            permission=ToolPermission.READ,
            side_effect=ToolSideEffect.READ_ONLY,
        ),
        github,
    )
    runtime = AgentRuntime(
        llm=llm or FakeLLMProvider(),
        router=ToolRouter(registry),
        allowed_tools={"github.get_repository", "github.get_file"},
        allowed_permissions={ToolPermission.READ},
        knowledge_service=knowledge,
    )
    handlers = TaskHandlerRegistry()
    register_agent_skills(handlers, runtime)
    return repository, tasks, worker, ledger, github, handlers


def test_code_analysis_end_to_end_offline():
    repository, tasks, worker, ledger, github, handlers = make_stack()
    task = tasks.submit(
        PRINCIPAL,
        "code_analysis",
        {
            "goal": "Analyze the repository structure",
            "repository": "romiquant/agenthub",
            "paths": ["README.md"],
        },
    )
    loop = WorkerLoop(
        worker, handlers, "worker-a", heartbeat_interval=0.05, tool_ledger=ledger
    )
    outcome = loop.run_once()

    assert outcome["status"] == "succeeded"
    result = outcome["task"]["result"]
    assert result["skill"] == "code_analysis"
    assert result["review"]["approved"] is True
    assert len(result["tool_calls"]) == 2
    assert result["evidence"]
    assert "romiquant/agenthub" in result["summary"]
    assert len(github.calls) == 2
    checkpoints = repository.checkpoints[UUID(task["id"])]
    stages = [item["payload"]["stage"] for item in checkpoints]
    assert stages[0] == "planned"
    assert "tool_observed" in stages
    assert stages[-1] == "reviewed"


def test_agent_resume_after_worker_disappears_without_repeating_tools():
    repository, tasks, worker, ledger, github, handlers = make_stack()
    task = tasks.submit(
        PRINCIPAL,
        "code_analysis",
        {
            "goal": "Analyze",
            "repository": "romiquant/agenthub",
            "paths": ["README.md", "pyproject.toml"],
        },
    )
    # Attempt 1: claim and run only until first checkpoint by simulating a
    # crash after the first tool observation is persisted.
    claimed = worker.claim_next("worker-a")
    context = WorkerExecutionContext(
        worker, "worker-a", claimed, threading.Event(), threading.Event(), ledger, None
    )
    # Manually persist plan + first observation as attempt 1 would.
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
                "arguments": {"repository": "romiquant/agenthub", "path": "pyproject.toml"},
            },
        ],
        "success_criteria": [],
    }
    router_result = ToolRouter(_registry_with(github)).execute(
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
    row["lease_expires_at"] = (datetime.now(timezone.utc) - timedelta(seconds=1)).isoformat()

    loop = WorkerLoop(
        worker, handlers, "worker-b", heartbeat_interval=0.05, tool_ledger=ledger
    )
    outcome = loop.run_once()

    assert outcome["status"] == "succeeded"
    result = outcome["task"]["result"]
    assert result["resumed"] is True
    assert result["attempt"] == 2
    # repo metadata once (attempt 1) + two files (attempt 2); never repeated.
    assert len(github.calls) == 3
    assert result["review"]["approved"] is True


def _registry_with(github):
    registry = ConnectorRegistry()
    registry.register_tool(
        ToolDefinition(
            name="github.get_repository",
            connector="github",
            description="repo",
            arguments_model=GitHubArguments,
            permission=ToolPermission.READ,
            side_effect=ToolSideEffect.READ_ONLY,
        ),
        github,
    )
    registry.register_tool(
        ToolDefinition(
            name="github.get_file",
            connector="github",
            description="file",
            arguments_model=GitHubFileArguments,
            permission=ToolPermission.READ,
            side_effect=ToolSideEffect.READ_ONLY,
        ),
        github,
    )
    return registry


class RevisingLLM:
    """Planner/executor delegate to fake; reviewer rejects once."""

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


def test_reviewer_rejection_triggers_revision_round():
    _, tasks, worker, ledger, _, handlers = make_stack(llm=RevisingLLM())
    tasks.submit(
        PRINCIPAL,
        "code_analysis",
        {"goal": "Analyze", "repository": "romiquant/agenthub", "paths": []},
    )
    loop = WorkerLoop(
        worker, handlers, "worker-a", heartbeat_interval=0.05, tool_ledger=ledger
    )
    outcome = loop.run_once()
    assert outcome["status"] == "succeeded"
    assert "Revised after reviewer feedback" in outcome["task"]["result"]["summary"]


class BrokenLLM:
    name = "broken"

    def complete_json(self, *, system, user):
        return {"unexpected": True}


def test_invalid_structured_output_is_retryable():
    repository, tasks, worker, ledger, _, handlers = make_stack(llm=BrokenLLM())
    tasks.submit(
        PRINCIPAL,
        "code_analysis",
        {"goal": "Analyze", "repository": "romiquant/agenthub", "paths": []},
    )
    loop = WorkerLoop(
        worker, handlers, "worker-a", heartbeat_interval=0.05, tool_ledger=ledger
    )
    outcome = loop.run_once()
    assert outcome["status"] == "retry_scheduled"
    assert outcome["task"]["error"]["code"] == "LLM_STRUCTURED_OUTPUT_INVALID"


class EvilPlanLLM:
    name = "evil"

    def complete_json(self, *, system, user):
        return {
            "goal": "x",
            "steps": [
                {
                    "id": "s1",
                    "title": "delete everything",
                    "tool_name": "github.delete_repository",
                    "arguments": {},
                }
            ],
            "success_criteria": [],
        }


def test_plan_with_disallowed_tool_is_rejected():
    _, tasks, worker, ledger, github, handlers = make_stack(llm=EvilPlanLLM())
    tasks.submit(
        PRINCIPAL,
        "code_analysis",
        {"goal": "Analyze", "repository": "romiquant/agenthub", "paths": []},
    )
    loop = WorkerLoop(
        worker, handlers, "worker-a", heartbeat_interval=0.05, tool_ledger=ledger
    )
    outcome = loop.run_once()
    # Skill allow-list denial is a declaration violation, not a transient
    # failure: the task fails instead of retrying into the same denial.
    assert outcome["status"] == "failed"
    assert github.calls == []


def test_openai_compatible_provider_parses_json_and_maps_errors():
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert body["response_format"] == {"type": "json_object"}
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"message": {"content": json.dumps({"approved": True, "issues": []})}}
                ]
            },
        )

    provider = OpenAICompatibleProvider(
        api_key="test-key",
        model="test-model",
        transport=httpx.MockTransport(handler),
    )
    assert provider.complete_json(system="s", user="u") == {
        "approved": True,
        "issues": [],
    }

    def failing(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, json={"error": "down"})

    provider = OpenAICompatibleProvider(
        api_key="test-key",
        model="test-model",
        transport=httpx.MockTransport(failing),
    )
    with pytest.raises(LLMError) as excinfo:
        provider.complete_json(system="s", user="u")
    assert excinfo.value.retryable is True
    assert "test-key" not in str(excinfo.value)


def test_memory_context_loaded_through_policy_gate():
    repository, tasks, worker, ledger, _, handlers = make_stack()
    tasks.submit(
        PRINCIPAL,
        "code_analysis",
        {"goal": "Analyze", "repository": "romiquant/agenthub", "paths": []},
    )
    # Memory service is injected via WorkerLoop; context.search_memories
    # enforces tenant scope from the claimed task.
    from app.memory.service import MemoryService

    class Provider:
        def search(self, query, *, scope, top_k):
            return {
                "results": [
                    {"memory": "Prefers Python", "user_id": scope, "id": "m1"}
                ]
            }

    loop = WorkerLoop(
        worker,
        handlers,
        "worker-a",
        heartbeat_interval=0.05,
        tool_ledger=ledger,
        memory_service=MemoryService(Provider()),
    )
    outcome = loop.run_once()
    assert outcome["status"] == "succeeded"
    assert outcome["task"]["result"]["memory_context_count"] == 1
