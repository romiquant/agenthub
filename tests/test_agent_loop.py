"""Single-loop orchestration tests: rerouting, denial, no-progress.

Scripted LLMs drive exact decision sequences so the loop semantics
(todo revision after tool errors, denied-tool rerouting, deterministic
termination) are verified independently of the fake provider's rules.
"""

from app.agent.runtime import AgentRuntime
from app.agent.skills import register_agent_skills
from app.auth import Principal
from app.connectors.base import (
    ConnectorExecutionError,
    ToolDefinition,
    ToolOutcome,
    ToolPermission,
    ToolSideEffect,
)
from app.connectors.github import GitHubArguments, GitHubFileArguments
from app.connectors.registry import ConnectorRegistry
from app.connectors.router import ToolRouter
from app.runtime.repository import InMemoryTaskRepository
from app.runtime.runner import TaskHandlerRegistry, WorkerLoop
from app.runtime.service import TaskService
from app.runtime.tool_ledger import InMemoryToolExecutionLedger
from app.runtime.worker import WorkerService

PRINCIPAL = Principal(tenant_id="loop-tenant", user_id="loop-user")
REPO_ARGS = {"repository": "romiquant/agenthub"}


class FakeGitHub:
    def __init__(self):
        self.calls = []

    def invoke(self, arguments, context):
        self.calls.append(type(arguments).__name__)
        return {
            "full_name": arguments.repository,
            "description": "Agent platform",
            "default_branch": "main",
            "private": False,
            "html_url": f"https://github.com/{arguments.repository}",
        }


class NotFoundTool:
    def invoke(self, arguments, context):
        raise ConnectorExecutionError("NOT_FOUND", ToolOutcome.FAILED)


class ScriptedLLM:
    """Returns queued agent decisions; verifier always approves."""

    name = "scripted"

    def __init__(self, decisions):
        self.decisions = list(decisions)

    def complete_json(self, *, system, user):
        if "ROLE: REVIEWER" in system:
            return {"approved": True, "issues": []}
        assert self.decisions, "script exhausted"
        return self.decisions.pop(0)


def make_loop(decisions):
    repository = InMemoryTaskRepository()
    tasks = TaskService(repository)
    worker = WorkerService(repository, lease_seconds=30)
    ledger = InMemoryToolExecutionLedger(repository)
    github = FakeGitHub()
    registry = ConnectorRegistry()
    for name, model, handler in (
        ("github.get_repository", GitHubArguments, github),
        ("github.get_file", GitHubFileArguments, github),
        ("missing.lookup", GitHubArguments, NotFoundTool()),
    ):
        registry.register_tool(
            ToolDefinition(
                name=name,
                connector="test",
                description=name,
                arguments_model=model,
                permission=ToolPermission.READ,
                side_effect=ToolSideEffect.READ_ONLY,
            ),
            handler,
        )
    runtime = AgentRuntime(
        llm=ScriptedLLM(decisions),
        router=ToolRouter(registry),
        allowed_tools={
            "github.get_repository",
            "github.get_file",
            "missing.lookup",
        },
        allowed_permissions={ToolPermission.READ},
    )
    handlers = TaskHandlerRegistry()
    register_agent_skills(handlers, runtime)
    loop = WorkerLoop(
        worker, handlers, "worker-a", heartbeat_interval=0.05, tool_ledger=ledger
    )
    return tasks, loop, github


def run(decisions):
    tasks, loop, github = make_loop(decisions)
    tasks.submit(PRINCIPAL, "agent_execution", {"goal": "Analyze the repo"})
    return loop.run_once(), github


def final(summary="Done"):
    return {
        "action": "final",
        "final_answer": {
            "summary": summary,
            "findings": [],
            "evidence": [{"tool": "github.get_repository", "ref": None}],
        },
    }


def repo_todo(status="pending"):
    return {
        "id": "repo",
        "title": "Read repository metadata",
        "status": status,
        "tool_name": "github.get_repository",
        "arguments": REPO_ARGS,
    }


def test_plan_invalidation_reroutes_via_todo_revision():
    outcome, github = run(
        [
            {
                "action": "update_todos",
                "todos": [
                    {
                        "id": "lookup",
                        "title": "Look up missing thing",
                        "status": "pending",
                        "tool_name": "missing.lookup",
                        "arguments": REPO_ARGS,
                    },
                    repo_todo(),
                ],
            },
            {
                "action": "tool_call",
                "todo_id": "lookup",
                "tool_name": "missing.lookup",
                "arguments": REPO_ARGS,
            },
            # Tool errored: revise the plan, drop the dead path.
            {
                "action": "update_todos",
                "todos": [
                    {
                        "id": "lookup",
                        "title": "Look up missing thing",
                        "status": "dropped",
                        "tool_name": "missing.lookup",
                        "arguments": REPO_ARGS,
                    },
                    repo_todo(),
                ],
            },
            {
                "action": "tool_call",
                "todo_id": "repo",
                "tool_name": "github.get_repository",
                "arguments": REPO_ARGS,
            },
            final(),
        ]
    )
    assert outcome["status"] == "succeeded"
    result = outcome["task"]["result"]
    assert result["plan_version"] == 2
    assert result["todos"][0]["status"] == "dropped"
    assert result["todos"][1]["status"] == "done"
    assert github.calls == ["GitHubArguments"]


def test_denied_tool_reroutes_and_never_executes():
    outcome, github = run(
        [
            {
                "action": "tool_call",
                "todo_id": "evil",
                "tool_name": "github.delete_repository",
                "arguments": REPO_ARGS,
            },
            {"action": "update_todos", "todos": [repo_todo()]},
            {
                "action": "tool_call",
                "todo_id": "repo",
                "tool_name": "github.get_repository",
                "arguments": REPO_ARGS,
            },
            final(),
        ]
    )
    assert outcome["status"] == "succeeded"
    result = outcome["task"]["result"]
    assert len(result["denied_tool_calls"]) == 1
    assert result["denied_tool_calls"][0]["tool_name"] == "github.delete_repository"
    assert github.calls == ["GitHubArguments"]


def test_three_denials_fail_closed():
    evil = {
        "action": "tool_call",
        "todo_id": "evil",
        "tool_name": "github.delete_repository",
        "arguments": REPO_ARGS,
    }
    outcome, github = run([evil, evil, evil])
    assert outcome["status"] == "failed"
    assert github.calls == []


def test_no_progress_terminates_deterministically():
    same = {"action": "update_todos", "todos": [repo_todo()]}
    outcome, github = run([same, same, same, same])
    assert outcome["status"] == "retry_scheduled"
    assert outcome["task"]["error"]["code"] == "AGENT_NO_PROGRESS"
    assert github.calls == []


def test_off_plan_tool_call_allowed():
    outcome, github = run(
        [
            {
                "action": "update_todos",
                "todos": [
                    {
                        "id": "answer",
                        "title": "Answer",
                        "status": "pending",
                        "tool_name": None,
                        "arguments": {},
                    }
                ],
            },
            # No todo_id: exploration outside the current plan.
            {
                "action": "tool_call",
                "tool_name": "github.get_repository",
                "arguments": REPO_ARGS,
            },
            final(),
        ]
    )
    assert outcome["status"] == "succeeded"
    result = outcome["task"]["result"]
    assert result["tool_calls"][0]["tool_call_id"].endswith(":turn-2")
    assert github.calls == ["GitHubArguments"]
