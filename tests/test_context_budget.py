"""Token context budget: estimator, allocator policy, runtime integration."""

import pytest

from app.agent.context import (
    ContextBudget,
    ContextItem,
    HeuristicTokenEstimator,
    allocate,
    truncate_to_tokens,
)
from app.agent.llm import FakeLLMProvider
from app.agent.runtime import AgentRuntime
from app.auth import Principal
from app.connectors.base import ToolDefinition, ToolPermission, ToolSideEffect
from app.connectors.github import GitHubArguments, GitHubFileArguments
from app.connectors.registry import ConnectorRegistry
from app.connectors.router import ToolRouter
from app.agent.skills import register_agent_skills
from app.runtime.repository import InMemoryTaskRepository
from app.runtime.runner import TaskHandlerRegistry, WorkerLoop
from app.runtime.service import TaskService
from app.runtime.tool_ledger import InMemoryToolExecutionLedger
from app.runtime.worker import WorkerService

EST = HeuristicTokenEstimator()
PRINCIPAL = Principal(tenant_id="ctx-tenant", user_id="ctx-user")


def test_estimator_distinguishes_cjk_and_ascii():
    assert EST.estimate("") == 0
    assert EST.estimate("上下文预算分配") == 7  # ~1 token per CJK char
    assert EST.estimate("a" * 40) == 10  # ~4 ASCII chars per token
    mixed = EST.estimate("预算 budget 分配")
    assert 4 < mixed < 12
    # Deterministic.
    assert EST.estimate("上下文预算分配") == EST.estimate("上下文预算分配")


def test_truncate_to_tokens_respects_budget_and_marks():
    text = "上下文" * 100
    out = truncate_to_tokens(text, 50, EST)
    assert EST.estimate(out) <= 50
    assert out.endswith("…[truncated]")
    assert truncate_to_tokens("short", 50, EST) == "short"
    assert truncate_to_tokens(text, 0, EST) == ""


def test_budget_validation():
    budget = ContextBudget()
    assert budget.available_tokens == 8192 - 2048
    assert budget.section_budget("knowledge") == int(6144 * 0.55)
    with pytest.raises(ValueError):
        ContextBudget(total_tokens=0)
    with pytest.raises(ValueError):
        ContextBudget(total_tokens=100, reserved_output_tokens=60,
                      reserved_system_tokens=40)
    with pytest.raises(ValueError):
        ContextBudget(memory_ratio=0.6, knowledge_ratio=0.6)
    with pytest.raises(ValueError):
        ContextBudget(candidate_limit=0)
    with pytest.raises(ValueError):
        budget.section_budget("nope")


def test_allocate_relevance_order_and_dedup():
    items = [
        ContextItem(text="low relevance", score=0.1),
        ContextItem(text="High   Relevance", score=0.9),
        ContextItem(text="high relevance", score=0.8),  # duplicate normalized
        ContextItem(text="mid relevance", score=0.5),
    ]
    result = allocate(items, 10_000, EST)
    assert [entry.text for entry in result.selected] == [
        "High   Relevance",
        "mid relevance",
        "low relevance",
    ]
    assert result.usage["dropped_duplicates"] == 1
    assert result.usage["selected"] == 3
    assert result.usage["used_tokens"] <= 10_000


def test_allocate_truncates_when_meaningful_room_remains():
    items = [
        ContextItem(text="a" * 400, score=1.0),  # 100 tokens
        ContextItem(text="b" * 400, score=0.9),
        ContextItem(text="c" * 40, score=0.8),
    ]
    result = allocate(items, 180, EST)  # 80 remain: >= min truncate room
    assert len(result.selected) == 2
    assert result.selected[1].truncated is True
    assert result.selected[1].text.endswith("…[truncated]")
    assert result.usage["used_tokens"] <= 180
    assert result.usage["truncated"] == 1
    assert result.usage["dropped_over_budget"] == 1


def test_allocate_skips_oversized_when_room_too_small():
    items = [
        ContextItem(text="a" * 400, score=1.0),   # 100 tokens, fits 120
        ContextItem(text="b" * 400, score=0.9),   # 100 > remaining 20: skip
        ContextItem(text="tiny", score=0.8),       # 1 token: still fits
    ]
    result = allocate(items, 120, EST)
    assert [entry.text for entry in result.selected] == ["a" * 400, "tiny"]
    assert result.usage["dropped_over_budget"] == 1
    assert result.usage["truncated"] == 0


def test_allocate_zero_and_tiny_budget():
    items = [ContextItem(text="hello world", score=1.0)]
    zero = allocate(items, 0, EST)
    assert zero.selected == []
    assert zero.usage["used_tokens"] == 0
    assert zero.usage["dropped_over_budget"] == 1
    tiny = allocate(items, 2, EST)
    assert tiny.selected == []  # remaining < min_truncate_tokens: skip


class _FakeGitHub:
    def invoke(self, arguments, context):
        if isinstance(arguments, GitHubFileArguments):
            return {
                "repository": arguments.repository,
                "path": arguments.path,
                "sha": "abc",
                "size": 9999,
                "content": "x" * 8000,
            }
        return {
            "full_name": arguments.repository,
            "description": "Agent platform",
            "default_branch": "main",
            "private": False,
            "html_url": f"https://github.com/{arguments.repository}",
        }


class _FakeKnowledge:
    """Returns many candidates; allocator, not top-5, must choose."""

    def __init__(self):
        self.limits = []

    def search(self, principal, query, limit):
        self.limits.append(limit)
        return {
            "refused": False,
            "results": [
                {
                    "citation": f"[doc-{i}]",
                    "text": f"knowledge chunk {i} " + "内容" * 100,
                    "relevance": 1.0 - i * 0.01,
                }
                for i in range(20)
            ],
        }


def _make_stack(budget):
    repository = InMemoryTaskRepository()
    tasks = TaskService(repository)
    worker = WorkerService(repository, lease_seconds=30)
    ledger = InMemoryToolExecutionLedger(repository)
    registry = ConnectorRegistry()
    github = _FakeGitHub()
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
    knowledge = _FakeKnowledge()
    runtime = AgentRuntime(
        llm=FakeLLMProvider(),
        router=ToolRouter(registry),
        allowed_tools={"github.get_repository", "github.get_file"},
        allowed_permissions={ToolPermission.READ},
        knowledge_service=knowledge,
        context_budget=budget,
    )
    handlers = TaskHandlerRegistry()
    register_agent_skills(handlers, runtime)
    loop = WorkerLoop(
        worker, handlers, "ctx-worker", heartbeat_interval=0.05, tool_ledger=ledger
    )
    return repository, tasks, loop, knowledge


def test_runtime_allocates_by_budget_not_top5():
    # Knowledge section: available 1000 * 0.55 = 550 tokens; each chunk is
    # ~205 tokens, so exactly 2 whole + 1 truncated should be selected.
    budget = ContextBudget(
        total_tokens=1200,
        reserved_output_tokens=100,
        reserved_system_tokens=100,
    )
    repository, tasks, loop, knowledge = _make_stack(budget)
    task = tasks.submit(
        PRINCIPAL,
        "code_analysis",
        {
            "goal": "Analyze the repository",
            "repository": "romiquant/agenthub",
            "paths": ["README.md"],
        },
    )
    outcome = loop.run_once()
    assert outcome["status"] == "succeeded"
    result = outcome["task"]["result"]
    usage = result["context_usage"]
    assert knowledge.limits == [20]  # over-fetch candidates, then allocate
    assert usage["knowledge"]["candidates"] == 20
    assert usage["knowledge"]["used_tokens"] <= usage["knowledge"]["budget_tokens"]
    assert usage["knowledge"]["selected"] == 3
    assert usage["knowledge"]["truncated"] == 1
    assert len(result["citations"]) == 3
    # Observations were budgeted too (8000-char file content cannot fit
    # the 200-token observations section whole).
    assert usage["observations"]["used_tokens"] <= usage["observations"][
        "budget_tokens"
    ]
    assert usage["total_used_tokens"] == (
        usage["memory"]["used_tokens"]
        + usage["knowledge"]["used_tokens"]
        + usage["observations"]["used_tokens"]
    )
    # Checkpoint carries allocation + full observations for resume.
    from uuid import UUID

    checkpoints = repository.checkpoints[UUID(task["id"])]
    payload = checkpoints[-1]["payload"]
    assert payload["context_usage"]["knowledge"]["selected"] == 3
    assert payload["memory_context"] == []
    full = payload["observations"]
    file_obs = [o for o in full if o["tool_name"] == "github.get_file"][0]
    assert len(file_obs["result"]["content"]) == 8000  # not truncated in checkpoint
