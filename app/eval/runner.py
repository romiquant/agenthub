"""Run the offline benchmark and emit JSON + Markdown reports.

All numbers come from actually executing retrieval and agent tasks against
the bundled dataset with deterministic offline providers (hash embeddings,
fake LLM, fixture GitHub connector). They measure pipeline correctness and
relative configuration quality, not production model quality.
"""

import json
import platform
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.agent.context import ContextBudget, ContextItem, HeuristicTokenEstimator, allocate
from app.agent.llm import FakeLLMProvider
from app.agent.runtime import AgentRuntime
from app.agent.skills import register_agent_skills
from app.auth import Principal
from app.connectors.base import ToolDefinition, ToolPermission, ToolSideEffect
from app.connectors.github import GitHubArguments, GitHubFileArguments
from app.connectors.registry import ConnectorRegistry
from app.connectors.router import ToolRouter
from app.rag.embeddings import HashEmbeddingProvider
from app.rag.service import KnowledgeService
from app.runtime.repository import InMemoryTaskRepository
from app.runtime.runner import TaskHandlerRegistry, WorkerLoop
from app.runtime.service import TaskService
from app.runtime.tool_ledger import InMemoryToolExecutionLedger
from app.runtime.worker import WorkerService

PRINCIPAL = Principal(tenant_id="eval-tenant", user_id="eval-user")
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET = REPO_ROOT / "evals" / "dataset.json"


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, int(round(pct / 100 * (len(ordered) - 1))))
    return ordered[index]


def _latency_stats(values_ms: list[float]) -> dict[str, float]:
    return {
        "mean_ms": round(statistics.fmean(values_ms), 3) if values_ms else 0.0,
        "p50_ms": round(_percentile(values_ms, 50), 3),
        "p95_ms": round(_percentile(values_ms, 95), 3),
    }


def build_knowledge_service(dataset: dict[str, Any]) -> KnowledgeService:
    service = KnowledgeService(embedding_provider=HashEmbeddingProvider())
    for document in dataset["documents"]:
        service.ingest(
            PRINCIPAL,
            document_id=document["id"],
            title=document["title"],
            text=document["text"],
            visibility="tenant",
        )
    return service


def evaluate_retrieval(dataset: dict[str, Any]) -> dict[str, Any]:
    service = build_knowledge_service(dataset)
    configs = {
        "vector": {"mode": "vector", "rerank": False},
        "lexical_bm25": {"mode": "lexical", "rerank": False},
        "hybrid": {"mode": "hybrid", "rerank": False},
        "hybrid_rerank": {"mode": "hybrid", "rerank": True},
    }
    results: dict[str, Any] = {}
    for name, kwargs in configs.items():
        recalls_at_1, recalls_at_3, recalls_at_5 = [], [], []
        reciprocal_ranks = []
        latencies = []
        for item in dataset["queries"]:
            relevant = set(item["relevant"])
            start = time.perf_counter()
            outcome = service.search(PRINCIPAL, item["query"], limit=5, **kwargs)
            latencies.append((time.perf_counter() - start) * 1000)
            ranked = [row["document_id"] for row in outcome["results"]]
            # Deduplicate chunks to document ranking, preserving order.
            seen: list[str] = []
            for doc_id in ranked:
                if doc_id not in seen:
                    seen.append(doc_id)
            for k, bucket in (
                (1, recalls_at_1),
                (3, recalls_at_3),
                (5, recalls_at_5),
            ):
                bucket.append(len(relevant & set(seen[:k])) / len(relevant))
            rank = next(
                (i + 1 for i, doc_id in enumerate(seen) if doc_id in relevant), None
            )
            reciprocal_ranks.append(1 / rank if rank else 0.0)
        results[name] = {
            "recall_at_1": round(statistics.fmean(recalls_at_1), 4),
            "recall_at_3": round(statistics.fmean(recalls_at_3), 4),
            "recall_at_5": round(statistics.fmean(recalls_at_5), 4),
            "mrr": round(statistics.fmean(reciprocal_ranks), 4),
            "latency": _latency_stats(latencies),
        }

    # Citation accuracy + refusal on the production configuration.
    citation_hits = citation_total = 0
    primary_hits = primary_total = 0
    for item in dataset["queries"]:
        outcome = service.answer(PRINCIPAL, item["query"], limit=3)
        relevant = set(item["relevant"])
        citations = outcome.get("citations", [])
        if citations:
            primary_total += 1
            first = str(citations[0]).strip("[]").split("#")[0]
            if first in relevant:
                primary_hits += 1
        for citation in citations:
            citation_total += 1
            doc_id = str(citation).strip("[]").split("#")[0]
            if doc_id in relevant:
                citation_hits += 1
    refusals = sum(
        1
        for query in dataset["out_of_scope_queries"]
        if service.search(PRINCIPAL, query, limit=5)["refused"]
    )
    # Primary-citation accuracy: the first cited source is a labeled
    # relevant document. Citation precision over all cited sources is
    # reported alongside it.
    results["hybrid_rerank"]["citation_accuracy"] = (
        round(primary_hits / primary_total, 4) if primary_total else 0.0
    )
    results["hybrid_rerank"]["citation_precision"] = (
        round(citation_hits / citation_total, 4) if citation_total else 0.0
    )
    results["hybrid_rerank"]["citations_evaluated"] = citation_total
    results["hybrid_rerank"]["out_of_scope_refusal_rate"] = round(
        refusals / len(dataset["out_of_scope_queries"]), 4
    )
    return results


class _FixtureGitHub:
    """Deterministic connector fixture for offline agent evaluation."""

    def invoke(self, arguments, context):
        if isinstance(arguments, GitHubFileArguments):
            return {
                "repository": arguments.repository,
                "path": arguments.path,
                "sha": "fixture",
                "size": 128,
                "content": f"# {arguments.path}\n\nFixture content for evaluation.\n",
            }
        return {
            "full_name": arguments.repository,
            "description": "Fixture repository",
            "default_branch": "main",
            "private": False,
            "html_url": f"https://github.com/{arguments.repository}",
        }


def evaluate_agent(
    dataset: dict[str, Any],
    context_budget: ContextBudget | None = None,
    engine: str = "native",
) -> dict[str, Any]:
    repository = InMemoryTaskRepository()
    tasks = TaskService(repository)
    worker = WorkerService(repository, lease_seconds=30)
    ledger = InMemoryToolExecutionLedger(repository)
    registry = ConnectorRegistry()
    github = _FixtureGitHub()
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
    if engine == "langgraph":
        from app.agent.langgraph_engine import LangGraphAgentRuntime

        runtime_cls: type[AgentRuntime] = LangGraphAgentRuntime
    elif engine == "native":
        runtime_cls = AgentRuntime
    else:
        raise ValueError(f"unknown engine: {engine}")
    runtime = runtime_cls(
        llm=FakeLLMProvider(),
        router=ToolRouter(registry),
        allowed_tools={"github.get_repository", "github.get_file"},
        allowed_permissions={ToolPermission.READ},
        knowledge_service=build_knowledge_service(dataset),
        context_budget=context_budget,
    )
    handlers = TaskHandlerRegistry()
    register_agent_skills(handlers, runtime)
    loop = WorkerLoop(
        worker, handlers, "eval-worker", heartbeat_interval=0.05, tool_ledger=ledger
    )

    successes = 0
    exact_tool_sequences = 0
    tool_precision_total = tool_recall_total = 0.0
    latencies = []
    context_tokens = []
    details = []
    for item in dataset["agent_tasks"]:
        tasks.submit(
            PRINCIPAL,
            item.get("skill", "code_analysis"),
            {
                "goal": item["goal"],
                "repository": item["repository"],
                "paths": item["paths"],
            },
        )
        start = time.perf_counter()
        outcome = loop.run_once()
        latencies.append((time.perf_counter() - start) * 1000)
        expected = item["expected_tools"]
        actual: list[str] = []
        approved = False
        if outcome["status"] == "succeeded":
            result = outcome["task"]["result"]
            actual = [call["tool_name"] for call in result["tool_calls"]]
            approved = bool(result["review"]["approved"])
            context_tokens.append(result["context_usage"]["total_used_tokens"])
            if approved and item["repository"] in result["summary"]:
                successes += 1
        if actual == expected:
            exact_tool_sequences += 1
        overlap = len(set(actual) & set(expected))
        tool_precision_total += overlap / len(set(actual)) if actual else 0.0
        tool_recall_total += overlap / len(set(expected)) if expected else 0.0
        details.append(
            {
                "skill": item.get("skill", "code_analysis"),
                "repository": item["repository"],
                "status": outcome["status"],
                "expected_tools": expected,
                "actual_tools": actual,
                "review_approved": approved,
            }
        )
    count = len(dataset["agent_tasks"])
    by_skill: dict[str, dict[str, Any]] = {}
    for item, detail in zip(dataset["agent_tasks"], details):
        bucket = by_skill.setdefault(
            detail["skill"], {"tasks": 0, "successes": 0, "exact_sequences": 0}
        )
        bucket["tasks"] += 1
        if detail["status"] == "succeeded" and detail["review_approved"]:
            bucket["successes"] += 1
        if detail["actual_tools"] == detail["expected_tools"]:
            bucket["exact_sequences"] += 1
    for bucket in by_skill.values():
        bucket["task_success_rate"] = round(bucket["successes"] / bucket["tasks"], 4)
        bucket["tool_sequence_exact_match_rate"] = round(
            bucket["exact_sequences"] / bucket["tasks"], 4
        )
    return {
        "by_skill": by_skill,
        "tasks": count,
        "task_success_rate": round(successes / count, 4),
        "tool_sequence_exact_match_rate": round(exact_tool_sequences / count, 4),
        "tool_precision": round(tool_precision_total / count, 4),
        "tool_recall": round(tool_recall_total / count, 4),
        "latency": _latency_stats(latencies),
        "avg_context_tokens": round(statistics.fmean(context_tokens), 1)
        if context_tokens
        else 0.0,
        "details": details,
    }


def evaluate_engines(dataset: dict[str, Any], repeats: int = 3) -> dict[str, Any]:
    """Native vs LangGraph orchestration on identical tasks/providers.

    Both engines share every governance step; only control flow differs,
    so success/tool/context metrics should match and any latency delta
    is framework overhead. Each engine runs the full task set
    ``repeats`` times; latency is averaged across runs to damp noise.
    Engine construction (graph compile) is measured separately and is
    not included in per-task latency.
    """
    results: dict[str, Any] = {}
    for engine in ("native", "langgraph"):
        if engine == "langgraph":
            try:
                import langgraph  # noqa: F401
            except ImportError:
                results[engine] = {
                    "available": False,
                    "reason": "optional agent-langgraph extra not installed",
                }
                continue
        runs = [evaluate_agent(dataset, engine=engine) for _ in range(repeats)]
        results[engine] = {
            "available": True,
            "engine": engine,
            "runs": repeats,
            "tasks_per_run": runs[0]["tasks"],
            "task_success_rate": round(
                statistics.fmean(r["task_success_rate"] for r in runs), 4
            ),
            "tool_sequence_exact_match_rate": round(
                statistics.fmean(
                    r["tool_sequence_exact_match_rate"] for r in runs
                ),
                4,
            ),
            "avg_context_tokens": round(
                statistics.fmean(r["avg_context_tokens"] for r in runs), 1
            ),
            "latency": {
                "mean_ms": round(
                    statistics.fmean(r["latency"]["mean_ms"] for r in runs), 3
                ),
                "p50_ms": round(
                    statistics.fmean(r["latency"]["p50_ms"] for r in runs), 3
                ),
                "p95_ms": round(
                    statistics.fmean(r["latency"]["p95_ms"] for r in runs), 3
                ),
            },
        }
    try:
        from importlib.metadata import version

        results["langgraph_version"] = version("langgraph")
    except Exception:
        results["langgraph_version"] = None
    return results


CONTEXT_BUDGET_TIERS = {
    "small": ContextBudget(
        total_tokens=768, reserved_output_tokens=128, reserved_system_tokens=128
    ),
    "medium": ContextBudget(
        total_tokens=2048, reserved_output_tokens=256, reserved_system_tokens=256
    ),
    "large": ContextBudget(),  # default 8192 window
}


def evaluate_context_budgets(dataset: dict[str, Any]) -> dict[str, Any]:
    """Ablation: what does the context budget buy, and what does it cost?

    For each tier, retrieval candidates (limit=20, hybrid+rerank) are run
    through the real allocator; context recall measures how many labeled
    relevant documents survive into the prompt. Agent tasks then run
    end-to-end under the same tier.
    """
    service = build_knowledge_service(dataset)
    estimator = HeuristicTokenEstimator()
    results: dict[str, Any] = {}
    for name, budget in CONTEXT_BUDGET_TIERS.items():
        knowledge_budget = budget.section_budget("knowledge")
        recalls, used_tokens, selected_counts, truncated = [], [], [], 0
        for item in dataset["queries"]:
            outcome = service.search(
                PRINCIPAL, item["query"], limit=budget.candidate_limit,
                mode="hybrid", rerank=True,
            )
            items = [
                ContextItem(
                    text=row["text"],
                    score=row.get("relevance") or row.get("score") or 0.0,
                    metadata={"document_id": row["document_id"]},
                )
                for row in outcome["results"]
            ]
            allocation = allocate(items, knowledge_budget, estimator)
            selected_docs = {
                entry.item.metadata["document_id"] for entry in allocation.selected
            }
            relevant = set(item["relevant"])
            recalls.append(len(relevant & selected_docs) / len(relevant))
            used_tokens.append(allocation.usage["used_tokens"])
            selected_counts.append(allocation.usage["selected"])
            truncated += allocation.usage["truncated"]
        agent = evaluate_agent(dataset, context_budget=budget)
        results[name] = {
            "total_tokens": budget.total_tokens,
            "knowledge_budget_tokens": knowledge_budget,
            "context_recall": round(statistics.fmean(recalls), 4),
            "avg_knowledge_tokens": round(statistics.fmean(used_tokens), 1),
            "avg_selected_snippets": round(statistics.fmean(selected_counts), 2),
            "truncated_snippets": truncated,
            "agent_task_success_rate": agent["task_success_rate"],
            "avg_agent_context_tokens": agent["avg_context_tokens"],
        }
    return results


def run_benchmark(dataset_path: Path = DEFAULT_DATASET) -> dict[str, Any]:
    dataset = json.loads(Path(dataset_path).read_text(encoding="utf-8"))
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "providers": "offline deterministic (hash embeddings, fake LLM, fixture GitHub)",
        },
        "dataset": {
            "documents": len(dataset["documents"]),
            "queries": len(dataset["queries"]),
            "out_of_scope_queries": len(dataset["out_of_scope_queries"]),
            "agent_tasks": len(dataset["agent_tasks"]),
        },
        "retrieval": evaluate_retrieval(dataset),
        "agent": evaluate_agent(dataset),
        "engines": evaluate_engines(dataset),
        "context_budgets": evaluate_context_budgets(dataset),
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# AgentHub Offline Benchmark Report",
        "",
        f"Generated: {report['generated_at']}",
        f"Environment: Python {report['environment']['python']}, "
        f"{report['environment']['platform']}",
        f"Providers: {report['environment']['providers']}",
        "",
        "Dataset: "
        f"{report['dataset']['documents']} documents, "
        f"{report['dataset']['queries']} labeled queries, "
        f"{report['dataset']['out_of_scope_queries']} out-of-scope queries, "
        f"{report['dataset']['agent_tasks']} agent tasks.",
        "",
        "## Retrieval",
        "",
        "| Config | Recall@1 | Recall@3 | Recall@5 | MRR | p50 ms | p95 ms |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, metrics in report["retrieval"].items():
        lines.append(
            f"| {name} | {metrics['recall_at_1']} | {metrics['recall_at_3']} | "
            f"{metrics['recall_at_5']} | {metrics['mrr']} | "
            f"{metrics['latency']['p50_ms']} | {metrics['latency']['p95_ms']} |"
        )
    hybrid = report["retrieval"]["hybrid_rerank"]
    lines += [
        "",
        f"Citation accuracy (hybrid+rerank answers): {hybrid['citation_accuracy']} "
        f"over {hybrid['citations_evaluated']} citations "
        f"(citation precision {hybrid['citation_precision']}).",
        f"Out-of-scope refusal rate: {hybrid['out_of_scope_refusal_rate']}.",
        "",
        "## Agent tasks",
        "",
        f"- Tasks: {report['agent']['tasks']}",
        f"- Task success rate: {report['agent']['task_success_rate']}",
        "- Tool sequence exact-match rate: "
        f"{report['agent']['tool_sequence_exact_match_rate']}",
        f"- Tool precision / recall: {report['agent']['tool_precision']} / "
        f"{report['agent']['tool_recall']}",
        f"- Latency p50 / p95 ms: {report['agent']['latency']['p50_ms']} / "
        f"{report['agent']['latency']['p95_ms']}",
        "",
        "Per-Skill (declared eval sets):",
        "",
        "| Skill | Tasks | Success | Tool sequence |",
        "|---|---|---|---|",
        *[
            f"| {name} | {m['tasks']} | {m['task_success_rate']} | "
            f"{m['tool_sequence_exact_match_rate']} |"
            for name, m in report["agent"].get("by_skill", {}).items()
        ],
        "",
        "## Orchestration engines (native vs LangGraph)",
        "",
        "| Engine | Success | Tool sequence | Avg context tokens | "
        "Mean ms | p50 ms | p95 ms |",
        "|---|---|---|---|---|---|---|",
    ]
    for engine in ("native", "langgraph"):
        metrics = report["engines"][engine]
        if not metrics.get("available"):
            lines.append(f"| {engine} | not installed | - | - | - | - | - |")
            continue
        lines.append(
            f"| {engine} | {metrics['task_success_rate']} | "
            f"{metrics['tool_sequence_exact_match_rate']} | "
            f"{metrics['avg_context_tokens']} | "
            f"{metrics['latency']['mean_ms']} | "
            f"{metrics['latency']['p50_ms']} | "
            f"{metrics['latency']['p95_ms']} |"
        )
    lines += [
        "",
        f"LangGraph version: {report['engines'].get('langgraph_version')}. "
        "Same dataset, same fake provider, "
        f"{report['engines']['native'].get('runs', 1)} runs per engine; "
        "graph compile time excluded from per-task latency. Both engines "
        "share all governance steps, so metric equality is expected and "
        "any latency delta is framework overhead.",
        "",
        "## Context budget ablation",
        "",
        "| Tier | Window | Knowledge budget | Context recall | "
        "Avg knowledge tokens | Avg snippets | Truncated | "
        "Agent success | Avg agent context tokens |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for name, metrics in report["context_budgets"].items():
        lines.append(
            f"| {name} | {metrics['total_tokens']} | "
            f"{metrics['knowledge_budget_tokens']} | "
            f"{metrics['context_recall']} | "
            f"{metrics['avg_knowledge_tokens']} | "
            f"{metrics['avg_selected_snippets']} | "
            f"{metrics['truncated_snippets']} | "
            f"{metrics['agent_task_success_rate']} | "
            f"{metrics['avg_agent_context_tokens']} |"
        )
    lines += [
        "",
        "## Interpretation",
        "",
        "These numbers are from actually running the bundled dataset through",
        "the real retrieval and agent pipelines with deterministic offline",
        "providers. They validate pipeline correctness, ACL/citation/refusal",
        "behavior and relative retrieval configuration quality. They do not",
        "measure production LLM or embedding model quality; rerun with real",
        "providers before quoting model-level numbers.",
        "",
    ]
    return "\n".join(lines)


def check_thresholds(report: dict[str, Any]) -> list[str]:
    failures = []
    hybrid = report["retrieval"]["hybrid_rerank"]
    vector = report["retrieval"]["vector"]
    if hybrid["recall_at_5"] < 0.85:
        failures.append(f"hybrid_rerank recall@5 {hybrid['recall_at_5']} < 0.85")
    if hybrid["recall_at_5"] < vector["recall_at_5"]:
        failures.append("hybrid_rerank recall@5 below pure vector")
    if hybrid["citation_accuracy"] < 0.7:
        failures.append(f"citation accuracy {hybrid['citation_accuracy']} < 0.7")
    if hybrid["out_of_scope_refusal_rate"] < 0.75:
        failures.append(
            f"refusal rate {hybrid['out_of_scope_refusal_rate']} < 0.75"
        )
    if report["agent"]["task_success_rate"] < 0.9:
        failures.append(
            f"agent success rate {report['agent']['task_success_rate']} < 0.9"
        )
    if report["agent"]["tool_sequence_exact_match_rate"] < 0.9:
        failures.append("tool sequence exact-match rate below 0.9")
    for name, metrics in report["agent"].get("by_skill", {}).items():
        if metrics["task_success_rate"] < 0.9:
            failures.append(f"skill {name} success rate below 0.9")
    for engine in ("native", "langgraph"):
        metrics = report.get("engines", {}).get(engine, {})
        if metrics.get("available"):
            if metrics["task_success_rate"] < 0.9:
                failures.append(f"{engine} engine success rate below 0.9")
            if metrics["tool_sequence_exact_match_rate"] < 0.9:
                failures.append(f"{engine} engine tool sequence below 0.9")
    tiers = report["context_budgets"]
    if tiers["large"]["context_recall"] < tiers["small"]["context_recall"]:
        failures.append("large context budget recall below small tier")
    if tiers["large"]["agent_task_success_rate"] < 0.9:
        failures.append("large context budget agent success below 0.9")
    for name, metrics in tiers.items():
        if metrics["avg_knowledge_tokens"] > metrics["knowledge_budget_tokens"]:
            failures.append(f"{name} tier exceeds its knowledge budget")
    return failures
