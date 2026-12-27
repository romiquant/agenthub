"""Optional LangGraph orchestration engine.

This engine replaces only the control flow of the native runtime with a
LangGraph ``StateGraph`` (Planner -> Executor -> Reviewer, with a bounded
revision edge). Every governance-relevant step is inherited from
:class:`~app.agent.runtime.AgentRuntime`: structured-output validation,
tool allow-list, Connector Router + Tool Execution Ledger dispatch with
deterministic tool-call IDs and UNKNOWN protection, the memory policy
gate, RAG context loading and the token context budget.

Checkpoint ownership is deliberately single-sourced: the graph is compiled
**without** a LangGraph checkpointer, and graph state lives only for the
duration of one attempt. The task system's ``agent_state`` checkpoints
(written by the shared step methods after planning, every tool
observation and every review) remain the only recovery source of truth,
so a resumed attempt can never observe two disagreeing states.

Requires the optional ``agent-langgraph`` extra::

    pip install -e ".[agent-langgraph]"
"""

from typing import Any, TypedDict

from app.agent.runtime import AgentRuntime, FinalAnswer, Plan, Review
from app.agent.skill_registry import RegisteredSkill
from app.runtime.runner import RetryableTaskError, WorkerExecutionContext

try:
    from langchain_core.runnables import RunnableConfig
    from langgraph.graph import END, START, StateGraph
except ImportError as exc:  # pragma: no cover - exercised via factory error
    raise ImportError(
        "LangGraph engine selected but langgraph is not installed; "
        'install the optional extra: pip install -e ".[agent-langgraph]"'
    ) from exc


class _GraphState(TypedDict, total=False):
    """Serializable per-attempt graph state.

    The task record and Worker context (lease, ledger, memory gate) are
    passed via ``config["configurable"]`` instead: they are runtime
    handles, not state, and must never be checkpointed by the graph.
    """

    goal: str
    task_input: dict[str, Any]
    resume: dict[str, Any]
    observations: list[dict[str, Any]]
    tool_calls: list[dict[str, Any]]
    memory_context: list[dict[str, Any]]
    knowledge: dict[str, Any]
    context_usage: dict[str, Any]
    review_issues: list[str]
    plan: dict[str, Any] | None
    final_answer: dict[str, Any] | None
    review: dict[str, Any] | None
    review_round: int
    executor_steps: int
    skill: dict[str, Any] | None
    skill_system_prompt: str | None
    allowed_tools: list[str]
    allowed_permissions: list[str]
    max_steps: int
    max_review_rounds: int
    deadline: float | None
    max_tokens: int | None
    denied_tool_calls: list[dict[str, Any]]
    _skill_obj: Any


class LangGraphAgentRuntime(AgentRuntime):
    """AgentRuntime with LangGraph orchestration; identical interface."""

    engine_name = "langgraph"

    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self._graph = self._build_graph()

    # -- graph construction ---------------------------------------------
    def _build_graph(self):
        builder = StateGraph(_GraphState)
        builder.add_node("planner", self._planner_node)
        builder.add_node("executor", self._executor_node)
        builder.add_node("reviewer", self._reviewer_node)
        builder.add_edge(START, "planner")
        builder.add_edge("planner", "executor")
        builder.add_conditional_edges(
            "executor",
            self._after_executor,
            {"executor": "executor", "reviewer": "reviewer"},
        )
        builder.add_conditional_edges(
            "reviewer",
            self._after_reviewer,
            {"executor": "executor", "end": END},
        )
        # No checkpointer: task-system checkpoints are the single
        # recovery source of truth (see module docstring).
        return builder.compile(checkpointer=None)

    @staticmethod
    def _handles(config: RunnableConfig | None) -> tuple[dict[str, Any], Any]:
        configurable = (config or {}).get("configurable") or {}
        return configurable["task"], configurable["worker_context"]

    # -- nodes ------------------------------------------------------------
    def _planner_node(
        self, state: _GraphState, config: RunnableConfig | None = None
    ) -> dict[str, Any]:
        _, context = self._handles(config)
        plan = self._make_plan(dict(state), context)
        return {"plan": plan.model_dump()}

    def _executor_node(
        self, state: _GraphState, config: RunnableConfig | None = None
    ) -> dict[str, Any]:
        _, context = self._handles(config)
        working = dict(state)
        plan = Plan.model_validate(state["plan"])
        final_answer = self._executor_step(
            context=context, state=working, plan=plan
        )
        steps = int(state.get("executor_steps") or 0) + 1
        if final_answer is None and steps >= int(state["max_steps"]):
            raise RetryableTaskError("AGENT_MAX_STEPS_EXCEEDED")
        return {
            "observations": working["observations"],
            "tool_calls": working["tool_calls"],
            "context_usage": working["context_usage"],
            "executor_steps": steps,
            "final_answer": final_answer.model_dump() if final_answer else None,
        }

    def _reviewer_node(
        self, state: _GraphState, config: RunnableConfig | None = None
    ) -> dict[str, Any]:
        _, context = self._handles(config)
        working = dict(state)
        plan = Plan.model_validate(state["plan"])
        final_answer = FinalAnswer.model_validate(state["final_answer"])
        review_round = int(state.get("review_round") or 0)
        review = self._review_answer(
            working, plan, final_answer, context, review_round
        )
        update: dict[str, Any] = {"review": review.model_dump()}
        if not review.approved and review_round < int(state["max_review_rounds"]):
            # Bounded revision: feed issues back, reset the step budget
            # for the new round (mirrors the native engine).
            update.update(
                {
                    "review_issues": review.issues,
                    "review_round": review_round + 1,
                    "executor_steps": 0,
                    "final_answer": None,
                }
            )
        return update

    # -- edges --------------------------------------------------------------
    @staticmethod
    def _after_executor(state: _GraphState) -> str:
        return "reviewer" if state.get("final_answer") else "executor"

    def _after_reviewer(self, state: _GraphState) -> str:
        review = Review.model_validate(state["review"])
        if review.approved:
            return "end"
        # _reviewer_node already advanced review_round when a revision
        # is allowed; if it did not, the bound is exhausted.
        if state.get("final_answer") is None:
            return "executor"
        return "end"

    # -- main entry ---------------------------------------------------------
    def run(
        self,
        task: dict[str, Any],
        context: WorkerExecutionContext,
        skill: RegisteredSkill | None = None,
    ) -> dict[str, Any]:
        state = self._initial_state(task, context, skill=skill)
        self._check_budget(state)
        initial: _GraphState = {
            **state,
            "plan": None,
            "final_answer": None,
            "review": None,
            "review_round": 0,
            "executor_steps": 0,
        }
        recursion_limit = (state["max_steps"] + 2) * (state["max_review_rounds"] + 1) + 10
        final_state = self._graph.invoke(
            initial,
            config={
                "configurable": {"task": task, "worker_context": context},
                "recursion_limit": recursion_limit,
            },
        )
        plan = Plan.model_validate(final_state["plan"])
        final_answer = FinalAnswer.model_validate(final_state["final_answer"])
        review = Review.model_validate(final_state["review"])
        return self._build_result(
            dict(final_state), plan, final_answer, review, context
        )
