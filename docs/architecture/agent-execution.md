# Agent Execution and Recovery

## Orchestration: single loop + independent verification

AgentHub executes Skills with one decision loop plus an independent
verification step, each model output constrained by a Pydantic
structured-output schema:

1. **Agent loop** — each turn the model picks one action:
   `update_todos` (replace the mutable todo list that serves as the
   plan; `plan_version` increments and is checkpointed),
   `tool_call` (through the Connector ToolRouter, which enforces the
   Skill tool allow-list, permission class, argument schema, and the
   Tool Execution Ledger), or `final` (candidate answer with evidence
   citations). Tool errors return as observations, so when a result
   invalidates the plan the model revises its todos and reroutes
   instead of executing a dead plan; off-plan exploration calls are
   allowed. A tool outside the allow-list is never executed: the
   denial returns as an error observation for rerouting, and three
   denials fail the task (`SKILL_TOOL_NOT_ALLOWED`).
2. **Verification** — a separate role with its own context checks the
   candidate answer against the todo end-state and recorded
   observations. Rejection feeds issues back into the same loop for a
   bounded number of rounds (`max_review_rounds`).

Stopping is deterministic, never left to the model: `max_steps` caps
total loop turns across the whole task (including turns after a
verification rejection), Skill timeout/token budgets terminate on
excess, and three consecutive turns that change neither todos nor
observations abort with `AGENT_NO_PROGRESS`.

Malformed structured output and transient provider failures raise a
retryable error with a stable code; raw model or exception text is
never persisted in the task record.

## Providers

`LLMProvider.complete_json` abstracts the model. The production provider
speaks the OpenAI chat-completions protocol (any compatible endpoint).
The deterministic fake provider implements the same role decision rules
from the structured state, so the full chain runs offline and in CI
without an API key. `LLM_MODE=auto` selects the real provider when a key
is configured and the fake otherwise.

## Checkpointing and resume

After every todo update, tool observation/denial, and review, the
runtime persists an `agent_state` checkpoint containing the todos,
`plan_version`, turn counter, observations, denied tool calls,
tool-call ledger references and knowledge citations (plus a legacy
`plan` view derived from the todos). Tool call IDs are deterministic
per turn (`<task_id>:turn-<n>`), and an identical (tool, arguments)
call with a successful observation is never re-dispatched, so a
resumed attempt continues from the checkpoint instead of repeating
side effects. Legacy checkpoints that store a fixed `plan` are
converted to todos on resume (observed steps start `done`).

## Recovery semantics

- Workers heartbeat their lease; `reclaim_expired_leases` returns tasks
  whose Worker disappeared to `PENDING` with exponential backoff, fails
  tasks that exhausted `max_attempts`, and cancels tasks with a pending
  cancel request. Fencing tokens increase on every claim, so a stale
  Worker cannot write after recovery.
- Retryable handler failures schedule the next attempt with exponential
  backoff (`available_at`); non-retryable failures are terminal.
- Tool calls left `UNKNOWN` (or `STARTED` by a lost attempt) are never
  re-executed automatically. They are resolved only through the
  reconciliation hook, which records the external resolution source for
  audit before the cached result becomes usable.

## Worker process

`python -m app.worker` (also the `worker` docker-compose service) builds
the PostgreSQL repository, tool ledger, connector runtime, memory and
knowledge services, registers the `code_analysis` and `agent_execution`
Skills, and polls with lease heartbeat. SIGTERM/SIGINT stop claiming new
work after the current task. Skills run with READ tool permission by
default; granting WRITE/ADMIN is a deployment decision, never a
task-input decision.

## Context budget

Prompt context is allocated against an explicit token budget
(`app/agent/context.py`), not a fixed item count. `ContextBudget` reserves
output and system-prompt tokens off the top of the window and splits the
remainder across memory (25%), knowledge (55%) and observations (20%) by
default; all values are configurable via `AGENT_CONTEXT_*` settings or by
injecting a budget into `AgentRuntime`.

The runtime over-fetches candidates (20 by default) from memory and
knowledge search, then `allocate()` fills each section greedily in
relevance order: normalized duplicates are dropped, items that fit are
included whole, an item that does not fit is truncated with an explicit
marker only when at least 64 tokens remain (filling the section), and
otherwise it is skipped so smaller items can still fit. Token counts come
from a deterministic heuristic estimator (CJK ~1 token/char, other text
~4 chars/token) behind a protocol, so a model-specific tokenizer can be
injected when exact counts matter.

Observations are budgeted as a prompt-only view: every step keeps a
`step_id`/`tool_name` skeleton, recent results win budget over older ones,
and oversized results degrade to a truncated summary. The checkpoint
always stores the full observations plus the allocated memory/knowledge
selection and per-section usage statistics, so a recovered attempt reuses
exactly the same context and ledger idempotency is unaffected. Final task
results expose `context_usage` (budget, per-section used/dropped/truncated
counts, total used tokens).

The offline benchmark ablates three budget tiers (768 / 2048 / 8192 token
windows). On the bundled dataset, context recall is identical across
tiers (0.8556; relevant snippets are short and rank first), while agent
task success drops to 0.6 at the smallest tier because the observations
section starves tool results, and saturates at 1.0 from the medium tier
(average agent context 154.5 tokens). See
[the benchmark report](../benchmarks/REPORT.md).

## Orchestration engines: native vs LangGraph

Orchestration is a replaceable layer; governance is not. Two engines
implement the same single-loop + verification flow behind the same
`run(task, context)` interface and result structure (including
`context_usage` and an `engine` field naming the engine that ran):

- **native** (default): the hand-written loop in `app/agent/runtime.py`.
- **langgraph** (optional `agent-langgraph` extra): a LangGraph
  `StateGraph` in `app/agent/langgraph_engine.py` with an agent node
  (one loop turn) and a verify node, joined by conditional edges.
  Select with `AGENT_ENGINE=langgraph`; selecting it without the extra
  installed fails fast with an install hint. The core install does not
  depend on LangGraph, and its tests skip when the extra is absent.

The LangGraph engine subclasses the native runtime and calls the exact
same step methods, so structured-output validation, the tool allow-list,
Connector Router + Tool Execution Ledger dispatch (deterministic
tool-call IDs, UNKNOWN never auto-retried), the memory policy gate, RAG
context loading and the token budget allocator cannot diverge between
engines. Only control flow differs.

**Single checkpoint truth.** The graph is compiled without a LangGraph
checkpointer; graph state lives only within one attempt, and the task
record / Worker context are passed via `config["configurable"]` as
runtime handles, never as graph state. The task system's `agent_state`
checkpoints remain the only recovery source, so a resumed attempt can
never observe two disagreeing states — the classic dual-checkpoint
failure mode of bolting a framework onto a durable task system.

**When to use which.** Native: minimal dependencies, full control of
state and recovery semantics, lowest overhead. LangGraph: team
familiarity, ecosystem tooling (streaming, graph visualization,
human-in-the-loop primitives) and faster experimentation with graph
topologies — at the cost of framework dependency churn, state
serialization constraints, and debugging through framework internals.

**Measured comparison** (offline benchmark, same 10 tasks, same fake
provider, 3 runs per engine, LangGraph 1.3.6; graph compile excluded):
task success 1.0 vs 1.0, tool-sequence exact match 1.0 vs 1.0, average
context 154.5 tokens both — metric equality is expected because the
governance steps are shared. Mean per-task latency was 5.78 ms native
vs 8.10 ms LangGraph (~2.3 ms / ~40% framework overhead at this scale;
negligible next to real LLM latency, material only for high-frequency
offline loops). See [the benchmark report](../benchmarks/REPORT.md).


## Declarative Skill registry

A Skill is a versioned declaration, not a handler function
(`app/agent/skill_registry.py`). Each declaration carries: name,
semantic version, description, input/output JSON Schemas (generated
from Pydantic models for built-ins), tool allow-list, required
permission class, system prompt, eval-set reference, and an execution
budget (timeout, max steps, max context tokens, max review rounds).

- **Registry**: multiple versions coexist; resolution is by
  `name` + optional pinned `version` (`input.skill_version`), defaulting
  to the explicit default flag or the highest semantic version.
  Re-registering the same name+version, or a second default, is a
  conflict error.
- **Enforcement**: the runtime intersects the declaration with the
  deployment grant — effective tools and permissions can only narrow.
  Input is validated before the loop starts (structured
  `SKILL_INPUT_INVALID`), output after verification
  (`SKILL_OUTPUT_INVALID`), budget excess terminates
  (`SKILL_BUDGET_EXCEEDED`), and a tool call outside the allow-list
  is denied without executing, logged, recorded in
  `denied_tool_calls`, and returned as an error observation for
  rerouting; three denials fail the task (`SKILL_TOOL_NOT_ALLOWED`). The Skill name/version is
  checkpointed with agent state and returned in the result.
- **Packages**: `skills/<name>/skill.yaml` (or `skill.json`) plus a
  prompt file (`prompt.md`) declare a Skill on disk. Loading validates
  integrity against the Connector Registry: declared tools must exist,
  tool permission must not exceed the Skill's required permission, and
  the required permission must not exceed the deployment ceiling (READ
  by default, WRITE only with code execution enabled). Any failure
  rejects the package at startup, fail-closed. Enable with
  `SKILL_PACKAGES_DIR=skills`. Example: `skills/repo-brief`.
- **API**: `GET /api/v1/skills` lists every version's declaration
  without system prompts; `GET /api/v1/skills/{name}?version=` returns
  one declaration, with the system prompt only for `role=admin` JWTs.
- **Eval**: agent tasks declare their Skill in the dataset; the report
  groups success and tool-sequence metrics per Skill, and the CI gate
  checks each Skill's success rate.

Limits: package input/output validation uses a minimal JSON-Schema
subset (type/required/properties/items/enum), not full JSON Schema;
the token budget measures allocated context tokens, not billed model
tokens; declarations are deployment-managed, there is no per-tenant
Skill publishing or signing yet.
