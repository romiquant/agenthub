# Multi-Agent Execution and Recovery

## Roles

AgentHub executes Skills with three LLM roles, each constrained by a
Pydantic structured-output schema:

1. **Planner** turns the goal, task input, memory context and retrieved
   knowledge citations into a step plan. Steps may only reference tools in
   the Skill allow-list; a plan naming any other tool is rejected before
   execution.
2. **Executor** advances the plan one step at a time. Tool calls go
   exclusively through the Connector ToolRouter, which enforces the Skill
   tool allow-list, permission class, argument schema, and the Tool
   Execution Ledger (write-ahead record, idempotency, UNKNOWN protection).
3. **Reviewer** verifies the final answer against the plan and recorded
   observations. Rejection triggers a bounded revision round with the
   reviewer's issues fed back to the Executor.

Malformed structured output, disallowed tools and transient provider
failures raise a retryable error with a stable code; raw model or exception
text is never persisted in the task record.

## Providers

`LLMProvider.complete_json` abstracts the model. The production provider
speaks the OpenAI chat-completions protocol (any compatible endpoint).
The deterministic fake provider implements the same role decision rules
from the structured state, so the full chain runs offline and in CI
without an API key. `LLM_MODE=auto` selects the real provider when a key
is configured and the fake otherwise.

## Checkpointing and resume

After planning, after every tool observation, and after every review, the
runtime persists an `agent_state` checkpoint containing the plan,
observations, tool-call ledger references and knowledge citations. Tool
call IDs are deterministic (`<task_id>:<step_id>`), so a resumed attempt
re-derives the same IDs and the ledger returns cached results instead of
re-dispatching side effects.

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
