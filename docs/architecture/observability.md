# Observability

AgentHub instruments with the OpenTelemetry GenAI semantic conventions
and exports spans over OTLP/HTTP to Langfuse. The backend is
replaceable: instrumentation names are standard `gen_ai.*`, so moving
to another OTLP backend is an exporter change, not a code change.

## Spans

One trace per task (`agenthub.task_id` is the correlation key):

| Span | `gen_ai.operation.name` | Notes |
|---|---|---|
| `invoke_agent <skill>` | `invoke_agent` | Task root; attempt, engine, final turns/plan_version |
| `agent_turn` | `plan` | One loop turn; turn number, plan_version, action |
| `chat <model>` | `chat` | Model call; `gen_ai.request.model`, provider, token usage when the provider reports it |
| `execute_tool <tool>` | `execute_tool` | `gen_ai.tool.name`, `gen_ai.tool.call.id`, result status (`succeeded` / error code / `denied` / `cached`) |
| `verify` | `invoke_agent` | Independent verification; approved flag, issue count |
| `channel_message` | `invoke_agent` | Channel message handling; conversation/task ids, dedup flag |
| `approval_decision` | — | Approval decision; result or rejection reason |

Business attributes use the `agenthub.*` namespace: `task_id`,
`tenant_id`, `skill`, `plan_version`, `turn`, `engine`.

Prompt/response content is **not** captured by default. Setting
`OBSERVABILITY_CAPTURE_CONTENT=true` adds truncated
`gen_ai.input.messages` / `gen_ai.output.messages` to chat spans;
leave it off outside local debugging.

## Langfuse configuration

AgentHub shares the Langfuse instance used by the atlas agent; traces
are distinguished by environment. Keys are deployment-local and never
committed — fill them in the local `.env` (see `.env.example`):

```bash
LANGFUSE_HOST=https://cloud.langfuse.com   # or the self-hosted host
LANGFUSE_PUBLIC_KEY=pk-lf-...
LANGFUSE_SECRET_KEY=sk-lf-...
LANGFUSE_ENVIRONMENT=agenthub-development
```

Spans go to `{LANGFUSE_HOST}/api/public/otel/v1/traces` with HTTP
Basic auth (`public:secret`). Install the optional extra:

```bash
pip install -e ".[observability]"
```

## Degradation

Observability never breaks the main flow (same rule as atlas): missing
keys, a missing optional dependency, or an initialization failure
disables tracing with a warning and spans become no-ops. Pending spans
flush on process shutdown (API lifespan and Worker exit).

## Metrics and audit APIs

Aggregate metrics derive from the task table, tool ledger and
approvals — the audit source of truth — not from traces, which may be
sampled or dropped.

- `GET /api/v1/observability/summary` — task success rate, average
  turns, denied tool calls, tool error/UNKNOWN rates, approval
  approved/rejected/expired/pending counts. Tenant-scoped;
  admin/member only (viewer gets 403).
- `GET /api/v1/tasks/{id}/checkpoints` — checkpoint history.
- `GET /api/v1/tasks/{id}/tool-executions` — ledger records.

Cross-tenant reads return 404, indistinguishable from not-found.
