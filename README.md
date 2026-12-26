# AgentHub

**An Extensible Agent Platform for Work**

AgentHub connects external systems through **Connectors**, packages professional capabilities as **Skills**, and executes long-running work through a reliable **Agent Runtime**.

## Current implementation: Memory Service + Runtime Task Lifecycle

The current development milestone is the long-term Memory Service:
- FastAPI API for add, semantic search, list, get, update, delete, and deterministic fact-key upsert.
- Mem0 OSS 2.2.1 adapter behind a provider protocol.
- Optional source references stored in Mem0 metadata (`conversation`, `task`, `connector`, or `manual`).
- Mem0 anonymous telemetry disabled by default.
- JWT-derived tenant/user scope; clients cannot choose their own memory namespace.
- PostgreSQL + pgvector for vector memories, with a persistent SQLite history volume managed by Mem0.
- Deterministic Memory Policy for write intent, user confirmation, memory type, task-local rejection, and common credential-pattern blocking.
- Runtime task lifecycle API: submit, get, and cancel with PostgreSQL-backed task/event persistence.
- Internal Worker primitives: atomic pending-task claim, heartbeat, fencing-token-guarded completion/cancellation, append-only task checkpoints, and a single-task WorkerLoop with explicit handler registry.
- Checkpoints are bound to the current Worker lease, sequence-numbered per attempt, JSON-validated, limited to 1 MiB, and screened for common credential patterns.
- Tool Execution Ledger records a logical tool call before dispatch, deduplicates by stable tool_call_id/idempotency key, caches successful outcomes, and blocks automatic re-execution when the outcome is UNKNOWN. Persisted result/error objects are size-limited and screened for common credential fields/patterns.
- Connector Runtime provides typed Tool definitions, explicit registration, Skill tool-name and READ/WRITE/ADMIN permission checks, Pydantic argument validation, and Tool Ledger-controlled dispatch.
- Initial GitHub Connector is read-only (`github.get_repository`, `github.get_file`), fixed to api.github.com, restricted by a server-side repository allow-list, bounded by timeout/response size, and does not expose raw HTTP or write operations.
- Unit, API, adapter-contract, PostgreSQL lock/task repository, and opt-in Mem0 integration tests.

The Memory Service design is in [Memory Service Technical Design](docs/architecture/memory-service.md); its write gates are in [Memory Write Policy](docs/architecture/memory-write-policy.md). The current task state machine, persistence model, and API contract are in [Agent Runtime Task Lifecycle](docs/architecture/agent-runtime.md). Worker ownership, lease renewal, and fencing are specified in [Worker Lease and Fencing](docs/architecture/worker-lease.md); checkpoint storage and its recovery boundary are in [Task Checkpoint Design](docs/architecture/task-checkpoints.md); external side-effect tracking is specified in [Tool Execution Ledger](docs/architecture/tool-execution-ledger.md). The Worker polling/handler contract is described in [Worker Process](docs/architecture/worker-process.md). Connector registration, authorization, Tool routing, and GitHub read-only access are described in [Connector Runtime](docs/architecture/connector-runtime.md).

### Architecture

```text
Client -- Bearer JWT (sub + tenant_id) --> FastAPI
  --> MemoryService (derives opaque tenant/user scope)
  --> MemoryProvider protocol
  --> Mem0 OSS Memory
  --> PostgreSQL + pgvector
  --> SQLite history store

Task API -- Bearer JWT --> TaskService --> PostgreSQL (agent_tasks + agent_task_events)
```

Mem0 is the memory engine, not the authorization boundary. AgentHub derives the Mem0 user scope from verified JWT claims. Single-record get/update/delete operations verify record ownership before returning or mutating data.

## Run locally

Requirements: Python 3.12+, Docker Compose, and an OpenAI API key for the Mem0 LLM and embedding model. To enable GitHub read-only tools, configure `GITHUB_ALLOWED_REPOSITORIES` (comma-separated `owner/repo` values); `GITHUB_TOKEN` is optional for public repositories and should be supplied through `.env` for authenticated API access.

```bash
cp .env.example .env
# Set OPENAI_API_KEY and replace JWT_SECRET / POSTGRES_PASSWORD.
docker compose up --build
```

API docs: http://localhost:8000/docs

Create a development JWT (for local development only):

```python
import time, jwt
print(jwt.encode(
    {"sub": "alice", "tenant_id": "demo", "exp": int(time.time()) + 3600},
    "replace-with-a-long-random-secret",
    algorithm="HS256",
))
```

Example request:

```bash
curl -X POST http://localhost:8000/api/v1/memories \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"Remember that I prefer Python for backend services."}],"write_intent":"explicit_user_request","memory_type":"semantic","source":{"type":"conversation","id":"conversation-123","message_id":"message-456"}}'
```

API endpoints:

Memory:
- `POST /api/v1/memories` (default recommendation returns `202 confirmation_required`; send `write_intent=explicit_user_request` only when the user directly asked to remember, or `user_confirmed=true` after a real confirmation action)
- `POST /api/v1/memories/search`
- `GET /api/v1/memories?limit=20`
- `GET /api/v1/memories/{memory_id}`
- `PATCH /api/v1/memories/{memory_id}` with `{"text":"..."}`
- `PUT /api/v1/memories/facts/{fact_key}` with `{"text":"...","source":{"type":"task","id":"task-123"},"write_intent":"explicit_user_request"}`
- `DELETE /api/v1/memories/{memory_id}`
- `GET /health/live`, `GET /health/ready`

Runtime tasks:
- `POST /api/v1/tasks` (returns HTTP 202 and a durable PENDING task)
- `GET /api/v1/tasks/{task_id}`
- `POST /api/v1/tasks/{task_id}/cancel`

## Database migrations

For a new Docker Compose database volume, the initialization scripts create the vector extension and Runtime task tables automatically. For an existing PostgreSQL volume, initialization scripts are not re-run; apply the Runtime migration explicitly:

```bash
docker compose exec -T postgres psql -U agenthub -d agenthub \
  < migrations/002_agent_runtime.sql
docker compose exec -T postgres psql -U agenthub -d agenthub \
  < migrations/003_worker_lease.sql
docker compose exec -T postgres psql -U agenthub -d agenthub \
  < migrations/004_task_checkpoints.sql
docker compose exec -T postgres psql -U agenthub -d agenthub \
  < migrations/005_tool_execution_ledger.sql
```

The task API persists requests and supports status lookup and cancellation. The internal Worker service can claim PENDING tasks, renew leases, perform fenced terminal updates, and persist/read append-only checkpoints under the active lease. A synchronous WorkerLoop and explicit handler registry are implemented, but no production Worker process/entrypoint is deployed and no real Skill handler is registered yet. Expired-lease reassignment, checkpoint restore, Skill execution, and automatic retry/recovery are not implemented. The Tool Execution Ledger refuses blind re-execution for unresolved calls; Connector dispatch and external reconciliation are still future work. Claimed tasks can remain RUNNING after a Worker disappears.

## Tests

Unit and API tests do not require an OpenAI key:

```bash
pip install -e ".[dev]"
pytest
```

The real Mem0 + PostgreSQL + pgvector integration test is opt-in and incurs model API usage:

```bash
# Start PostgreSQL first, configure .env, then:
RUN_MEM0_INTEGRATION=1 pytest -m integration
```

## Security and known limitations

- Development JWT signing is not a production identity provider. Configure strong secrets, issuer/audience validation, and key rotation for production.
- Do not commit `.env`, API keys, database passwords, or real user data.
- Tenant/user identity comes from verified JWT claims. Never accept client-supplied identity as the memory scope.
- The Mem0 SDK is pinned because its OSS and hosted Platform APIs differ.
- Mem0 OSS 2.2.1's default extraction path is ADD-only; automatic superseding of conflicting facts is not assumed. Use explicit update for a known memory ID, or `PUT /api/v1/memories/facts/{fact_key}` when the caller has a stable fact key. This upsert is serialized with a PostgreSQL advisory lock per tenant/user + fact key; it does not infer keys or resolve arbitrary natural-language conflicts.
- Fact keys are caller-defined stable identifiers (for example `profile.backend_language`). A fact key is unique within one tenant/user scope, not globally.
- Source metadata is a caller-supplied reference, not cryptographic proof that the external source exists or was verified.
- DELETE removes the active vector record so it disappears from Get/Search/List, but Mem0 OSS records a DELETE event with the previous text in its SQLite history store. This is not full physical erasure; a separate hard-delete workflow is required before claiming compliance-grade deletion.
- Mem0 anonymous telemetry is disabled by default; set `MEM0_TELEMETRY=true` explicitly to opt in.
- The service currently uses Mem0's synchronous SDK through synchronous FastAPI handlers.
- PostgreSQL and Mem0 history use separate persistent stores. The first deployment targets a single API instance; SQLite history sharing across multiple API replicas is not claimed.
- The integration test requires PostgreSQL + pgvector and a valid model API key.
- This is an early personal project, not a production-ready service.

## Roadmap

1. Complete Memory Service behavior and real Mem0 + pgvector integration.
2. Register the first real Skill handler and connect its Connector calls through the Tool Execution Ledger.
3. Package/deploy the WorkerLoop process and add external reconciliation for UNKNOWN outcomes before checkpoint-aware recovery.
4. Add memory retrieval context budgeting and stronger provenance/deletion policy.
5. Register the first Code Analysis Skill handler and route its GitHub reads through Connector Runtime.
