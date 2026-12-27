# AgentHub

**An Extensible Agent Platform for Work**

AgentHub connects external systems through **Connectors**, packages
professional capabilities as **Skills**, and executes long-running work
through a reliable, recoverable **Agent Runtime** with long-term memory,
hybrid-retrieval knowledge, MCP tool access, and an offline evaluation
gate.

## What is implemented

- **Agent execution** — a single decision loop (`update_todos` /
  `tool_call` / `final`) over a mutable, versioned todo plan, plus an
  independent verification step; each model output is constrained by
  Pydantic structured-output schemas. Tool errors return as
  observations so the loop can revise its plan and reroute; denied
  tools never execute and three denials fail the task; verification
  rejection re-enters the loop for a bounded number of rounds. First Skill: `code_analysis` (reads allow-listed GitHub
  repositories and produces a reviewed, evidence-cited report), plus a
  generic `agent_execution` Skill. LLM provider abstraction:
  OpenAI-compatible endpoint in production, deterministic fake provider
  offline (`LLM_MODE=auto|openai|fake`), so the full chain runs without
  an API key.
- **Durable runtime & recovery** — PostgreSQL task state machine, Worker
  lease + fencing token, append-only checkpoints after every todo update /
  tool observation or denial / review, expired-lease reclamation with
  backoff, checkpoint resume on the next attempt, retryable-failure
  scheduling with exponential backoff and `max_attempts`, cooperative
  cancellation. Worker process: `python -m app.worker` (compose
  `worker` service).
- **Tool governance** — Connector Runtime with typed tool definitions,
  Skill allow-list, READ/WRITE/ADMIN permission classes and argument
  validation. Every dispatch goes through the Tool Execution Ledger:
  write-ahead record, idempotency-key deduplication, cached results, and
  UNKNOWN outcomes that are never blindly re-executed — they resolve only
  through an audited reconciliation hook.
- **Long-term memory** — Mem0 OSS + pgvector behind a provider protocol;
  tenant/user scope derived from verified JWT claims; deterministic
  write policy (explicit request vs. model recommendation requiring
  confirmation vs. task-local rejection); credential-pattern blocking;
  fact-key upsert serialized with a PostgreSQL advisory lock.
- **Hybrid RAG knowledge base** — document ingest/chunking, ACL
  (private / tenant / shared / groups, cross-tenant always denied),
  BM25 + vector recall fused with reciprocal rank fusion, reranking
  (offline lexical reranker, optional cross-encoder), citation
  provenance, and no-answer refusal below a relevance threshold.
  Embedding providers: OpenAI-compatible or deterministic offline hash.
  Storage: PostgreSQL/pgvector or in-memory.
- **MCP** — server core (JSON-RPC `initialize`, `tools/list`,
  `tools/call`, stdio transport via `python -m app.mcp`) exposing
  Connector tools through the same permission + ledger path, bound to a
  claimed task lease; client (stdio + HTTP) and adapter that register
  external MCP tools into the Connector Registry with dynamically
  generated argument models.
- **Context budgeting** — explicit token budget allocator
  (`app/agent/context.py`): output/system reserves plus ratio-based
  memory / knowledge / observations sections, relevance-ordered greedy
  fill with dedup, truncation markers and per-section usage statistics
  checkpointed for resume. Candidates are over-fetched (20) and selected
  by budget, not a fixed top-k. Configurable via `AGENT_CONTEXT_*`.
- **Dual orchestration engines** — hand-written native loop (default)
  or optional LangGraph `StateGraph` (`AGENT_ENGINE=langgraph`, extra
  `agent-langgraph`), sharing every governance step (allow-list,
  ledger, memory gate, RAG, context budget). The graph runs without a
  LangGraph checkpointer: task-system checkpoints stay the single
  recovery truth. Benchmarked head-to-head in the offline eval.
- **Declarative Skill registry** — Skills are versioned declarations
  (`app/agent/skill_registry.py`): semantic version, input/output JSON
  Schemas, tool allow-list, required permission, system prompt, eval-set
  reference and execution budget (timeout/steps/tokens). The runtime
  enforces the declaration by intersecting it with the deployment grant
  (a Skill can only narrow, never widen), validating input/output, and
  terminating on budget excess; allow-list violations are denied and
  recorded. Skills can also ship as packages (`skills/<name>/skill.yaml`
  + `prompt.md`, loaded via `SKILL_PACKAGES_DIR`) validated at startup
  against the Connector Registry — unknown tools or permissions above
  the deployment ceiling reject the package. `GET /api/v1/skills` lists
  declarations; system prompts are admin-only. Built-ins:
  `code_analysis`, `agent_execution`; example package: `repo-brief`.
- **Evaluation** — bundled labeled dataset (22 documents, 30 queries,
  4 out-of-scope queries, 10 agent tasks) and `python -m app.eval`
  producing JSON + Markdown reports; `--check` is a CI quality gate.

Web Chat runs as a Streamlit frontend (`webui/`, optional `webui`
extra) over the channel API/SSE stream. It is a channel adapter only —
no agent logic, no `app.*` imports — sharing the Conversation Service
and approval state machine with the Feishu adapter
(`python -m app.channels.feishu_worker`, optional `feishu` extra):
one bot for everyone, sender open_id bound to an AgentHub user,
unbound senders refused. Conversations always belong to a named user
(users table, admin/member/viewer roles); there is no anonymous chat.

## Architecture

```text
Client -- Bearer JWT (sub + tenant_id) --> FastAPI
  |-- Memory API ------> MemoryService --> Mem0 --> PostgreSQL + pgvector
  |-- Knowledge API ---> KnowledgeService (BM25 + vector + RRF + rerank)
  |                      --> PostgreSQL knowledge_chunks (pgvector + tsvector)
  |-- Task API --------> PostgreSQL agent_tasks (durable, leased)
  `-- Channel API -----> Conversation Service (Web Chat + Feishu bot)

Worker (python -m app.worker)
  claim (lease+fencing) -> agent loop (todos/tools) -> verification
       |                       | tool calls
       |                       v
       |                 ToolRouter (allow-list + permission)
       |                       -> Tool Execution Ledger -> Connectors (GitHub, MCP)
       |-- checkpoints after todo update / observation / review (resume)
       |-- memory reads via policy gate, knowledge via ACL search
       `-- heartbeat, expired-lease reclamation, retry backoff

MCP client --stdio JSON-RPC--> python -m app.mcp --(task lease)--> ToolRouter
External MCP server <--client/adapter-- Connector Registry
```

Design documents: [agent execution & recovery](docs/architecture/agent-execution.md),
[memory service](docs/architecture/memory-service.md),
[memory write policy](docs/architecture/memory-write-policy.md),
[runtime lifecycle](docs/architecture/agent-runtime.md),
[worker lease](docs/architecture/worker-lease.md),
[checkpoints](docs/architecture/task-checkpoints.md),
[tool ledger](docs/architecture/tool-execution-ledger.md),
[connector runtime](docs/architecture/connector-runtime.md),
[RAG](docs/architecture/rag.md), [MCP](docs/architecture/mcp.md),
[channels](docs/architecture/channels.md),
[observability](docs/architecture/observability.md).

Observability: OpenTelemetry GenAI spans (`invoke_agent` / `chat` /
`execute_tool` / `verify`) exported over OTLP/HTTP to Langfuse when
`LANGFUSE_HOST` / `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` are set
(optional `observability` extra; missing keys disable tracing with a
warning). Aggregate metrics and audit reads:
`GET /api/v1/observability/summary`,
`GET /api/v1/tasks/{id}/checkpoints`,
`GET /api/v1/tasks/{id}/tool-executions` (tenant-scoped). The tool
ledger and checkpoints remain the audit source of truth.

## Quick start

Requirements: Python 3.12+, Docker Compose. An OpenAI API key enables
real LLM/embedding/Mem0 providers; without one the platform runs in
offline deterministic mode (fake LLM, hash embeddings; memory service
disabled in the Worker).

```bash
cp .env.example .env
# Replace JWT_SECRET / POSTGRES_PASSWORD; optionally set OPENAI_API_KEY
# and GITHUB_ALLOWED_REPOSITORIES (comma-separated owner/repo allow-list).
docker compose up --build   # postgres + api + worker
```

API docs: http://localhost:8000/docs

Create a development JWT (local development only):

```python
import time, jwt
print(jwt.encode(
    {"sub": "alice", "tenant_id": "demo", "exp": int(time.time()) + 3600},
    "replace-with-a-long-random-secret",
    algorithm="HS256",
))
```

Submit a code-analysis task (executed asynchronously by the Worker):

```bash
curl -X POST http://localhost:8000/api/v1/tasks \
  -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" \
  -d '{"task_type":"code_analysis","input":{"goal":"Analyze the repo",
       "repository":"romiquant/agenthub","paths":["README.md"]}}'
# then GET /api/v1/tasks/{task_id} until state=SUCCEEDED
```

Ingest and search knowledge:

```bash
curl -X POST http://localhost:8000/api/v1/knowledge/documents \
  -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" \
  -d '{"document_id":"runbook","title":"Runbook","text":"...","visibility":"tenant"}'
curl -X POST http://localhost:8000/api/v1/knowledge/answer \
  -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" \
  -d '{"query":"how does lease fencing work"}'
```

### API surface

- Memory: `POST /api/v1/memories`, `POST /api/v1/memories/search`,
  `GET /api/v1/memories`, `GET|PATCH|DELETE /api/v1/memories/{id}`,
  `PUT /api/v1/memories/facts/{fact_key}`
- Knowledge: `POST /api/v1/knowledge/documents`,
  `DELETE /api/v1/knowledge/documents/{id}`,
  `POST /api/v1/knowledge/search`, `POST /api/v1/knowledge/answer`
- Tasks: `POST /api/v1/tasks` (202, durable PENDING; optional
  `max_attempts`), `GET /api/v1/tasks/{id}`,
  `POST /api/v1/tasks/{id}/cancel`
- Health: `GET /health/live`, `GET /health/ready`

### Database migrations

New compose volumes apply `migrations/001`–`007` automatically. For an
existing volume, apply new migrations explicitly in order, e.g.:

```bash
for f in migrations/00{2,3,4,5,6,7}_*.sql; do
  docker compose exec -T postgres psql -U agenthub -d agenthub < "$f"
done
```

## Evaluation results (offline, actually run)

`python -m app.eval --check` on the bundled dataset with deterministic
offline providers (hash embeddings, fake LLM, fixture GitHub connector).
Full report: [docs/benchmarks/REPORT.md](docs/benchmarks/REPORT.md).

| Config | Recall@1 | Recall@5 | MRR |
|---|---|---|---|
| vector | 0.8278 | 0.8278 | 0.8667 |
| lexical BM25 | 0.7944 | 0.8222 | 0.8333 |
| hybrid | 0.8278 | 0.8556 | 0.8667 |
| hybrid + rerank | 0.8278 | 0.8556 | 0.8667 |

Primary-citation accuracy 1.0, citation precision 0.6667,
out-of-scope refusal rate 1.0. Agent tasks: success rate 1.0,
tool-sequence exact-match 1.0 (10 tasks).

Context-budget ablation (768 / 2048 / 8192-token windows): context
recall is 0.8556 at every tier (relevant snippets are short and rank
first; average knowledge context ~108 tokens), while agent task success
is 0.6 at the smallest tier — the observations section starves tool
results — and saturates at 1.0 from the medium tier (average agent
context 154.5 tokens). These numbers validate
pipeline correctness and relative configuration quality; they do not
measure production model quality.

- Per-task-attempt workspace isolation: each attempt gets a private `0700` directory, path traversal and symlink escapes are rejected, and the directory is always removed after the handler ends so files never leak between tasks on one Worker.

- Sandboxed code execution: `code.execute_python` runs untrusted Python in a gVisor sandbox (user-space kernel isolation for multi-tenant code, workspace-only writable bind, no network, allow-listed environment, rlimits, timeout process-group kill, capped output), WRITE-gated out of read-only Skills and fail-closed when runsc is unavailable. See `docs/architecture/sandbox.md`.

## Tests

```bash
pip install -e ".[dev,agent-langgraph]"  # extra optional; tests skip without it
pytest -m "not integration and not postgres"   # 229 tests, no API key needed
ruff check app tests
python -m app.eval --check                     # offline evaluation gate
```

PostgreSQL-backed tests (repository, ledger, recovery, knowledge store
semantics) run in CI against pgvector; locally:
`RUN_POSTGRES_LOCK_TESTS=1 pytest -m postgres`. The real Mem0
integration test is opt-in: `RUN_MEM0_INTEGRATION=1 pytest -m integration`.

## Security boundaries and limitations

- Identity comes only from verified JWT claims; clients cannot choose
  tenant/user scope for memory, tasks or knowledge.
- Skills run with READ tool permission by default. Granting WRITE/ADMIN
  is a deployment decision, never a task-input decision. Retrieved
  content and tool results are treated as untrusted data.
- UNKNOWN tool outcomes are never auto-retried; reconciliation records
  its resolution source for audit.
- Development JWT signing is not a production identity provider;
  configure strong secrets, issuer/audience validation and key rotation.
- Mem0 OSS extraction is ADD-only; conflicting-fact superseding is not
  assumed (use fact-key upsert). Memory DELETE removes the active vector
  record but Mem0 history retains an event — not compliance-grade
  erasure. Single API instance is targeted because Mem0 history is
  SQLite-backed.
- The fake LLM and hash embeddings are deterministic stand-ins for
  offline execution/evaluation, not quality substitutes for real models.
- PostgreSQL knowledge-store and runtime paths are covered by
  postgres-marked tests in CI; they were not run against a live
  PostgreSQL in every development environment.
