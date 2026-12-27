# Agent Runtime — Task Lifecycle Foundation

- Project: AgentHub
- Module: Agent Runtime
- Version: 0.1
- Status: Design baseline
- Runtime language: Python 3.12
- Persistence: PostgreSQL 16

## 1. Purpose and scope

Agent Runtime owns the lifecycle of work submitted to AgentHub. A task is a durable unit of execution that survives an HTTP request and can be claimed by a Worker.

The current implementation includes the durable task record/state machine, user-scoped task API, internal Worker lease primitives, and append-only checkpoints. It does not yet run a long-lived Worker process, execute Skills, call an LLM, or automatically recover an expired task.

### In scope
- Submit a task and return a durable task ID.
- Read task status and result within the authenticated tenant/user scope.
- Request cancellation.
- Enforce legal state transitions in application code and database updates.
- Append a task event in the same transaction as every state change.
- Use optimistic version checks to prevent stale updates.

### Out of scope
- LangGraph graph execution and LangGraph checkpointer integration.
- Long-running Worker polling/process management and Skill execution.
- Automatic reassignment/recovery of expired RUNNING tasks.
- Kafka/Redis scheduling or an Outbox.
- Human approval workflow execution.
- Model Gateway, Skill Engine, Connector Runtime.

These are follow-up milestones. The first runtime increment should not introduce Kafka before a Worker and a real asynchronous dispatch requirement exist.

## 2. Core concepts

### 2.1 Task vs. Memory

| Task | Long-term Memory |
|---|---|
| One execution request | Reusable knowledge across tasks |
| Has lifecycle state and result | Has content, type, source and retrieval metadata |
| Mutable while running | Updated under Memory Policy |
| PostgreSQL task tables | Mem0 OSS + pgvector |
| Cancel/retry/recover | Retrieve/update/delete |

Task input, intermediate execution state, tool outputs, and checkpoints must not be copied into long-term Memory by default.

### 2.2 State machine

States:
- PENDING: accepted and waiting for a Worker.
- RUNNING: currently owned by a Worker lease; every Worker write is fenced by owner and token.
- WAITING_APPROVAL: paused for a human decision.
- SUCCEEDED: completed successfully.
- FAILED: execution ended with an error.
- CANCELLED: cancellation completed.

Allowed transitions:

| From | To | Meaning |
|---|---|---|
| PENDING | RUNNING | Worker claims task |
| PENDING | CANCELLED | Cancel before execution |
| RUNNING | WAITING_APPROVAL | Execution requests approval |
| RUNNING | SUCCEEDED | Execution completed |
| RUNNING | FAILED | Execution failed |
| RUNNING | CANCELLED | Worker acknowledges cancellation |
| WAITING_APPROVAL | PENDING | Approval granted and task is resumable |
| WAITING_APPROVAL | CANCELLED | Cancel while waiting |
| FAILED | PENDING | Explicit retry |

Terminal states are SUCCEEDED and CANCELLED. FAILED is terminal until an explicit retry creates a new transition back to PENDING.

The state machine is centralized in TaskStateMachine; HTTP handlers must not assign state fields directly.

## 3. Persistence model

### 3.1 agent_tasks

| Column | Purpose |
|---|---|
| id | UUID task ID |
| tenant_id, user_id | Authoritative ownership from JWT |
| task_type | Runtime operation / Skill identifier |
| input | JSONB task input |
| state | State machine state |
| result, error | Terminal output or structured error |
| version | Monotonic optimistic concurrency version |
| attempt | Execution attempt count; incremented when a Worker claims later |
| cancel_requested_at | Cooperative cancel signal for a running Worker |
| created_at, updated_at, started_at, finished_at | Lifecycle timestamps |

Indexes:
- (tenant_id, user_id, created_at DESC) for user task history.
- (state, created_at) for future Worker claim scans.

### 3.2 agent_task_events

Append-only state-change history. Each row stores the task ID, tenant/user, event type, from/to state, task version, JSON payload and timestamp.

The task row update and corresponding event insert happen in one PostgreSQL transaction. The event table is an audit trail, not the source of truth; agent_tasks.state is authoritative.

## 4. API

All task APIs require the same verified Bearer JWT as Memory Service. Tenant and user IDs are always read from Principal, never from request JSON.

### Submit

POST /api/v1/tasks

Request:

~~~json
{
  "task_type": "skill_execution",
  "input": {
    "skill_id": "incident-investigation",
    "prompt": "Investigate why Kafka consumer lag is growing"
  }
}
~~~

Response: HTTP 202 with task ID, state PENDING, version 0, and timestamps.

### Get

GET /api/v1/tasks/{task_id}

Returns task metadata, input, state, result/error and timestamps. A task belonging to another tenant/user returns 404, indistinguishable from an unknown task ID.

### Cancel

POST /api/v1/tasks/{task_id}/cancel

- PENDING and WAITING_APPROVAL: transition immediately to CANCELLED.
- RUNNING: set cancel_requested_at and append CANCEL_REQUESTED; the state remains RUNNING until a Worker acknowledges cancellation.
- Terminal states: return the existing task unchanged (idempotent).

## 5. Concurrency and transactional behavior

- User/API cancellation reads the task with SELECT ... FOR UPDATE, then updates with an expected-version predicate. Repeated cancel requests are serialized.
- Worker claim uses FOR UPDATE SKIP LOCKED and an expected state/version predicate. Worker heartbeat/completion additionally require the current lease owner, fencing token, and an unexpired lease.
- A stale Worker fails with LeaseLost and cannot append a terminal event.
- Every logical state change and its event insertion occur in the same transaction; heartbeats renew the lease but do not increment task.version or append events.
- Tenant/user scope is included in every task read/update query.

Task state transitions and Worker lease operations are coordinated through PostgreSQL. Leases/fencing prevent stale Workers from mutating AgentHub task state; they do not guarantee exactly-once external side effects or implement automatic crash recovery.

## 6. Error semantics

| HTTP | Meaning |
|---|---|
| 202 | Task accepted |
| 200 | Task read or cancellation request accepted |
| 401 | Missing/invalid Bearer JWT |
| 404 | Task unknown or not owned by caller |
| 409 | Stale version or illegal transition |
| 422 | Invalid task type/input |

Database details and stack traces are never returned to clients.

## 7. Testing

- Pure state-machine transition tests, including illegal transitions and terminal-state behavior.
- Service tests for task creation, task isolation, cancellation idempotency and RUNNING cancellation signaling.
- PostgreSQL repository tests for task/event atomicity, tenant isolation, version increments and concurrent cancellation.
- API tests for authentication, submission, get, cancel, 404 isolation and request validation.

## 8. Follow-up sequence

1. Tool Execution Ledger with stable tool_call_id/idempotency keys and explicit UNKNOWN outcome handling.
2. Long-running Worker process/poll loop.
3. Checkpoint-aware recovery of expired RUNNING tasks only after external side effects are reconciled or made idempotent.
4. LangGraph checkpointer adapter and Skill execution.
5. Outbox/Kafka only when asynchronous dispatch is introduced and database-to-queue consistency must be guaranteed.


## 9. Migration deployment

Migration `002_agent_runtime.sql`, `003_worker_lease.sql`, and `004_task_checkpoints.sql` are mounted into PostgreSQL's `docker-entrypoint-initdb.d` for a fresh Compose volume. PostgreSQL executes that directory only during first database initialization. For an existing persistent volume, apply each migration in order:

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

The script uses `CREATE TABLE/INDEX IF NOT EXISTS`, so it can be re-applied safely for this initial schema. A versioned migration runner is a later improvement; this project does not currently maintain a migration ledger.

## 10. Current implementation boundary

The current implementation persists a task as PENDING, provides tenant/user-scoped reads, and supports cancellation. The internal WorkerService can claim a pending task, heartbeat its lease, perform fenced terminal updates, and write/read durable checkpoints. A synchronous WorkerLoop can poll tasks and invoke explicitly registered handlers, but no production Worker process is deployed and no real Skill handler is registered yet.

Checkpoint rows are append-only and keyed by task/attempt/sequence. Checkpoint write and read require a live lease and matching fencing token. This does not yet authorize automatic replay after lease expiry: external tool side effects can have unknown outcomes and require a Tool Execution Ledger or downstream idempotency before replay.


## 11. Worker lease implementation

The internal `WorkerService` and PostgreSQL repository implement the first lease primitives:
- `claim_next(worker_id, lease_seconds)`: select one PENDING task using `FOR UPDATE SKIP LOCKED`, transition it to RUNNING, increment attempt/version/fencing_token, set lease owner/expiry, and append TASK_CLAIMED atomically.
- `heartbeat(task_id, worker_id, fencing_token, lease_seconds)`: renew only when the task is RUNNING, the worker and token match, and the prior lease is still valid. A heartbeat does not increment task version.
- `succeed`, `fail`, `acknowledge_cancellation`: perform terminal updates only when the current lease owner/token match and the lease has not expired. State update, lease release, result/error persistence, and event append share one transaction.

The public Task API removes lease owner, expiry, and fencing token fields from its responses. WorkerService is an internal Python interface; it is not exposed as an unauthenticated HTTP endpoint.

The database migration `003_worker_lease.sql` adds `lease_owner`, `lease_expires_at`, and monotonic `fencing_token` fields. For existing volumes, apply it after migration 002:

```bash
docker compose exec -T postgres psql -U agenthub -d agenthub \
  < migrations/003_worker_lease.sql
```

Expired RUNNING tasks are not yet automatically reassigned. Lease expiry causes heartbeat/completion to fail closed, but a checkpoint-aware reclaimer is required before safely restarting work. A fencing token protects AgentHub's task record; it does not make an arbitrary Connector side effect exactly-once. External writes still need idempotency keys or downstream fencing support.


## 12. Checkpoints

The `agent_task_checkpoints` table stores append-only snapshots separately from `agent_tasks`. Task state answers the lifecycle question; checkpoints capture the execution cursor/state to resume a task.

The internal Worker interface exposes:
- `save_checkpoint(task_id, worker_id, fencing_token, payload, checkpoint_type, schema_version)`
- `get_latest_checkpoint(task_id, worker_id, fencing_token)`

Both operations require a currently valid RUNNING lease and exact fencing token. Checkpoint payloads must be JSON objects, no larger than 1 MiB, and pass defense-in-depth credential field/pattern screening. Sequence numbers increase within each task attempt. Checkpoints do not change task.version or append lifecycle events.

See [Task Checkpoint Design](task-checkpoints.md) for payload structure, SQL model, read/write protocol, LangGraph adapter boundary, and the reason checkpoint persistence is not by itself exactly-once recovery.


## 13. Tool execution ledger

The `agent_tool_executions` table stores one record per logical `(task_id, tool_call_id)`. It is a write-ahead record for Connector side effects; it is separate from the graph checkpoint.

The internal `ToolExecutionLedger` provides:
- `begin_call(...)`: validate the live Worker lease, then create STARTED before the Connector call. Only the first caller receives `EXECUTE`.
- `complete_call(...)`: record SUCCEEDED, FAILED, or UNKNOWN only while the original Worker still owns the current lease.
- A repeated SUCCEEDED call returns CACHED_RESULT.
- A STARTED record from an earlier attempt becomes UNKNOWN; STARTED in the same attempt, FAILED, and UNKNOWN return RECONCILIATION_REQUIRED. They are never automatically reissued.
- The ledger stores a SHA-256 request fingerprint rather than raw request arguments. Connector result/error data must be redacted before persistence.

A stable tool_call_id and idempotency_key must survive checkpoint restore and task retry. A downstream idempotency key is only useful when the remote provider explicitly guarantees its behavior. The ledger cannot turn a non-idempotent external API into an exactly-once API.

The current implementation is the internal ledger/repository foundation. It does not yet dispatch Connector calls, resolve UNKNOWN results against external systems, or start a Worker process loop. See [Tool Execution Ledger Design](tool-execution-ledger.md).


## 14. WorkerLoop

`app/runtime/runner.py` implements a single-task-at-a-time WorkerLoop:
- Claims one PENDING task using WorkerService.
- Resolves task_type through a trusted TaskHandlerRegistry allow-list; task input cannot provide import paths.
- Starts a heartbeat thread while the handler runs.
- Exposes a lease-aware WorkerExecutionContext for cancellation checks, checkpoints, and Tool Execution Ledger calls.
- Persists SUCCEEDED/FAILED/CANCELLED using the original fencing token; after lease loss it performs no further task mutation.
- Polls PostgreSQL directly; no Kafka/Redis queue is introduced.

The WorkerLoop is an internal execution component. It is not added as a Docker Compose process until an actual Skill handler is registered and Connector execution has been wired through the Tool Execution Ledger. See [Worker Process and Handler Contract](worker-process.md).

## 15. Orchestration layer

Skill execution above the task lifecycle is a single agent decision
loop (`update_todos` / `tool_call` / `final` over a mutable,
versioned todo plan) with an independent verification step, described
in [agent execution & recovery](agent-execution.md). The loop is the
replaceable layer (native hand-written loop or optional LangGraph
`StateGraph` with agent/verify nodes, compiled without a LangGraph
checkpointer); governance — Skill allow-list and budgets, ToolRouter
+ Tool Execution Ledger, ACL-scoped knowledge, context budgeting,
task checkpoints as the single recovery truth — is shared code that
does not change with the engine. Deterministic bounds cap the loop:
total turns (`max_steps`, including post-rejection turns), review
rounds, Skill timeout/token budgets, three-denial fail-closed, and
no-progress termination.
