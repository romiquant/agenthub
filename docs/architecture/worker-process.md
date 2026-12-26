# Worker Process and Handler Contract

- Project: AgentHub
- Module: Agent Runtime / Worker
- Version: 0.1
- Status: Design baseline

## 1. Goal

Connect the existing task repository, Worker lease service, checkpoint storage, and Tool Execution Ledger into a reusable execution loop. A Worker process claims tasks from PostgreSQL and delegates each task to a registered handler.

This increment is deliberately a single-task-at-a-time synchronous Worker loop. It does not add Kafka, Redis, a Skill marketplace, LangGraph execution, or a default task handler.

## 2. Handler registry

A task handler is registered explicitly under a validated task_type. The registry is an allow-list:
- No dynamic import path or Python module name comes from task input.
- Every supported task_type maps to a handler implementation loaded by trusted application code.
- An unregistered task_type is failed with a stable UNSUPPORTED_TASK_TYPE error.

A handler receives:
- the immutable task request (task id, task_type, input, attempt);
- a WorkerExecutionContext for lease checks, cancellation, checkpoint access, and Tool Execution Ledger operations.

## 3. Worker loop

For each iteration:
1. Claim one eligible PENDING task with PostgreSQL FOR UPDATE SKIP LOCKED.
2. Start a heartbeat supervisor. It renews the lease every configured interval.
3. Execute the registered handler.
4. Before checkpoint or tool-ledger operations, the context checks its local cancellation/lease-lost signals; the repository independently validates the current lease/fencing token.
5. When the handler completes, persist SUCCEEDED using the same fencing token.
6. On a known handler failure, persist FAILED with a sanitized error payload.
7. On a cooperative cancellation signal, the handler raises/returns cancellation and the Worker acknowledges CANCELLED.
8. If the lease is lost, stop attempting task mutations. A stale Worker must not mark the task failed or succeeded.

The heartbeat thread sets a cancellation event when cancel_requested_at is observed. It sets a lease-lost event on any failed heartbeat; handler code must check the context between external operations. An in-flight external call may not be cancellable.

## 4. Execution context

The context exposes:
- ensure_active(): raises when cancellation was requested or the lease was lost.
- save_checkpoint(payload, checkpoint_type, schema_version).
- begin_tool_call(...): delegates to Tool Execution Ledger; only EXECUTE authorizes Connector dispatch.
- complete_tool_call(...): records SUCCEEDED/FAILED/UNKNOWN under the same lease.

Connector calls must not bypass the ledger for side-effecting operations. Connector adapters are responsible for request/response redaction and for classifying ambiguous outcomes as UNKNOWN.

## 5. Error policy

- Known handler error: mark FAILED if lease still valid.
- Cancellation: acknowledge CANCELLED only when cancellation was requested.
- LeaseLost: perform no further task/ledger/checkpoint writes.
- Unknown Connector outcome: preserve UNKNOWN in Tool Execution Ledger; handler must not continue by blindly replaying the call.
- Process crash: lease eventually expires. The task remains RUNNING until a checkpoint/ledger-aware recovery controller is implemented.

Errors stored on task rows must be structured, bounded, and free of raw credentials/stack traces. Detailed stack traces belong in protected worker logs and should be redacted.

## 6. Process and deployment

The WorkerLoop is an internal Python component. It is not exposed as an unauthenticated HTTP route. Worker identity is configured by trusted process configuration, not task input.

Run one task at a time per process initially. Increase concurrency only after measuring model, Connector and database resource limits. PostgreSQL remains the source of truth and queue for this phase; Kafka/Outbox is deferred until throughput or decoupling requirements justify it.

Do not start a generic Worker process in Docker Compose until at least one real task handler is registered. An empty/default worker would otherwise claim and fail tasks it cannot execute.

## 7. Shutdown and recovery limitations

A graceful shutdown should stop claiming new tasks and allow the current handler to finish within a configured grace period. If the process is forcibly terminated, its lease expires and the task remains RUNNING. Do not automatically put it back to PENDING without consulting the latest checkpoint and Tool Execution Ledger.

A checkpoint does not make an external side effect exactly-once. If a tool call is STARTED/UNKNOWN, recovery must reconcile or require an explicit decision before continuing.

## 8. Tests

- A registered handler executes a claimed task and stores its result.
- An unknown task_type fails with a stable structured error.
- Heartbeat renews during a long-running handler.
- Cancellation is signaled to the handler and acknowledged as CANCELLED.
- Lease loss prevents subsequent checkpoint/tool-ledger/result mutations.
- Side-effecting handlers can only dispatch after an EXECUTE ledger decision.


## 9. Implementation status

Implemented in `app/runtime/runner.py`:
- Explicit `TaskHandlerRegistry` allow-list.
- Single-task `WorkerLoop.run_once()` and polling `run_forever()`.
- Heartbeat thread with lease-loss and cooperative-cancellation signals.
- `WorkerExecutionContext` wrappers for checkpoint and Tool Execution Ledger access.
- Fenced success/failure/cancellation finalization.
- Safe failure metadata (error class/code only; raw exception message is not persisted).

Not implemented:
- No production process entrypoint or Docker Compose Worker service.
- No real Skill handler registered.
- No Connector implementations or external reconciliation UI.
- No automatic expired-task recovery.

The WorkerLoop is currently an internal, test-covered component. It must not be deployed against real user tasks until a real handler is registered and its Connector operations use the Tool Execution Ledger.

## 10. Per-task workspace isolation

Each claimed task attempt receives its own directory under
`WORKER_WORKSPACE_DIR` (default: `<system-temp>/agenthub-workspaces`),
named `<task_id>-attempt-<n>-<random>` with `0700` permissions. Handlers
access it through `context.workspace`; `workspace.resolve()` rejects
absolute paths, `..` traversal and symlink escapes. The directory is
removed in a `finally` block after the handler ends — success, failure,
cancellation, retry and lease loss all clean up — so files left by task A
are never visible to task B on the same Worker process. Cleanup failures
are logged and never mask the task outcome.

The workspace is ephemeral: a recovered attempt gets a fresh directory.
Durable state remains the checkpoint; artifacts that must survive have to
be persisted to the database or object storage before the handler returns,
never left only in local files.

This is filesystem hygiene for trusted handler code, not a sandbox. Code
running inside the Worker process can still bypass it; executing untrusted
code (generated code, third-party MCP servers, shell tools) requires a
separate sandbox layer (see `sandbox.md`). In Docker Compose the workspace
root is a size-capped tmpfs, wiped on container restart.
