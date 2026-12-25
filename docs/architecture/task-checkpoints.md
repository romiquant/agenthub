# Runtime Task Checkpoint Design

- Project: AgentHub
- Module: Agent Runtime
- Version: 0.1
- Status: Design and persistence baseline
- Database: PostgreSQL 16

## 1. Purpose

A task row records the lifecycle of work (PENDING/RUNNING/SUCCEEDED/FAILED/CANCELLED). A checkpoint records the durable execution cursor and state needed to continue that work.

They must remain separate:
- Task state answers: "Is this task waiting, running, completed, failed, or cancelled?"
- Checkpoint answers: "What execution state did the Worker last persist?"

A checkpoint is not long-term Memory. It is scoped to one task execution and retained according to task retention policy.

## 2. Data model

Add append-only table `agent_task_checkpoints`:

| Column | Purpose |
|---|---|
| id | Monotonic checkpoint row ID |
| task_id | Parent task |
| tenant_id, user_id | Owner copied from task for scoped access/audit |
| attempt | Worker attempt that produced the checkpoint |
| sequence | Monotonic checkpoint sequence within one attempt |
| worker_id | Worker that persisted it |
| fencing_token | Lease token that authorized the write |
| checkpoint_type | Snapshot format identifier |
| schema_version | Payload schema version |
| payload | JSONB execution snapshot |
| created_at | Database timestamp |

Unique key: `(task_id, attempt, sequence)`. Index: `(task_id, attempt DESC, sequence DESC)`.

Checkpoint rows are immutable. New snapshots append a new sequence; an old snapshot is never overwritten.

## 3. Write protocol

Internal Worker call:

`save_checkpoint(task_id, worker_id, fencing_token, checkpoint_type, schema_version, payload)`

Within one PostgreSQL transaction:
1. Lock the parent task row.
2. Verify state is RUNNING.
3. Verify lease owner and fencing token match.
4. Verify lease has not expired using `clock_timestamp()`.
5. Read the latest sequence for the current task attempt and allocate sequence + 1.
6. Insert the checkpoint row with tenant/user copied from the authoritative task row.
7. Commit.

Locking the task row serializes concurrent checkpoint writes for the same task. The task's logical version is not incremented for a checkpoint: checkpoint sequence is the execution-snapshot version, while task version tracks task metadata/lifecycle transitions.

## 4. Read protocol

`get_latest_checkpoint(task_id, worker_id, fencing_token)`:
1. Verify the current Worker still owns a non-expired RUNNING lease.
2. Return the latest checkpoint ordered by attempt descending, then sequence descending.
3. Return None when no checkpoint has been saved.

A Worker that loses its lease cannot read or write checkpoints through this interface.

## 5. Payload contract

The payload is a JSON object. It should include:
- executor/graph identifier and version;
- current node or resume cursor;
- completed node results needed by later nodes;
- graph state required to continue;
- references to tool execution records, not credentials.

The payload must be JSON serializable and limited to 1 MiB in this version. The executor owns its payload schema and increments schema_version when it changes.

Do not persist API keys, passwords, bearer tokens, private keys, or unredacted credentials in checkpoints. The implementation rejects known credential field names and common credential patterns before persistence; this is defense in depth, not complete DLP. Prefer references to a credential vault. Tool outputs may contain sensitive business data and must follow task data-retention and access controls.

## 6. Important recovery limitation

A checkpoint alone does not make external tool execution exactly-once.

Example:
1. Worker calls an external system to create a ticket.
2. The external system commits the ticket.
3. Worker crashes before saving the next checkpoint.

After restart, the checkpoint still points before the create call. Replaying the node could create a duplicate ticket.

Therefore this milestone implements checkpoint persistence and lease-guarded reads/writes only. It does not yet automatically reclaim expired RUNNING tasks. Before automatic replay, AgentHub needs a Tool Execution Ledger with stable tool_call_id/idempotency_key and explicit handling for unknown outcomes. For non-idempotent tools whose result is unknown, recovery must reconcile or require human intervention rather than blindly retry.

## 7. LangGraph integration boundary

The first implementation stores a generic JSON checkpoint payload behind the Runtime Worker interface. When LangGraph execution is added, a LangGraph checkpointer adapter can serialize the graph cursor/state into this contract or store a LangGraph checkpoint ID/reference. The Runtime remains responsible for task ownership, lease fencing, and recovery policy; LangGraph owns graph node state semantics.

## 8. Tests

- Checkpoint write requires a valid Worker ID, fencing token, RUNNING state, and live lease.
- Repeated writes append monotonically increasing sequences within one attempt.
- Latest checkpoint returns the greatest attempt/sequence.
- Expired or stale Workers cannot read or write checkpoints.
- Invalid/oversized/non-JSON payloads and known credential-like data are rejected before database writes.
- Checkpoint rows remain after task completion for audit/recovery until retention cleanup.
