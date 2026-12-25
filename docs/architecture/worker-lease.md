# Worker Lease and Fencing Design

- Project: AgentHub
- Module: Agent Runtime / Worker
- Version: 0.1
- Status: Design and implementation baseline
- Database: PostgreSQL 16

## 1. Goal

Add the database-side primitives required for multiple Workers to safely claim tasks and report progress. PostgreSQL remains the source of truth. A Worker never receives authority merely because it knows a task ID; every mutation must prove current lease ownership.

This increment implements pending-task claim, lease heartbeat, fenced terminal completion, and lease-guarded checkpoint persistence/read. It does not yet implement a process loop, checkpoint-based recovery, or automatic reclaim of expired RUNNING tasks.

## 2. Task lease fields

Add to agent_tasks:
- lease_owner: current Worker identity, nullable after completion.
- lease_expires_at: lease deadline in PostgreSQL time.
- fencing_token: monotonically increasing BIGINT; increments on every successful claim.

The token is never reset when the lease is cleared. A later claim always receives a higher token.

## 3. Claim algorithm

A Worker calls claim_next(worker_id, lease_seconds).

Within one database transaction:
1. Select the oldest eligible PENDING task with cancel_requested_at IS NULL.
2. Lock only the selected row using FOR UPDATE SKIP LOCKED.
3. Change state to RUNNING.
4. Increment attempt, version, and fencing_token.
5. Set lease_owner and lease_expires_at using PostgreSQL clock_timestamp().
6. Append TASK_CLAIMED to agent_task_events in the same transaction.
7. Return the task and its fencing token.

FOR UPDATE SKIP LOCKED lets concurrent Workers choose different rows without waiting on the same pending task. The row update is the claim's linearization point.

## 4. Heartbeat

A Worker periodically renews its lease using:
- task_id
- worker_id
- fencing_token
- lease_seconds

The UPDATE succeeds only when:
- task.state = RUNNING
- lease_owner matches the caller
- fencing_token matches exactly
- lease_expires_at is still later than PostgreSQL clock_timestamp()

A heartbeat does not increment task.version and does not append an event. Heartbeats are liveness renewals, not logical state transitions. An expired lease cannot be resurrected by heartbeat.

## 5. Fenced completion

Worker success/failure/cancellation updates must match the same ownership predicate (state, lease owner, token, and non-expired lease). State change, result/error persistence, lease release, version increment, and event insertion are one transaction.

- SUCCEEDED/FAILED require no outstanding cancellation request.
- CANCELLED requires cancel_requested_at to be set.
- If the ownership predicate no longer matches, raise LeaseLost and do not mutate anything.
- A stale Worker cannot use an old fencing token to overwrite the current task state.

The fencing token protects AgentHub's task row. It cannot automatically fence arbitrary external side effects. Connectors performing external writes need idempotency keys or downstream fencing support.

## 6. Lease expiry and recovery boundary

This increment deliberately does not reassign expired RUNNING tasks. A lease expiry makes heartbeat and completion fail closed. The next increment must persist checkpoints and define a safe recovery policy before an expired task is assigned to another Worker.

Until checkpoint/recovery exists, expired RUNNING tasks require operational inspection rather than automatic restart. Replaying a task from its beginning could duplicate external side effects.

## 7. Transaction and event semantics

- Claim update + TASK_CLAIMED event are atomic.
- Terminal update + TASK_SUCCEEDED/TASK_FAILED/TASK_CANCELLED event are atomic.
- Heartbeat is a conditional UPDATE only; it does not write task events.
- PostgreSQL `clock_timestamp()` is the authoritative wall-clock time source for lease creation, renewal, and expiry comparisons. Do not use `NOW()` for lease validity because it is fixed at transaction start.
- Worker identity is a service identity, never a user-supplied task field.

## 8. Tests

Use a real PostgreSQL service to verify:
- concurrent Workers claim different tasks (or only one claim for one task);
- successful claim increments attempt, version and fencing token;
- only the current Worker/token can heartbeat;
- expired leases cannot heartbeat or complete;
- stale tokens cannot complete tasks;
- a cancellation request is acknowledged by a Worker as CANCELLED;
- failed conditional writes produce no state or event changes.


## 9. Implementation boundary

Implemented:
- PostgreSQL atomic claim of one PENDING task.
- Monotonic fencing token on each claim.
- Conditional heartbeat using database time.
- Fenced terminal success/failure/cancellation writes.
- Atomic task event insertion for claim and terminal transition.
- In-memory repository tests and PostgreSQL concurrency/expiry tests.

Not implemented yet:
- A long-running Worker process/poll loop.
- Reassignment/reclaim of expired RUNNING tasks.
- Automatic checkpoint-based task restore.
- Skill/Graph execution or connector side-effect idempotency.

An expired task deliberately stays RUNNING until a checkpoint-aware recovery policy is implemented. The Worker is not permitted to revive an expired lease or finish with an expired token.


## 10. Checkpoint interaction

A Worker may persist and read execution snapshots while holding its current lease. The checkpoint repository revalidates RUNNING state, owner, fencing token, and wall-clock lease validity at the database write/read boundary. Checkpoints are append-only and monotonically sequenced within an attempt.

The checkpoint contract is documented in [Task Checkpoint Design](task-checkpoints.md). Persisting a checkpoint does not authorize expired-lease reassignment. A Tool Execution Ledger and explicit treatment of UNKNOWN external side-effect outcomes are required before automatic replay.
