# Tool Execution Ledger Design

- Project: AgentHub
- Module: Agent Runtime / Tool Execution
- Version: 0.1
- Status: Design and persistence baseline
- Database: PostgreSQL 16

## 1. Problem

A checkpoint records where an Agent graph last saved its state. It cannot prove whether an external side effect completed after that checkpoint.

Example:
1. Worker sends "create ticket" to an external system.
2. The external system commits the ticket.
3. The Worker crashes before recording the result or saving the next checkpoint.
4. On restart, the graph still points before the tool node.

Blindly calling the tool again may create a duplicate. The Tool Execution Ledger records the intent before the connector call and records the observed outcome afterward.

## 2. Identity and idempotency

Every logical tool call requires a stable `tool_call_id`, generated from task/graph execution identity and preserved across checkpoint restore and task attempts. It must not be a random ID generated anew on each retry.

The caller also supplies:
- `tool_name`;
- `idempotency_key`, stable for the same logical operation;
- `side_effect_class`: `READ_ONLY`, `IDEMPOTENT_WRITE`, or `NON_IDEMPOTENT_WRITE`;
- `idempotency_supported`: whether the downstream connector/API actually honors the key;
- a SHA-256 request fingerprint. The raw tool input is not stored in the ledger by default.

Unique constraints:
- `(task_id, tool_call_id)`;
- `(task_id, idempotency_key)`.

A repeated tool_call_id with a different tool name, idempotency key, side-effect class, or request fingerprint is a conflict. Do not reuse a key for a different request.

## 3. State machine

| State | Meaning | May connector call execute automatically? |
|---|---|---|
| STARTED | Intent durably recorded; external outcome not yet persisted | Only the caller that created the record receives EXECUTE |
| SUCCEEDED | Result durably recorded | No; return cached result |
| FAILED | Connector outcome is known to have failed without applying the side effect | No automatic retry in this version |
| UNKNOWN | Request may have reached the external system, but outcome is not known | Never blindly retry |

A `STARTED` record from an earlier Worker attempt is converted to `UNKNOWN` when a later valid attempt encounters it. This marks the uncertainty; it does not resolve whether the external action happened.

## 4. Write protocol

### Begin before calling the connector

`begin_call(task_id, worker_id, fencing_token, tool_call_id, tool_name, idempotency_key, side_effect_class, idempotency_supported, request_fingerprint)`

Within one PostgreSQL transaction:
1. Lock and validate the task lease (RUNNING, owner, fencing token, not expired).
2. Lock the existing ledger row for `(task_id, tool_call_id)`.
3. If absent, insert STARTED with the current attempt/worker/fencing token; return `EXECUTE`.
4. If SUCCEEDED and the fingerprint matches, return `CACHED_RESULT` with the stored result; do not call the connector.
5. If STARTED from an older attempt, mark UNKNOWN and return `RECONCILIATION_REQUIRED`.
6. If STARTED in the same attempt, or FAILED/UNKNOWN, return `RECONCILIATION_REQUIRED`; do not dispatch another side effect.
7. On any identity/fingerprint mismatch, return a conflict and make no external call.

Only an `EXECUTE` decision authorizes the caller to invoke the connector.

### Complete after connector response

`complete_call(..., outcome, result, error)`, where outcome is SUCCEEDED, FAILED, or UNKNOWN.

The update must match:
- the current RUNNING task lease and fencing token;
- the ledger row's original worker and fencing token;
- status STARTED.

The result/error and terminal ledger status commit in one transaction. A stale worker cannot record a result after losing its lease.

The connector adapter must distinguish:
- a definite failure known not to have applied the side effect -> FAILED;
- a timeout/disconnect/ambiguous response where the operation may have applied -> UNKNOWN.

Do not convert every exception into FAILED. Unknown outcome is a first-class state.

## 5. Recovery rules

- SUCCEEDED: reuse the stored result; never reissue the connector call.
- FAILED: keep the failure visible. A retry policy may be added later for connector operations with a proven safe retry contract.
- UNKNOWN: reconcile with the external system using a lookup/read operation or require an explicit human decision. If the external API supports idempotency keys, a future retry path must reuse the exact same key and verify its semantics.
- STARTED from an older attempt: convert to UNKNOWN before any further action.

A checkpoint and ledger entry must be read together by the resumed executor. A checkpoint pointing before a tool call plus a SUCCEEDED ledger row means reuse the stored result and continue after the node. An UNKNOWN row must pause recovery rather than repeat the side effect.

## 6. Security and data minimization

- The ledger stores request fingerprint, tool identity, idempotency metadata, and result/error JSON; it does not store raw request arguments by default.
- Connector adapters must redact credentials and sensitive payload fields from result/error before persistence. The current ledger also rejects common credential field names/patterns and caps each persisted result/error object at 1 MiB; this is defense in depth, not complete DLP.
- All operations are guarded by the current Worker lease/fencing token.
- Tenant/user identity is copied from the task row, never accepted from tool output or request JSON.
- Retention and hard-delete policy must cover the ledger because results may contain sensitive business data.

## 7. Current implementation boundary

The first implementation provides the database ledger and internal Worker repository methods for begin/complete. It does not execute Connectors, implement a retry UI, reconcile with external systems, or automatically reclaim expired RUNNING tasks. It does not claim exactly-once behavior for external side effects.

A downstream idempotency key reduces duplicate risk only when the external provider guarantees that the key is honored for the relevant operation and retention window.

## 8. Tests

- First begin returns EXECUTE and creates exactly one STARTED record.
- Duplicate begin in the same attempt returns RECONCILIATION_REQUIRED.
- SUCCEEDED duplicate begin returns CACHED_RESULT and does not create another row.
- Older-attempt STARTED becomes UNKNOWN and is not reissued.
- Request fingerprint/idempotency key mismatch is rejected.
- Only the current Worker/fencing token can complete the record.
- A stale/expired Worker cannot begin or complete.
- UNKNOWN remains non-retryable by default.
- Concurrent begin calls for the same task/tool_call_id create one ledger record.
