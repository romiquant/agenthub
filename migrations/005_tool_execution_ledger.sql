CREATE TABLE IF NOT EXISTS agent_tool_executions (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    task_id UUID NOT NULL REFERENCES agent_tasks(id) ON DELETE CASCADE,
    tenant_id TEXT NOT NULL,
    user_id TEXT NOT NULL,
    tool_call_id TEXT NOT NULL CHECK (length(tool_call_id) BETWEEN 1 AND 256),
    tool_name TEXT NOT NULL CHECK (length(tool_name) BETWEEN 1 AND 256),
    idempotency_key TEXT NOT NULL CHECK (length(idempotency_key) BETWEEN 1 AND 512),
    side_effect_class TEXT NOT NULL
        CHECK (side_effect_class IN ('READ_ONLY', 'IDEMPOTENT_WRITE', 'NON_IDEMPOTENT_WRITE')),
    idempotency_supported BOOLEAN NOT NULL DEFAULT FALSE,
    request_fingerprint CHAR(64) NOT NULL,
    status TEXT NOT NULL
        CHECK (status IN ('STARTED', 'SUCCEEDED', 'FAILED', 'UNKNOWN')),
    attempt INTEGER NOT NULL CHECK (attempt >= 1),
    worker_id TEXT NOT NULL,
    fencing_token BIGINT NOT NULL CHECK (fencing_token >= 1),
    result JSONB,
    error JSONB,
    started_at TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp(),
    finished_at TIMESTAMPTZ,
    UNIQUE (task_id, tool_call_id),
    UNIQUE (task_id, idempotency_key)
);

CREATE INDEX IF NOT EXISTS idx_agent_tool_executions_task_status
    ON agent_tool_executions (task_id, status, attempt DESC);

CREATE INDEX IF NOT EXISTS idx_agent_tool_executions_owner_created
    ON agent_tool_executions (tenant_id, user_id, started_at DESC);
