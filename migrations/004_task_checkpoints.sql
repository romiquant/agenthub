CREATE TABLE IF NOT EXISTS agent_task_checkpoints (
    id BIGSERIAL PRIMARY KEY,
    task_id UUID NOT NULL REFERENCES agent_tasks(id) ON DELETE CASCADE,
    tenant_id TEXT NOT NULL,
    user_id TEXT NOT NULL,
    attempt INTEGER NOT NULL CHECK (attempt >= 1),
    sequence BIGINT NOT NULL CHECK (sequence >= 1),
    worker_id TEXT NOT NULL,
    fencing_token BIGINT NOT NULL CHECK (fencing_token >= 1),
    checkpoint_type TEXT NOT NULL,
    schema_version INTEGER NOT NULL CHECK (schema_version >= 1),
    payload JSONB NOT NULL CHECK (jsonb_typeof(payload) = 'object'),
    created_at TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp(),
    UNIQUE (task_id, attempt, sequence)
);

CREATE INDEX IF NOT EXISTS idx_agent_task_checkpoints_latest
    ON agent_task_checkpoints (task_id, attempt DESC, sequence DESC);

CREATE INDEX IF NOT EXISTS idx_agent_task_checkpoints_owner
    ON agent_task_checkpoints (tenant_id, user_id, created_at DESC);
