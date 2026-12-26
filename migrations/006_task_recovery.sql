ALTER TABLE agent_tasks
    ADD COLUMN IF NOT EXISTS max_attempts INTEGER NOT NULL DEFAULT 3
        CHECK (max_attempts BETWEEN 1 AND 10),
    ADD COLUMN IF NOT EXISTS available_at TIMESTAMPTZ NOT NULL DEFAULT NOW();

CREATE INDEX IF NOT EXISTS idx_agent_tasks_pending_available
    ON agent_tasks (available_at, created_at, id)
    WHERE state = 'PENDING' AND cancel_requested_at IS NULL;
