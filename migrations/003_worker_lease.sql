ALTER TABLE agent_tasks
    ADD COLUMN IF NOT EXISTS lease_owner TEXT,
    ADD COLUMN IF NOT EXISTS lease_expires_at TIMESTAMPTZ,
    ADD COLUMN IF NOT EXISTS fencing_token BIGINT NOT NULL DEFAULT 0
        CHECK (fencing_token >= 0);

CREATE INDEX IF NOT EXISTS idx_agent_tasks_pending_claim
    ON agent_tasks (created_at, id)
    WHERE state = 'PENDING' AND cancel_requested_at IS NULL;

CREATE INDEX IF NOT EXISTS idx_agent_tasks_expired_lease
    ON agent_tasks (lease_expires_at)
    WHERE state = 'RUNNING';
