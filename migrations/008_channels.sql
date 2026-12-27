-- Channel layer: conversations shared by Web Chat and (phase 2) Feishu.
-- Approvals live here (not Redis) so approval state and task checkpoints
-- share one transactional store; expiry is judged at read time
-- (fail-closed), no sweeper required.

CREATE TABLE IF NOT EXISTS conversations (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id TEXT NOT NULL,
    user_id TEXT NOT NULL,
    channel TEXT NOT NULL CHECK (channel IN ('web', 'feishu')),
    channel_conversation_key TEXT,
    title TEXT NOT NULL DEFAULT '',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_conversations_owner_created
    ON conversations (tenant_id, user_id, created_at DESC);

CREATE UNIQUE INDEX IF NOT EXISTS idx_conversations_channel_key
    ON conversations (channel, channel_conversation_key)
    WHERE channel_conversation_key IS NOT NULL;

CREATE TABLE IF NOT EXISTS messages (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    conversation_id UUID NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    tenant_id TEXT NOT NULL,
    user_id TEXT NOT NULL,
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant', 'system', 'tool')),
    content TEXT NOT NULL,
    channel_message_id TEXT,
    task_id UUID REFERENCES agent_tasks(id) ON DELETE SET NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp()
);

-- Channel redelivery dedup: one row per (conversation, channel message).
CREATE UNIQUE INDEX IF NOT EXISTS idx_messages_channel_dedup
    ON messages (conversation_id, channel_message_id)
    WHERE channel_message_id IS NOT NULL;

CREATE INDEX IF NOT EXISTS idx_messages_conversation_created
    ON messages (conversation_id, created_at, id);

CREATE TABLE IF NOT EXISTS channel_identities (
    channel TEXT NOT NULL,
    external_id TEXT NOT NULL,
    tenant_id TEXT NOT NULL,
    user_id TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (channel, external_id)
);

CREATE TABLE IF NOT EXISTS approvals (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    conversation_id UUID REFERENCES conversations(id) ON DELETE SET NULL,
    tenant_id TEXT NOT NULL,
    user_id TEXT NOT NULL,
    initiator_external_id TEXT,
    token_hash TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending'
        CHECK (status IN ('pending', 'approved', 'rejected', 'expired', 'consumed')),
    proposal JSONB NOT NULL DEFAULT '{}'::jsonb,
    expires_at TIMESTAMPTZ NOT NULL,
    decided_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_approvals_owner_created
    ON approvals (tenant_id, user_id, created_at DESC);

CREATE INDEX IF NOT EXISTS idx_approvals_conversation
    ON approvals (conversation_id, created_at DESC);
