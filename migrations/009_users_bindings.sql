-- Identity layer: users + channel binding codes.
--
-- Multi-user, single-company deployment: tenant_id stays as the data
-- isolation boundary (default single tenant), but there are deliberately
-- no tenants/memberships tables. users.id is the stable subject id that
-- already travels in JWT `sub` and channel_identities.user_id (TEXT), so
-- existing rows keep working: identities are backfilled into users below
-- before the foreign key is added.

CREATE TABLE IF NOT EXISTS users (
    id TEXT NOT NULL,
    tenant_id TEXT NOT NULL,
    display_name TEXT NOT NULL DEFAULT '',
    role TEXT NOT NULL DEFAULT 'member'
        CHECK (role IN ('admin', 'member', 'viewer')),
    status TEXT NOT NULL DEFAULT 'active'
        CHECK (status IN ('active', 'disabled')),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (tenant_id, id)
);

-- Backfill: any pre-existing channel identity implies a user existed.
INSERT INTO users (id, tenant_id)
SELECT DISTINCT user_id, tenant_id FROM channel_identities
ON CONFLICT (tenant_id, id) DO NOTHING;

DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM pg_constraint
        WHERE conname = 'channel_identities_user_fk'
    ) THEN
        ALTER TABLE channel_identities
            ADD CONSTRAINT channel_identities_user_fk
            FOREIGN KEY (tenant_id, user_id)
            REFERENCES users (tenant_id, id) ON DELETE CASCADE;
    END IF;
END $$;

-- One-time channel binding codes: only the sha256 is stored, short TTL,
-- single use (used_at CAS), bound to the issuing user.
CREATE TABLE IF NOT EXISTS binding_codes (
    code_hash TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    user_id TEXT NOT NULL,
    channel TEXT NOT NULL DEFAULT 'feishu',
    expires_at TIMESTAMPTZ NOT NULL,
    used_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    FOREIGN KEY (tenant_id, user_id)
        REFERENCES users (tenant_id, id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_binding_codes_user
    ON binding_codes (tenant_id, user_id, created_at DESC);
