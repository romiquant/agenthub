# Channel layer: Web Chat + Feishu

Channels are adapters. They render and deliver; they contain no agent
logic. All orchestration, governance, approval state and history live
behind the Conversation Service (`app/channels/`), shared by every
channel.

```
Streamlit Web UI ──HTTP/SSE──┐
                             ├─ Conversation Service ─ Agent task system
Feishu adapter (one bot) ───┘        │
                              approvals / messages / identities (Postgres)
```

## Web Chat (phase 1, implemented)

- Frontend: `webui/app.py` (Streamlit, optional `webui` extra). It only
  calls the HTTP API / SSE stream and must never import `app.*`.
  Streamlit is a rendering choice, not an architecture commitment: the
  API contract below is the product surface, any frontend can replace it.
- API:
  - `POST /api/v1/conversations`, `GET /api/v1/conversations`
  - `GET /api/v1/conversations/{id}/messages` (history, paginated)
  - `POST /api/v1/conversations/{id}/messages` — persists the user
    message and starts one agent task; channel redelivery dedups on
    `channel_message_id` and starts no second task.
  - `GET /api/v1/conversations/{id}/events?task_id=...` — SSE stream:
    `token`, `tool_start`, `tool_end`, `approval_required`, `done`,
    `error`. Event ids are deterministic; resume with the
    `Last-Event-ID` header or `?since=<event id>` and already-sent
    events (including `done`) are not repeated.
  - `POST /api/v1/approvals`, `POST /api/v1/approvals/{id}/decision`
- The assistant reply is written back into the conversation when the
  task reaches a terminal state, idempotently.

## Approvals (channel-independent, fail-closed)

One-time token, sha256 at rest, plaintext returned once at creation to
travel in the card/button. Bound to the initiator; expiry (24h) judged
at decision time; exactly one decision ever takes effect
(`pending → approved/rejected/expired → consumed`). Wrong token,
non-initiator actor, expiry, or replay all refuse with zero writes
beyond the expiry marker. The same proposal can be decided from Web or
Feishu; the token guarantees only one decision lands.

## Data model

Migration `008_channels.sql`: `conversations`, `messages`
(dedup unique key on `(conversation_id, channel_message_id)`),
`channel_identities` (external id → tenant/user), `approvals`.
Approvals live in PostgreSQL with task checkpoints — one transactional
store, no Redis, no sweeper (expiry is read-time fail-closed).
Tenant/user scoping is enforced in every query; cross-tenant access is
404, indistinguishable from missing.

## Identity model (phase 2, implemented)

Multi-user, single-company: `tenant_id` stays as the data-isolation
boundary (one default tenant), with no tenants/memberships tables.
Migration `009_users_bindings.sql` adds `users`
(id = JWT `sub`, tenant_id, display_name, role admin/member/viewer,
status active/disabled) and `binding_codes`; pre-existing
`channel_identities` rows are backfilled into `users` before the FK
`(tenant_id, user_id) -> users` is added, so phase-1 data keeps working.

- Channel/user/binding APIs resolve the JWT subject against `users`:
  unknown or disabled users are refused (403), role comes from the
  record, never from the token claim. Web Chat must name its user —
  no anonymous conversation. `AUTH_AUTO_PROVISION_USERS=true` (dev
  only) creates a member record on first sight; production provisions
  via admin API / IdP sync. Bootstrap: with an empty users table the
  first caller may create only their own admin record.
- Roles: viewer is read-only (no conversation create, no message, no
  approval decision), member converses and approves own proposals,
  admin manages users and bindings.
- API: `GET /users/me`, `POST|GET /users`, `PATCH /users/{id}` (admin),
  `POST /bindings/code`, `POST /bindings/feishu`, `GET /bindings`,
  `DELETE /bindings/{channel}/{external_id}`,
  `POST /bindings/admin` (admin pre-bind).

## Binding flow

One Feishu bot serves everyone; identity is the sender's open_id bound
to a user. A logged-in user issues a one-time code on Web
(`AH-XXXXXXXX`, 10-minute TTL, sha256 at rest, single-use CAS), then
DMs it to the bot; the adapter redeems it and binds
`open_id <-> user_id`. Admins may pre-bind employee open_ids directly.
Binding an open_id already owned by someone else conflicts (409) and
never overwrites. Unbound senders get binding instructions and no task
is created — there is no guest identity.

## Feishu adapter (phase 2, implemented)

`app/channels/feishu.py` is SDK-free core logic (event parsing, card
construction, delivery protocol) testable with a fake client;
`app/channels/feishu_worker.py` is the independent long-connection
process (`python -m app.channels.feishu_worker`, optional `feishu`
extra = lark-oapi, imported lazily with a clear error when missing).
Config: `FEISHU_APP_ID` / `FEISHU_APP_SECRET` / `FEISHU_BOT_OPEN_ID`
from deployment environment only.

- `im.message.receive_v1`: group chats require an @mention of the bot,
  DMs pass through; text/post extracted, image/file ignored.
- Bound sender → Conversation Service message (message_id dedup,
  per chat+sender serialization), "排查中" ack, then a conclusion card
  (结论/证据/建议) when the task finishes.
- Approval cards carry diff/proposal preview + confirm/reject buttons;
  button values contain only `approval_id` + one-time token.
  `card.action.trigger` decides through the same fail-closed approval
  state machine: clicker must resolve to the owner and, when recorded,
  be the initiator open_id.
