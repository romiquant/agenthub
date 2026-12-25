# Connector Runtime and Tool Router Design

- Project: AgentHub
- Module: Connector Runtime
- Version: 0.1
- Status: Design baseline

## 1. Purpose

Connectors integrate external systems and expose a small set of typed tools to Skills and Agent Runtime. The Connector Runtime standardizes discovery, input validation, authorization, execution, timeout/error mapping, audit, and side-effect tracking.

This milestone is not a general plugin marketplace or arbitrary code loader. Connectors are trusted Python implementations registered explicitly by the application.

## 2. Core model

### Connector
A Connector owns:
- External API client and credential configuration.
- One or more tool implementations.
- Service-specific request/response mapping.
- Provider error classification.
- Redaction of sensitive request/response fields.

Credentials are injected at runtime and never supplied by task input or LLM tool arguments.

### Tool
A Tool definition includes:
- Stable name, e.g. `github.get_file`.
- Description.
- Pydantic input model.
- Permission class: READ, WRITE, ADMIN.
- Side-effect class: READ_ONLY, IDEMPOTENT_WRITE, NON_IDEMPOTENT_WRITE.
- Whether the downstream provider guarantees idempotency-key support.

### Tool Router
The router:
1. Resolves only registered tool names (no dynamic import).
2. Checks that the active Skill/runtime capability allow-list includes the tool name and separately grants the Tool permission class (READ/WRITE/ADMIN). Both checks are enforced before ledger access.
3. Validates input with the tool's Pydantic model.
4. Calls WorkerExecutionContext.begin_tool_call before dispatch.
5. Dispatches only when the ledger returns EXECUTE.
6. Returns a stored result for CACHED_RESULT.
7. Stops when the ledger returns RECONCILIATION_REQUIRED.
8. Persists SUCCEEDED/FAILED/UNKNOWN through the ledger.

The model can suggest a tool call and its arguments; it cannot grant itself permissions or choose credentials. The allowed tool names and permission classes come from trusted server-side Skill registration.

## 3. Authorization

Authorization is a conjunction of:
- The task's authenticated tenant/user identity.
- The server-side Skill capability allow-list.
- Connector-specific resource allow-lists and scopes.
- Tool permission class.

Task input and LLM output are untrusted. They cannot add allowed tools, repository names, OAuth scopes, or credentials.

The first GitHub Connector is read-only and requires a server-configured repository allow-list. A deployment-level token may be configured for authenticated API access, but is not returned to the model or written to the ledger. This first version is a single-workspace trust boundary: the allow-list and token are shared by the deployment, not independently authorized per tenant/user. Do not expose private repositories to multiple tenants until a Credential Vault/installation integration supplies per-tenant credentials and repository grants.

## 4. Initial GitHub Connector

Expose two initial tools:

| Tool | Permission | Side effect | Input |
|---|---|---|---|
| `github.get_repository` | READ | READ_ONLY | `repository: owner/name` |
| `github.get_file` | READ | READ_ONLY | `repository: owner/name, path` |

Constraints:
- Fixed GitHub API host; no user-provided base URL.
- Repository must be in `GITHUB_ALLOWED_REPOSITORIES`.
- Reject absolute paths, parent traversal, and malformed repository identifiers.
- GitHub API response size capped at 2 MiB; decoded file content capped at 900,000 bytes to leave JSON metadata headroom in the 1 MiB Tool Ledger result limit.
- API timeout is bounded.
- No arbitrary raw HTTP tool is exposed.
- No write endpoints, workflow dispatch, Actions secrets, or repository administration operations are exposed.

## 5. Tool Execution Ledger integration

All tool invocations go through the ledger, including read-only calls for consistent traceability:
- EXECUTE: caller may invoke the connector once.
- CACHED_RESULT: return the persisted prior successful result.
- RECONCILIATION_REQUIRED: do not dispatch. For a read-only tool, a future policy may safely retry under an explicit read-retry rule; the first version remains conservative.
- Connector reports known failure -> persist FAILED.
- Timeout/disconnect or ambiguous provider response -> persist UNKNOWN.

A failed ledger write after a provider may have applied a side effect leaves the call STARTED. On a later attempt, the ledger converts it to UNKNOWN. Non-idempotent writes must never be blindly replayed.

## 6. Error contract

Connector adapter errors expose stable fields:
- `code`: machine-readable code.
- `outcome`: FAILED or UNKNOWN.
- `retryable`: informational only; not sufficient to authorize a retry.
- `message`: sanitized, bounded message.

The Tool Router must not persist raw HTTP response bodies, authorization headers, stack traces, or tokens. Tool results are bounded and credential-screened by the ledger.

## 7. Initial implementation boundary

The first implementation provides:
- Typed Tool definitions and Pydantic validation.
- Explicit ConnectorRegistry.
- ToolRouter with tool-name allow-list and separate permission-class checks.
- GitHub read-only repository/file tools.
- Settings-based Connector factory; an empty repository allow-list registers no GitHub tools.
- Ledger integration for begin/cache/reconciliation/complete.
- Unit tests using mocked HTTP responses.

Not included:
- OAuth installation flow or credential vault.
- MCP client/server transport.
- Browser/Computer Use.
- Connector marketplace UI.
- Generic dynamic plugin loading.
- Write-capable GitHub tools or other connectors.

## 8. Tests

- Unregistered tools are rejected.
- Tools outside the Skill tool-name allow-list or without an explicit permission-class grant are rejected before ledger/connector invocation.
- Invalid tool arguments are rejected before ledger/connector calls.
- Repository allow-list and file path traversal are enforced.
- GitHub HTTP requests use a fixed API host and configured credentials.
- Only EXECUTE dispatches; CACHED_RESULT avoids another HTTP request; RECONCILIATION_REQUIRED blocks dispatch.
- Connector timeout maps to UNKNOWN; definite 404/validation errors map to FAILED.
- Token and authorization header never appear in tool result, ledger result, or logs.


## 9. Implementation status

Implemented under `app/connectors`:
- Typed Tool definitions and explicit ConnectorRegistry.
- ToolRouter validates tool name, permission class, and Pydantic arguments before creating a Tool Execution Ledger record.
- Only EXECUTE dispatches a Connector; CACHED_RESULT returns stored output; RECONCILIATION_REQUIRED prevents dispatch.
- GitHub read-only Connector exposes repository metadata and UTF-8 file content for server-allowlisted repositories only.
- GitHub API host is fixed, redirects disabled, timeout and response sizes bounded, path traversal rejected, and token is injected from server configuration.
- Connector factory registers GitHub only when a non-empty `GITHUB_ALLOWED_REPOSITORIES` setting is present.

Not implemented:
- OAuth installation flow or credential vault.
- MCP transport, Browser/Computer Use, Connector marketplace.
- Write-capable GitHub tools or other external connectors.
- A real Code Analysis Skill handler or production Worker process wiring.

Tests use HTTPX MockTransport. They validate request construction and policy paths without making live GitHub API requests.


## 10. Multi-tenant credential boundary

The initial GitHub implementation uses a deployment-level optional `GITHUB_TOKEN` and deployment-level `GITHUB_ALLOWED_REPOSITORIES`. This is suitable only for a single trusted workspace or a controlled development deployment. It is not a tenant-aware GitHub installation model. Before exposing private-repository access to multiple tenants, add an authenticated Credential Vault/installation lookup keyed by tenant and user, repository-level grants, and audit linkage. The current HTTP client must never be selected by a model-provided token or base URL.
