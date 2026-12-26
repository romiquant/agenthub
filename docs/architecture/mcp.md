# MCP (Model Context Protocol) Design

- Project: AgentHub
- Module: `app/mcp/`
- Version: 0.1
- Status: Implemented (tools only)

## 1. Purpose

MCP is the standard protocol for exposing tools to LLM clients and for
consuming tools from external servers. AgentHub implements both directions
without adding dependencies:

- **Server** (`app/mcp/server.py`): expose AgentHub's registered tools to
  external MCP clients (Claude Code, Cursor, other agents) over stdio or,
  via the host's HTTP layer, streamable HTTP.
- **Client** (`app/mcp/client.py`): connect to external MCP servers over
  stdio (subprocess) or HTTP.
- **Adapter** (`app/mcp/adapter.py`): register an external server's tools
  into the `ConnectorRegistry`, so they pass through the same allow-list,
  permission, validation, and Tool Execution Ledger path as native
  connector tools.

The official `mcp` Python SDK was deliberately not adopted: the tools
subset of the protocol is small, the project already depends on `httpx`
and Pydantic, and a hand-rolled implementation keeps the security boundary
(execution injection, error sanitization) explicit and auditable instead of
hidden inside a framework's session machinery. The trade-off is that
resources, prompts, sampling, roots, and elicitation are out of scope (see
§7).

## 2. Protocol versions

Supported revisions: **2025-03-26** (current) and **2024-11-05**. Both share
the `initialize` / `tools/list` / `tools/call` shape implemented here.

Negotiation follows the spec: the client proposes `protocolVersion` in
`initialize`; the server echoes it when supported, otherwise answers with
its latest supported version (2025-03-26) and the client decides whether to
proceed. The client symmetrically rejects a negotiated version it does not
support. `tools/list` and `tools/call` before `initialize` fail with
JSON-RPC error `-32002` (server not initialized); `ping` is always allowed;
notifications (no `id`) never produce a response and never execute tools.

JSON-RPC error codes: `-32700` parse error, `-32600` invalid request,
`-32601` method not found, `-32602` invalid params (including unknown /
not-allow-listed / permission-denied tools, deliberately
indistinguishable), `-32002` not initialized. Tool-level failures are
**not** JSON-RPC errors: they return a result with `isError: true`, per
spec, so the calling model can react.

## 3. Server

```python
server = McpServer(
    registry,                       # ConnectorRegistry
    execute_tool=host_execute,      # (tool_name, arguments, tool_call_id) -> dict
    allowed_tools={"github.get_file"},
    allowed_permissions={ToolPermission.READ},
)
response = server.handle_message(payload)   # dict -> dict | None
run_stdio(server)                            # newline-delimited JSON loop
```

`McpServer` holds per-session state (initialization, negotiated version),
so create one instance per stdio process or HTTP session; do not share one
instance across clients. `handle_message` is transport-agnostic: the host
wires it to stdio via `run_stdio`, or to an HTTP route for streamable HTTP
(the host owns auth, session headers, and SSE framing on that path).

`tools/list` returns only tools that pass **both** filters —
`allowed_tools` (default: all registered) and `allowed_permissions`
(default: `{READ}` only) — with `inputSchema` generated from each tool's
Pydantic `arguments_model`. `tools/call` re-checks both filters, validates
arguments against the model (validation errors are sanitized: the offending
input is never echoed back), then delegates to `execute_tool` with a fresh
`tool_call_id` (UUID). Success returns `content` (text JSON) plus
`structuredContent` and `isError: false`.

## 4. Security boundary

The server never executes a tool itself and never touches credentials. The
injected `execute_tool` callback is the single execution path, and the host
must wire it to the same router used internally — permission check, Tool
Execution Ledger begin/complete, idempotency/reconciliation — so an
MCP-originated call is indistinguishable in the ledger from an internal
one. The `tool_call_id` generated per call exists for that ledger entry.

Error shaping is part of the boundary:

- `ConnectorExecutionError` surfaces only its `code` and `outcome`
  (`FAILED`/`UNKNOWN`) — both are platform contract, safe to expose.
- Any other exception becomes a generic `tool_execution_failed` result; the
  original exception is logged server-side only. Internal exception text
  (which may embed credentials or provider payloads) never reaches the
  client.
- Unknown, not-allow-listed, and permission-denied tools return the same
  `-32602 Unknown tool` error, so clients cannot probe what exists.

On the client side, `HttpMcpClient` uses `httpx` with `trust_env=False` so
endpoints and bearer tokens are never silently routed through
`HTTP_PROXY`-style environment settings; HTTP error bodies are not surfaced
(status only). `StdioMcpClient` takes an argv sequence and executes it
directly — never through a shell — and inherits stderr (where MCP servers
log) instead of piping it, avoiding pipe-buffer deadlocks.

## 5. Client

```python
with StdioMcpClient(["uvx", "some-mcp-server"]) as client:
    tools = client.list_tools()
    result = client.call_tool("search", {"query": "agenthub"})

client = HttpMcpClient("https://mcp.example.com/mcp",
                       headers={"Authorization": "Bearer ..."})
```

`McpClient` runs over any transport implementing
`send(payload) -> dict | None`; the two bundled transports are stdio and
HTTP. `initialize` is lazy (first use) or explicit. `list_tools` follows
`nextCursor` pagination. `call_tool` prefers `structuredContent`, falls
back to parsing the first text block as JSON (non-object JSON wraps as
`{"result": ...}`, plain text as `{"text": ...}`), and raises:

- `McpToolError` — the tool ran and reported `isError: true` (carries the
  remote error `code` when the server provided one);
- `McpProtocolError` — JSON-RPC error response; the tool did not execute;
- `McpTransportError` — delivery/response failure; execution is unknown.

The HTTP transport accepts plain-JSON and `text/event-stream` responses and
echoes the `Mcp-Session-Id` header. The stdio transport skips server
notifications while awaiting a response and rejects server-initiated
requests (sampling/roots/elicitation) with `-32601`. `close()` terminates
the subprocess (stdin close → SIGTERM → SIGKILL escalation) or the HTTP
client; both clients are context managers.

## 6. Adapter: external tools as connector tools

```python
names = register_mcp_tools(
    client, registry,
    connector_name="remote-search",
    permission=ToolPermission.READ,          # host decides, not the server
    side_effect=ToolSideEffect.READ_ONLY,
    name_prefix="remote.",
)
```

Permission and side-effect class come from host configuration, never from
the remote server's self-description — a server must not be able to
downgrade its own write tools to READ. The executor forwards validated
arguments via `client.call_tool` and maps errors onto the ledger contract:
`McpToolError`/`McpProtocolError` → `ConnectorExecutionError(FAILED)`,
`McpTransportError` → `ConnectorExecutionError(UNKNOWN)` (may have
executed; reconcile, don't blindly retry). Remote error codes are
sanitized against a strict pattern before entering the ledger. Tenant/user
context is not forwarded to the remote server.

### Dynamic argument models

Each tool's `inputSchema` becomes a generated Pydantic model
(`build_arguments_model`). Supported: object properties, `required`,
`enum` (→ `Literal`), `default`, string/integer/number/boolean/array/
object/null, nested objects, `anyOf`/`oneOf` unions, `["string", "null"]`
type lists, local `$ref` (`#/$defs/...`, as emitted by FastMCP/Pydantic
servers), and basic constraints (`minimum`/`maximum`/exclusive bounds,
`minLength`/`maxLength`/`pattern`, `minItems`/`maxItems`). Property names
that are not valid Python identifiers (e.g. `user-name`) become aliased
fields; serialization restores the original names and omits unset
optionals (`exclude_none`), since remote servers commonly reject explicit
nulls. Extra properties are allowed unless the schema sets
`additionalProperties: false`.

Degradation: schemas beyond the supported subset — `allOf`, `not`,
conditionals, `patternProperties`, external or recursive `$ref`, nesting
deeper than 8 levels — degrade to a `dict[str, Any]` field (or `Any` inside
unions). The field still accepts the value; validation responsibility
shifts to the remote server, which remains authoritative either way.

## 7. Limitations

- **Tools only.** No resources, prompts, sampling, roots, elicitation, or
  `tools/list_changed` notifications (`listChanged: false`).
- **No OAuth flow** for HTTP servers; static headers only. Token refresh
  and discovery are the host's concern.
- **HTTP server side is host-wired.** `McpServer.handle_message` is the
  core; session management, SSE streaming of server-initiated messages,
  and HTTP auth belong to the integrating route. The client-side SSE
  support parses a complete response body rather than streaming
  incrementally.
- **Synchronous client.** Requests are serialized per client (a lock);
  concurrent calls need separate clients (and, for stdio, separate
  subprocesses). No request timeout on stdio reads — a hung server blocks
  the caller; HTTP has a configurable timeout (default 30s).
- **Schema degradation** as described in §6; generated models are an
  approximation of the remote contract, not a proof.
- Batch JSON-RPC arrays are answered element-wise by `run_stdio` for
  pre-2025-03-26 clients, but the client never sends batches.
