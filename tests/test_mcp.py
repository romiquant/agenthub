import io
import json
import os
import sys
import textwrap
from pathlib import Path
from uuid import uuid4

import httpx
import pytest
from pydantic import BaseModel, ValidationError

from app.connectors.base import (
    ConnectorExecutionContext,
    ConnectorExecutionError,
    ToolDefinition,
    ToolOutcome,
    ToolPermission,
    ToolSideEffect,
)
from app.connectors.registry import ConnectorRegistry
from app.mcp import (
    HttpMcpClient,
    McpClient,
    McpProtocolError,
    McpServer,
    McpToolError,
    McpTransportError,
    StdioMcpClient,
    register_mcp_tools,
    run_stdio,
)
from app.mcp.adapter import build_arguments_model


class EchoArguments(BaseModel):
    message: str
    count: int = 1


class EmptyArguments(BaseModel):
    pass


def context():
    return ConnectorExecutionContext(
        task_id=uuid4(),
        tenant_id="tenant-a",
        user_id="alice",
        attempt=1,
        worker_id="worker-a",
        fencing_token=1,
    )


def make_registry():
    registry = ConnectorRegistry()
    registry.register_tool(
        ToolDefinition(
            name="echo",
            connector="test",
            description="Echo a message",
            arguments_model=EchoArguments,
            permission=ToolPermission.READ,
            side_effect=ToolSideEffect.READ_ONLY,
        ),
        executor=_UnusedExecutor(),
    )
    registry.register_tool(
        ToolDefinition(
            name="write_thing",
            connector="test",
            description="Write something",
            arguments_model=EmptyArguments,
            permission=ToolPermission.WRITE,
            side_effect=ToolSideEffect.IDEMPOTENT_WRITE,
        ),
        executor=_UnusedExecutor(),
    )
    registry.register_tool(
        ToolDefinition(
            name="admin_thing",
            connector="test",
            description="Admin only",
            arguments_model=EmptyArguments,
            permission=ToolPermission.ADMIN,
            side_effect=ToolSideEffect.NON_IDEMPOTENT_WRITE,
        ),
        executor=_UnusedExecutor(),
    )
    return registry


class _UnusedExecutor:
    def invoke(self, arguments, context):
        raise AssertionError("McpServer must execute via the injected callback, not the registry")


class RecordingExecute:
    def __init__(self):
        self.calls = []

    def __call__(self, tool_name, arguments, tool_call_id):
        self.calls.append((tool_name, arguments, tool_call_id))
        if arguments.get("message") == "connector-error":
            raise ConnectorExecutionError("provider_unavailable", ToolOutcome.UNKNOWN)
        if arguments.get("message") == "boom":
            raise RuntimeError("secret-token-must-not-leak")
        return {"echo": arguments}


def make_server(**overrides):
    execute = RecordingExecute()
    kwargs = {
        "registry": make_registry(),
        "execute_tool": execute,
        "allowed_tools": {"echo", "write_thing", "admin_thing"},
        "allowed_permissions": {ToolPermission.READ, ToolPermission.WRITE},
    }
    kwargs.update(overrides)
    return McpServer(**kwargs), execute


def request(method, params=None, request_id=1):
    payload = {"jsonrpc": "2.0", "id": request_id, "method": method}
    if params is not None:
        payload["params"] = params
    return payload


def initialize(server, version="2025-03-26"):
    return server.handle_message(
        request(
            "initialize",
            {
                "protocolVersion": version,
                "capabilities": {},
                "clientInfo": {"name": "test-client", "version": "1.0"},
            },
        )
    )


# -- server: lifecycle --------------------------------------------------------


def test_initialize_negotiates_supported_versions():
    for version in ("2025-03-26", "2024-11-05"):
        server, _ = make_server()
        response = initialize(server, version)
        assert response["id"] == 1
        result = response["result"]
        assert result["protocolVersion"] == version
        assert "tools" in result["capabilities"]
        assert result["serverInfo"]["name"] == "agenthub"
        assert result["serverInfo"]["version"]
        assert server.initialized
        assert server.protocol_version == version


def test_initialize_with_unsupported_version_answers_latest():
    server, _ = make_server()
    response = initialize(server, "1999-01-01")
    assert response["result"]["protocolVersion"] == "2025-03-26"


def test_notifications_return_none():
    server, _ = make_server()
    initialize(server)
    assert server.handle_message({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None
    assert server.handle_message({"jsonrpc": "2.0", "method": "notifications/cancelled"}) is None
    assert server.handle_message({"jsonrpc": "2.0", "method": "notifications/unknown"}) is None


def test_ping():
    server, _ = make_server()
    assert server.handle_message(request("ping"))["result"] == {}
    initialize(server)
    assert server.handle_message(request("ping", request_id="abc"))["id"] == "abc"


def test_tools_list_before_initialize_is_protocol_error():
    server, _ = make_server()
    response = server.handle_message(request("tools/list"))
    assert response["error"]["code"] == -32002
    initialize(server)
    assert "result" in server.handle_message(request("tools/list"))


def test_unknown_method_and_malformed_payload():
    server, _ = make_server()
    initialize(server)
    assert server.handle_message(request("resources/list"))["error"]["code"] == -32601
    assert server.handle_message({"jsonrpc": "2.0", "id": 1})["error"]["code"] == -32600
    assert server.handle_message({"jsonrpc": "1.0", "id": 1, "method": "ping"})["error"][
        "code"
    ] == -32600


# -- server: tools/list filtering ----------------------------------------------


def test_tools_list_filters_by_allowlist_and_permission():
    server, _ = make_server(allowed_tools={"echo", "admin_thing"})
    initialize(server)
    tools = server.handle_message(request("tools/list"))["result"]["tools"]
    # write_thing: not allow-listed. admin_thing: allow-listed but ADMIN not
    # in allowed_permissions. Only echo survives both filters.
    assert [tool["name"] for tool in tools] == ["echo"]
    echo = tools[0]
    assert echo["description"] == "Echo a message"
    schema = echo["inputSchema"]
    assert schema["type"] == "object"
    assert schema["properties"]["message"]["type"] == "string"
    assert schema["required"] == ["message"]


def test_tools_list_defaults_to_read_only():
    server = McpServer(make_registry(), RecordingExecute())
    initialize(server)
    names = [t["name"] for t in server.handle_message(request("tools/list"))["result"]["tools"]]
    assert names == ["echo"]


# -- server: tools/call ----------------------------------------------------------


def test_tools_call_success_shape_and_tool_call_id():
    server, execute = make_server()
    initialize(server)
    response = server.handle_message(
        request("tools/call", {"name": "echo", "arguments": {"message": "hi", "count": 2}})
    )
    result = response["result"]
    assert result["isError"] is False
    assert result["structuredContent"] == {"echo": {"message": "hi", "count": 2}}
    assert json.loads(result["content"][0]["text"]) == result["structuredContent"]
    assert result["content"][0]["type"] == "text"
    [(name, arguments, tool_call_id)] = execute.calls
    assert name == "echo"
    assert arguments == {"message": "hi", "count": 2}
    assert isinstance(tool_call_id, str) and tool_call_id

    server.handle_message(request("tools/call", {"name": "echo", "arguments": {"message": "x"}}))
    assert execute.calls[1][2] != tool_call_id  # unique per call


def test_tools_call_unknown_not_allowlisted_and_permission_denied_look_identical():
    server, execute = make_server(allowed_tools={"echo", "admin_thing"})
    initialize(server)
    for name in ("does_not_exist", "write_thing", "admin_thing"):
        response = server.handle_message(request("tools/call", {"name": name, "arguments": {}}))
        assert response["error"]["code"] == -32602
        assert "result" not in response
    assert execute.calls == []


def test_tools_call_param_validation():
    server, execute = make_server()
    initialize(server)
    bad_params = [
        None,
        {},
        {"arguments": {}},
        {"name": "echo", "arguments": "not-an-object"},
        {"name": "echo", "arguments": {"count": 1}},  # missing required message
        {"name": "echo", "arguments": {"message": "hi", "count": ["secret-input"]}},
    ]
    for params in bad_params:
        response = server.handle_message(request("tools/call", params))
        assert response["error"]["code"] == -32602, params
    assert execute.calls == []
    # Validation errors must not echo the offending input back.
    response = server.handle_message(
        request("tools/call", {"name": "echo", "arguments": {"message": "hi", "count": ["s3cr3t"]}})
    )
    assert "s3cr3t" not in json.dumps(response)


def test_tools_call_connector_error_is_iserror_result():
    server, _ = make_server()
    initialize(server)
    response = server.handle_message(
        request("tools/call", {"name": "echo", "arguments": {"message": "connector-error"}})
    )
    result = response["result"]
    assert result["isError"] is True
    assert result["structuredContent"]["error"] == {
        "code": "provider_unavailable",
        "outcome": "UNKNOWN",
    }


def test_tools_call_unexpected_exception_does_not_leak_details():
    server, _ = make_server()
    initialize(server)
    response = server.handle_message(
        request("tools/call", {"name": "echo", "arguments": {"message": "boom"}})
    )
    assert response["result"]["isError"] is True
    assert "secret-token-must-not-leak" not in json.dumps(response)
    assert "RuntimeError" not in json.dumps(response)


# -- server: stdio transport -----------------------------------------------------


def test_run_stdio_line_protocol_and_parse_error_recovery():
    server, _ = make_server()
    lines = [
        json.dumps(request("initialize", {"protocolVersion": "2024-11-05"}, request_id=1)),
        json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
        "this is not json",
        "",
        json.dumps(request("tools/list", request_id=2)),
        json.dumps(request("ping", request_id=3)),
    ]
    stdout = io.StringIO()
    written = run_stdio(server, stdin=io.StringIO("\n".join(lines) + "\n"), stdout=stdout)
    responses = [json.loads(line) for line in stdout.getvalue().splitlines()]
    assert written == 4  # notification and blank line produce no output
    assert responses[0]["result"]["protocolVersion"] == "2024-11-05"
    assert responses[1]["error"]["code"] == -32700
    assert responses[1]["id"] is None
    assert [t["name"] for t in responses[2]["result"]["tools"]] == ["echo", "write_thing"]
    assert responses[3]["result"] == {}


# -- client: in-memory transport ---------------------------------------------------


class InMemoryTransport:
    def __init__(self, server):
        self.server = server
        self.sent = []

    def send(self, payload):
        self.sent.append(payload)
        return self.server.handle_message(payload)


def test_client_roundtrip_over_in_memory_transport():
    server, execute = make_server()
    transport = InMemoryTransport(server)
    client = McpClient(transport)
    tools = client.list_tools()  # lazy initialize
    assert client.protocol_version == "2025-03-26"
    assert client.server_info["name"] == "agenthub"
    assert [t["name"] for t in tools] == ["echo", "write_thing"]
    methods = [payload["method"] for payload in transport.sent]
    assert methods[:2] == ["initialize", "notifications/initialized"]

    assert client.call_tool("echo", {"message": "hi"}) == {"echo": {"message": "hi"}}
    assert len(execute.calls) == 1


def test_client_tool_error_and_protocol_error():
    server, _ = make_server()
    client = McpClient(InMemoryTransport(server))
    with pytest.raises(McpToolError) as tool_error:
        client.call_tool("echo", {"message": "connector-error"})
    assert tool_error.value.code == "provider_unavailable"
    with pytest.raises(McpProtocolError) as protocol_error:
        client.call_tool("does_not_exist", {})
    assert protocol_error.value.code == -32602


class ScriptedTransport:
    """Returns canned responses keyed by method, for result-shape parsing."""

    def __init__(self, call_result):
        self.call_result = call_result

    def send(self, payload):
        if "id" not in payload:
            return None
        if payload["method"] == "initialize":
            result = {
                "protocolVersion": "2025-03-26",
                "capabilities": {},
                "serverInfo": {"name": "scripted", "version": "0"},
            }
        elif payload["method"] == "tools/call":
            result = self.call_result
        else:
            result = {}
        return {"jsonrpc": "2.0", "id": payload["id"], "result": result}


def test_client_parses_text_content_fallbacks():
    text_json = ScriptedTransport(
        {"content": [{"type": "text", "text": '{"answer": 42}'}], "isError": False}
    )
    assert McpClient(text_json).call_tool("t") == {"answer": 42}

    text_plain = ScriptedTransport(
        {"content": [{"type": "text", "text": "hello"}], "isError": False}
    )
    assert McpClient(text_plain).call_tool("t") == {"text": "hello"}

    structured_wins = ScriptedTransport(
        {
            "content": [{"type": "text", "text": '{"from": "text"}'}],
            "structuredContent": {"from": "structured"},
            "isError": False,
        }
    )
    assert McpClient(structured_wins).call_tool("t") == {"from": "structured"}


def test_client_wraps_transport_failures():
    class ExplodingTransport:
        def send(self, payload):
            raise ConnectionError("connection refused")

    with pytest.raises(McpTransportError):
        McpClient(ExplodingTransport()).list_tools()


# -- client: HTTP transport ---------------------------------------------------------


def test_http_client_headers_session_and_error_status():
    seen = []

    def handler(request):
        seen.append(request)
        payload = json.loads(request.content)
        if "id" not in payload:
            return httpx.Response(202)
        if payload["method"] == "initialize":
            result = {
                "protocolVersion": "2025-03-26",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "remote", "version": "2"},
            }
            return httpx.Response(
                200, json={"jsonrpc": "2.0", "id": payload["id"], "result": result},
                headers={"Mcp-Session-Id": "session-123"},
            )
        if payload["method"] == "tools/call":
            result = {"structuredContent": {"ok": True}, "content": [], "isError": False}
            body = {"jsonrpc": "2.0", "id": payload["id"], "result": result}
            return httpx.Response(200, json=body)
        return httpx.Response(500, text="internal detail")

    client = HttpMcpClient(
        "https://mcp.example.com/mcp",
        headers={"Authorization": "Bearer test-token"},
        transport=httpx.MockTransport(handler),
    )
    try:
        assert client.call_tool("anything", {}) == {"ok": True}
        assert all(r.headers["Authorization"] == "Bearer test-token" for r in seen)
        # Session id from initialize is echoed on subsequent requests.
        assert seen[-1].headers["Mcp-Session-Id"] == "session-123"
        with pytest.raises(McpTransportError) as exc_info:
            client.list_tools()
        assert "500" in str(exc_info.value)
        assert "internal detail" not in str(exc_info.value)
    finally:
        client.close()


def test_http_client_parses_sse_response():
    def handler(request):
        payload = json.loads(request.content)
        if "id" not in payload:
            return httpx.Response(202)
        if payload["method"] == "initialize":
            result = {"protocolVersion": "2025-03-26", "capabilities": {},
                      "serverInfo": {"name": "remote", "version": "2"}}
        else:
            result = {"structuredContent": {"via": "sse"}, "content": [], "isError": False}
        body = (
            'event: message\ndata: {"jsonrpc":"2.0","method":"notifications/progress",'
            '"params":{}}\n\n'
            "event: message\ndata: "
            + json.dumps({"jsonrpc": "2.0", "id": payload["id"], "result": result})
            + "\n\n"
        )
        return httpx.Response(200, text=body, headers={"Content-Type": "text/event-stream"})

    client = HttpMcpClient("https://mcp.example.com/mcp", transport=httpx.MockTransport(handler))
    try:
        assert client.call_tool("anything", {}) == {"via": "sse"}
    finally:
        client.close()


# -- client: stdio subprocess --------------------------------------------------------


ECHO_SERVER_SCRIPT = textwrap.dedent(
    """
    from pydantic import BaseModel

    from app.connectors.base import ToolDefinition, ToolPermission, ToolSideEffect
    from app.connectors.registry import ConnectorRegistry
    from app.mcp.server import McpServer, run_stdio


    class EchoArguments(BaseModel):
        message: str


    class Unused:
        def invoke(self, arguments, context):
            raise AssertionError("unreachable")


    registry = ConnectorRegistry()
    registry.register_tool(
        ToolDefinition(
            name="echo",
            connector="subprocess-test",
            description="Echo a message",
            arguments_model=EchoArguments,
            permission=ToolPermission.READ,
            side_effect=ToolSideEffect.READ_ONLY,
        ),
        executor=Unused(),
    )
    server = McpServer(
        registry,
        execute_tool=lambda name, arguments, tool_call_id: {"echo": arguments["message"]},
        allowed_tools={"echo"},
        allowed_permissions={ToolPermission.READ},
    )
    run_stdio(server)
    """
)


def test_stdio_client_full_chain_with_real_subprocess(tmp_path):
    script = tmp_path / "echo_mcp_server.py"
    script.write_text(ECHO_SERVER_SCRIPT)
    repo_root = Path(__file__).resolve().parents[1]
    env = {**os.environ, "PYTHONPATH": str(repo_root)}
    client = StdioMcpClient([sys.executable, str(script)], env=env, cwd=str(repo_root))
    try:
        result = client.initialize()
        assert result["serverInfo"]["name"] == "agenthub"
        assert [t["name"] for t in client.list_tools()] == ["echo"]
        assert client.call_tool("echo", {"message": "over stdio"}) == {"echo": "over stdio"}
        with pytest.raises(McpProtocolError):
            client.call_tool("nope", {})
    finally:
        client.close()
    assert client.process.poll() is not None
    client.close()  # idempotent
    with pytest.raises(McpTransportError):
        client.call_tool("echo", {"message": "after close"})


def test_stdio_client_rejects_shell_string_command():
    with pytest.raises(ValueError):
        StdioMcpClient("echo hello")


# -- adapter: dynamic argument models -------------------------------------------------


RICH_SCHEMA = {
    "type": "object",
    "properties": {
        "query": {"type": "string", "minLength": 1, "description": "Search text"},
        "limit": {"type": "integer", "minimum": 1, "maximum": 100, "default": 10},
        "ratio": {"type": "number"},
        "verbose": {"type": "boolean", "default": False},
        "mode": {"type": "string", "enum": ["fast", "deep"], "default": "fast"},
        "tags": {"type": "array", "items": {"type": "string"}},
        "user-name": {"type": "string"},
        "filter": {
            "type": "object",
            "properties": {"owner": {"type": "string"}, "archived": {"type": "boolean"}},
            "required": ["owner"],
        },
        "maybe": {"anyOf": [{"type": "string"}, {"type": "null"}]},
        "complex": {"allOf": [{"type": "object"}], "patternProperties": {"^x-": {}}},
    },
    "required": ["query"],
}


def test_dynamic_model_validation_and_defaults():
    model = build_arguments_model("search", RICH_SCHEMA)
    instance = model(query="agenthub")
    assert instance.limit == 10
    assert instance.mode == "fast"
    assert instance.verbose is False
    assert instance.ratio is None
    assert instance.maybe is None

    with pytest.raises(ValidationError):
        model()  # query is required
    with pytest.raises(ValidationError):
        model(query="")  # minLength
    with pytest.raises(ValidationError):
        model(query="x", limit=0)  # minimum
    with pytest.raises(ValidationError):
        model(query="x", limit=101)  # maximum
    with pytest.raises(ValidationError):
        model(query="x", mode="slow")  # enum
    with pytest.raises(ValidationError):
        model(query="x", tags=[1, 2])  # array item type: ints are not strings
    with pytest.raises(ValidationError):
        model(query="x", filter={})  # nested required


def test_dynamic_model_alias_and_complex_schema_degrades_to_dict():
    model = build_arguments_model("search", RICH_SCHEMA)
    instance = model(
        query="x",
        **{"user-name": "alice"},
        filter={"owner": "bob", "archived": True},
        complex={"x-anything": [1, 2]},
        maybe="present",
    )
    dumped = instance.model_dump(mode="json", by_alias=True, exclude_none=True)
    assert dumped["user-name"] == "alice"
    assert dumped["filter"] == {"owner": "bob", "archived": True}
    assert dumped["complex"] == {"x-anything": [1, 2]}
    assert dumped["maybe"] == "present"
    assert "ratio" not in dumped  # unset optional omitted

    with pytest.raises(ValidationError):
        model(query="x", complex="not-a-dict")


def test_dynamic_model_resolves_local_refs():
    schema = {
        "type": "object",
        "properties": {"target": {"$ref": "#/$defs/Target"}},
        "required": ["target"],
        "$defs": {
            "Target": {
                "type": "object",
                "properties": {"id": {"type": "integer"}},
                "required": ["id"],
            }
        },
    }
    model = build_arguments_model("lookup", schema)
    assert model(target={"id": 7}).target.id == 7
    with pytest.raises(ValidationError):
        model(target={})


# -- adapter: registration and error mapping ------------------------------------------


class StubMcpClient:
    """Duck-typed stand-in with the McpClient surface the adapter uses."""

    def __init__(self, tools, call_behavior=None):
        self._tools = tools
        default = lambda name, arguments: {"called": name, "arguments": arguments}  # noqa: E731
        self.call_behavior = call_behavior or default
        self.calls = []

    def list_tools(self):
        return self._tools

    def call_tool(self, name, arguments=None):
        self.calls.append((name, arguments))
        return self.call_behavior(name, arguments or {})


def stub_tool(name="search", schema=None):
    return {
        "name": name,
        "description": f"Remote {name}",
        "inputSchema": schema or RICH_SCHEMA,
    }


def test_register_mcp_tools_registers_and_invokes():
    client = StubMcpClient([stub_tool()])
    registry = ConnectorRegistry()
    names = register_mcp_tools(
        client,
        registry,
        connector_name="remote-search",
        permission=ToolPermission.WRITE,
        side_effect=ToolSideEffect.IDEMPOTENT_WRITE,
        name_prefix="remote.",
    )
    assert names == ["remote.search"]
    registered = registry.get_tool("remote.search")
    assert registered.definition.connector == "remote-search"
    assert registered.definition.permission is ToolPermission.WRITE
    assert registered.definition.side_effect is ToolSideEffect.IDEMPOTENT_WRITE

    arguments = registered.definition.arguments_model(query="agenthub", **{"user-name": "alice"})
    result = registered.executor.invoke(arguments, context())
    assert result["called"] == "search"  # remote name, without prefix
    [(remote_name, payload)] = client.calls
    assert remote_name == "search"
    assert payload["query"] == "agenthub"
    assert payload["user-name"] == "alice"
    assert payload["limit"] == 10
    assert "ratio" not in payload


def test_register_mcp_tools_defaults_are_read_only():
    registry = ConnectorRegistry()
    register_mcp_tools(StubMcpClient([stub_tool()]), registry, connector_name="remote")
    definition = registry.get_tool("search").definition
    assert definition.permission is ToolPermission.READ
    assert definition.side_effect is ToolSideEffect.READ_ONLY


@pytest.mark.parametrize(
    "error,expected_outcome,expected_code",
    [
        (
            McpToolError("bad input", code="remote_validation"),
            ToolOutcome.FAILED,
            "remote_validation",
        ),
        (McpToolError("bad input"), ToolOutcome.FAILED, "mcp_tool_error"),
        (McpToolError("bad", code="not a safe code!!"), ToolOutcome.FAILED, "mcp_tool_error"),
        (McpProtocolError(-32602, "Unknown tool"), ToolOutcome.FAILED, "mcp_protocol_error"),
        (McpTransportError("connection lost"), ToolOutcome.UNKNOWN, "mcp_transport_error"),
    ],
)
def test_adapter_error_mapping(error, expected_outcome, expected_code):
    def fail(name, arguments):
        raise error

    registry = ConnectorRegistry()
    register_mcp_tools(
        StubMcpClient([stub_tool()], call_behavior=fail), registry, connector_name="remote"
    )
    registered = registry.get_tool("search")
    with pytest.raises(ConnectorExecutionError) as exc_info:
        registered.executor.invoke(
            registered.definition.arguments_model(query="x"), context()
        )
    assert exc_info.value.outcome is expected_outcome
    assert exc_info.value.code == expected_code


def test_adapter_over_real_client_and_server_roundtrip():
    server, execute = make_server()
    client = McpClient(InMemoryTransport(server))
    registry = ConnectorRegistry()
    names = register_mcp_tools(client, registry, connector_name="agenthub-self", name_prefix="mcp.")
    assert names == ["mcp.echo", "mcp.write_thing"]
    registered = registry.get_tool("mcp.echo")
    result = registered.executor.invoke(
        registered.definition.arguments_model(message="roundtrip", count=3), context()
    )
    assert result == {"echo": {"message": "roundtrip", "count": 3}}
    assert execute.calls[0][0] == "echo"
