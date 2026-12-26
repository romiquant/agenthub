"""MCP (Model Context Protocol) server core: JSON-RPC 2.0 over any transport.

The server exposes tools from a :class:`ConnectorRegistry` to MCP clients
(Claude Code, Cursor, other agents) but never executes a tool itself.
Execution is delegated to the injected ``execute_tool`` callback, which the
host application wires to its permission checks and Tool Execution Ledger.
This module therefore owns only protocol concerns: lifecycle negotiation,
tool discovery filtering, argument validation, and error shaping.
"""

import json
import logging
import sys
from collections.abc import Callable, Collection, Iterable
from typing import Any, TextIO
from uuid import uuid4

from pydantic import ValidationError

from app.connectors.base import ConnectorExecutionError, ToolPermission
from app.connectors.registry import ConnectorRegistry

logger = logging.getLogger(__name__)

# Newest first. 2025-03-26 is the current MCP revision; 2024-11-05 is the
# previous widely deployed one. Both share the tools/list + tools/call shape
# implemented here.
SUPPORTED_PROTOCOL_VERSIONS: tuple[str, ...] = ("2025-03-26", "2024-11-05")
LATEST_PROTOCOL_VERSION = SUPPORTED_PROTOCOL_VERSIONS[0]

# JSON-RPC 2.0 reserved error codes, plus MCP's server-not-initialized code.
PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603
SERVER_NOT_INITIALIZED = -32002

# execute_tool(tool_name, arguments, tool_call_id) -> result dict.
# Injected by the host so every MCP-originated call goes through the same
# permission + ledger path as internally originated calls.
ExecuteTool = Callable[[str, dict[str, Any], str], dict[str, Any]]

_PARSE_FAILED = object()


class McpServer:
    """One MCP session: lifecycle state plus tools/list and tools/call.

    A server instance holds per-session state (whether ``initialize`` has
    completed), so create one instance per stdio process / HTTP session
    rather than sharing one across clients.

    ``allowed_tools=None`` exposes every registered tool; pass an explicit
    collection to restrict discovery *and* invocation to that allow-list.
    ``allowed_permissions=None`` defaults to read-only tools; pass e.g.
    ``{ToolPermission.READ, ToolPermission.WRITE}`` to expose more. Both
    filters always apply, and a tool failing either check is reported to the
    client exactly like a nonexistent tool.
    """

    def __init__(
        self,
        registry: ConnectorRegistry,
        execute_tool: ExecuteTool,
        allowed_tools: Collection[str] | None = None,
        allowed_permissions: Collection[ToolPermission | str] | None = None,
        *,
        server_name: str = "agenthub",
        server_version: str = "0.1.0",
    ):
        self._registry = registry
        self._execute_tool = execute_tool
        self._allowed_tools = None if allowed_tools is None else frozenset(allowed_tools)
        if allowed_permissions is None:
            self._allowed_permissions = frozenset({ToolPermission.READ})
        else:
            # Accept plain strings ("read") as a convenience for config-driven
            # wiring; ToolPermission(value) raises ValueError on typos.
            self._allowed_permissions = frozenset(
                ToolPermission(permission) for permission in allowed_permissions
            )
        self._server_name = server_name
        self._server_version = server_version
        self._initialized = False
        self._protocol_version: str | None = None

    @property
    def initialized(self) -> bool:
        return self._initialized

    @property
    def protocol_version(self) -> str | None:
        """Negotiated protocol version, or None before ``initialize``."""
        return self._protocol_version

    def handle_message(self, payload: dict[str, Any]) -> dict[str, Any] | None:
        """Handle one JSON-RPC message; return the response or None.

        Notifications (messages without an ``id``) never produce a response
        and never trigger tool execution.
        """
        if not isinstance(payload, dict):
            return self._error(None, INVALID_REQUEST, "Invalid Request: expected an object")
        is_notification = "id" not in payload
        request_id = payload.get("id")
        if not is_notification and not _is_valid_id(request_id):
            return self._error(None, INVALID_REQUEST, "Invalid Request: invalid id")
        if payload.get("jsonrpc", "2.0") != "2.0":
            if is_notification:
                return None
            return self._error(request_id, INVALID_REQUEST, "Invalid Request: jsonrpc must be 2.0")
        method = payload.get("method")
        if not isinstance(method, str) or not method:
            if is_notification:
                return None
            return self._error(request_id, INVALID_REQUEST, "Invalid Request: method is required")
        if is_notification:
            # notifications/initialized, notifications/cancelled, and any
            # other notification: acknowledged silently per JSON-RPC.
            return None

        params = payload.get("params")
        if method == "initialize":
            return self._handle_initialize(request_id, params)
        if method == "ping":
            return self._result(request_id, {})
        if method in ("tools/list", "tools/call"):
            if not self._initialized:
                return self._error(
                    request_id, SERVER_NOT_INITIALIZED, "Server not initialized"
                )
            if method == "tools/list":
                return self._handle_tools_list(request_id, params)
            return self._handle_tools_call(request_id, params)
        return self._error(request_id, METHOD_NOT_FOUND, f"Method not found: {method}")

    # -- method handlers ----------------------------------------------------

    def _handle_initialize(self, request_id: Any, params: Any) -> dict[str, Any]:
        if params is None:
            params = {}
        if not isinstance(params, dict):
            return self._error(request_id, INVALID_PARAMS, "Invalid params: expected an object")
        requested = params.get("protocolVersion")
        if requested is not None and not isinstance(requested, str):
            return self._error(
                request_id, INVALID_PARAMS, "Invalid params: protocolVersion must be a string"
            )
        # MCP negotiation: echo the client's version when supported,
        # otherwise answer with our latest and let the client decide whether
        # it can proceed.
        negotiated = (
            requested if requested in SUPPORTED_PROTOCOL_VERSIONS else LATEST_PROTOCOL_VERSION
        )
        self._initialized = True
        self._protocol_version = negotiated
        return self._result(
            request_id,
            {
                "protocolVersion": negotiated,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": self._server_name, "version": self._server_version},
            },
        )

    def _handle_tools_list(self, request_id: Any, params: Any) -> dict[str, Any]:
        if params is not None and not isinstance(params, dict):
            return self._error(request_id, INVALID_PARAMS, "Invalid params: expected an object")
        # The full (filtered) list fits in one page; a client-supplied
        # cursor is accepted and ignored, and no nextCursor is returned.
        tools = [
            {
                "name": definition.name,
                "description": definition.description,
                "inputSchema": definition.arguments_model.model_json_schema(),
            }
            for definition in self._registry.list_tools()
            if self._is_exposed(definition.name, definition.permission)
        ]
        return self._result(request_id, {"tools": tools})

    def _handle_tools_call(self, request_id: Any, params: Any) -> dict[str, Any]:
        if not isinstance(params, dict):
            return self._error(request_id, INVALID_PARAMS, "Invalid params: expected an object")
        name = params.get("name")
        if not isinstance(name, str) or not name:
            return self._error(
                request_id, INVALID_PARAMS, "Invalid params: tool name is required"
            )
        arguments = params.get("arguments", {})
        if arguments is None:
            arguments = {}
        if not isinstance(arguments, dict):
            return self._error(
                request_id, INVALID_PARAMS, "Invalid params: arguments must be an object"
            )
        registered = self._registry.get_tool(name)
        if registered is None or not self._is_exposed(name, registered.definition.permission):
            # Unknown, not allow-listed, and permission-denied tools are
            # indistinguishable to the client on purpose.
            return self._error(request_id, INVALID_PARAMS, f"Unknown tool: {name}")
        # Validate against the tool's own model before dispatch so malformed
        # calls fail as protocol errors and never reach the ledger. The
        # original arguments dict is passed on; the host's execution path
        # re-validates as part of its normal routing.
        try:
            registered.definition.arguments_model.model_validate(arguments)
        except ValidationError as exc:
            return self._error(
                request_id,
                INVALID_PARAMS,
                "Invalid params: arguments failed validation",
                data={"validationErrors": _sanitized_validation_errors(exc)},
            )
        tool_call_id = str(uuid4())
        try:
            outcome = self._execute_tool(name, arguments, tool_call_id)
        except ConnectorExecutionError as exc:
            # Connector error codes are part of the platform's contract and
            # safe to surface; the outcome tells the client whether the
            # effect is known-failed or unknown (needs reconciliation).
            return self._tool_error_result(
                request_id, {"code": exc.code, "outcome": exc.outcome.value}
            )
        except Exception:
            # Never leak internal exception text (it may embed credentials,
            # connection strings, or provider payloads) to an MCP client.
            logger.exception("MCP tool call %s (%s) failed unexpectedly", name, tool_call_id)
            return self._tool_error_result(
                request_id,
                {"code": "tool_execution_failed", "message": "Tool execution failed"},
            )
        if not isinstance(outcome, dict):
            outcome = {"result": outcome}
        return self._result(
            request_id,
            {
                "content": [
                    {"type": "text", "text": json.dumps(outcome, ensure_ascii=False, default=str)}
                ],
                "structuredContent": outcome,
                "isError": False,
            },
        )

    # -- helpers --------------------------------------------------------------

    def _is_exposed(self, name: str, permission: ToolPermission) -> bool:
        if self._allowed_tools is not None and name not in self._allowed_tools:
            return False
        return permission in self._allowed_permissions

    def _tool_error_result(self, request_id: Any, error: dict[str, Any]) -> dict[str, Any]:
        # Tool-level failures are results with isError=true, not JSON-RPC
        # errors, so the calling model can see and react to them.
        return self._result(
            request_id,
            {
                "content": [
                    {
                        "type": "text",
                        "text": json.dumps({"error": error}, ensure_ascii=False, default=str),
                    }
                ],
                "structuredContent": {"error": error},
                "isError": True,
            },
        )

    @staticmethod
    def _result(request_id: Any, result: dict[str, Any]) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": request_id, "result": result}

    @staticmethod
    def _error(
        request_id: Any, code: int, message: str, data: Any = None
    ) -> dict[str, Any]:
        error: dict[str, Any] = {"code": code, "message": message}
        if data is not None:
            error["data"] = data
        return {"jsonrpc": "2.0", "id": request_id, "error": error}


def _is_valid_id(value: Any) -> bool:
    return value is None or isinstance(value, str) or (
        isinstance(value, int) and not isinstance(value, bool)
    )


def _sanitized_validation_errors(exc: ValidationError) -> list[dict[str, Any]]:
    # include_input=False: the offending input may contain secrets the client
    # (or a prompt-injected model) supplied; never echo it back.
    return [
        {"loc": list(error["loc"]), "type": error["type"], "msg": error["msg"]}
        for error in exc.errors(include_input=False, include_url=False)
    ]


def run_stdio(
    server: McpServer,
    stdin: TextIO | None = None,
    stdout: TextIO | None = None,
) -> int:
    """Serve ``server`` over newline-delimited JSON (the MCP stdio transport).

    Reads one JSON-RPC message per line and writes one response per line.
    Notifications produce no output; malformed JSON yields a parse error
    response instead of crashing the loop. Returns the number of response
    lines written. Batch arrays (pre-2025-03-26 clients) are handled
    element-wise and answered with a single array line.
    """
    source: Iterable[str] = sys.stdin if stdin is None else stdin
    sink = sys.stdout if stdout is None else stdout
    written = 0
    for line in source:
        line = line.strip()
        if not line:
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            payload = _PARSE_FAILED
        response: Any
        if payload is _PARSE_FAILED:
            response = {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": PARSE_ERROR, "message": "Parse error"},
            }
        elif isinstance(payload, list):
            responses = [
                handled
                for handled in (server.handle_message(item) for item in payload)
                if handled is not None
            ]
            response = responses or None
        else:
            response = server.handle_message(payload)
        if response is None:
            continue
        sink.write(json.dumps(response, ensure_ascii=False, default=str) + "\n")
        sink.flush()
        written += 1
    return written
