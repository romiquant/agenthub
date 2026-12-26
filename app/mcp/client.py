"""MCP client: consume external MCP servers as tool providers.

``McpClient`` speaks JSON-RPC 2.0 over a pluggable transport
(:class:`McpTransport`). Two transports ship here: stdio (launch the server
as a subprocess, newline-delimited JSON) and HTTP (POST JSON-RPC, accepting
plain JSON or ``text/event-stream`` replies, per the streamable-HTTP
transport). No dependency beyond httpx, which the project already uses.
"""

import json
import subprocess
import threading
from collections.abc import Mapping, Sequence
from typing import Any, Protocol

import httpx

from app.mcp.server import LATEST_PROTOCOL_VERSION, SUPPORTED_PROTOCOL_VERSIONS

_MAX_PAGES = 100
_MAX_SKIPPED_MESSAGES = 1000


class McpError(Exception):
    """Base class for all MCP client failures."""


class McpProtocolError(McpError):
    """The server answered with a JSON-RPC error, or a malformed response.

    The request was rejected at the protocol layer (unknown tool, invalid
    params, not initialized, ...), so the tool did not execute.
    """

    def __init__(self, code: int, message: str, data: Any = None):
        super().__init__(f"MCP protocol error {code}: {message}")
        self.code = code
        self.message = message
        self.data = data


class McpTransportError(McpError):
    """The request could not be delivered or no usable response arrived.

    Unlike a protocol error, the tool may or may not have executed; callers
    mapping this onto the Tool Ledger should treat the outcome as UNKNOWN.
    """


class McpToolError(McpError):
    """The tool executed and reported failure (``isError: true`` result)."""

    def __init__(self, message: str, *, code: str | None = None, result: Any = None):
        super().__init__(message)
        self.code = code
        self.result = result


class McpTransport(Protocol):
    """Synchronous request/response channel for JSON-RPC messages.

    ``send`` returns the response payload for a request, or None for a
    notification. Implementations raise :class:`McpTransportError` (or any
    exception, which the client wraps as one) on delivery failure.
    """

    def send(self, payload: dict[str, Any]) -> dict[str, Any] | None: ...


class McpClient:
    """MCP client over an arbitrary :class:`McpTransport`.

    ``initialize`` is performed lazily on first use if not called explicitly.
    Requests are serialized with a lock, so one client may be shared across
    threads (stdio line protocol has no safe interleaving anyway).
    """

    def __init__(
        self,
        transport: McpTransport,
        *,
        client_name: str = "agenthub",
        client_version: str = "0.1.0",
        protocol_version: str = LATEST_PROTOCOL_VERSION,
    ):
        self._transport = transport
        self._client_name = client_name
        self._client_version = client_version
        self._requested_protocol_version = protocol_version
        self._next_id = 0
        self._lock = threading.Lock()
        self._initialized = False
        self.server_info: dict[str, Any] | None = None
        self.protocol_version: str | None = None

    def initialize(self) -> dict[str, Any]:
        """Run the initialize handshake; returns the server's result object."""
        with self._lock:
            if self._initialized:
                return {"protocolVersion": self.protocol_version, "serverInfo": self.server_info}
            result = self._request_locked(
                "initialize",
                {
                    "protocolVersion": self._requested_protocol_version,
                    "capabilities": {},
                    "clientInfo": {"name": self._client_name, "version": self._client_version},
                },
            )
            negotiated = result.get("protocolVersion")
            if negotiated not in SUPPORTED_PROTOCOL_VERSIONS:
                raise McpProtocolError(
                    -32600, f"Unsupported protocol version from server: {negotiated!r}"
                )
            self.protocol_version = negotiated
            server_info = result.get("serverInfo")
            self.server_info = server_info if isinstance(server_info, dict) else None
            self._initialized = True
            self._notify_locked("notifications/initialized", {})
            return result

    def ping(self) -> dict[str, Any]:
        with self._lock:
            return self._request_locked("ping", {})

    def list_tools(self) -> list[dict[str, Any]]:
        """All tools the server exposes, following pagination cursors."""
        self._ensure_initialized()
        tools: list[dict[str, Any]] = []
        cursor: str | None = None
        for _ in range(_MAX_PAGES):
            params: dict[str, Any] = {} if cursor is None else {"cursor": cursor}
            with self._lock:
                result = self._request_locked("tools/list", params)
            page = result.get("tools")
            if not isinstance(page, list) or not all(isinstance(t, dict) for t in page):
                raise McpProtocolError(-32600, "Malformed tools/list result: tools must be a list")
            tools.extend(page)
            cursor = result.get("nextCursor")
            if not cursor:
                return tools
        raise McpProtocolError(-32600, "tools/list pagination exceeded page limit")

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        """Call a tool and return its result as a dict.

        Prefers ``structuredContent``; falls back to parsing the first text
        content block as JSON (non-object JSON is wrapped as
        ``{"result": value}``, non-JSON text as ``{"text": value}``).
        Raises :class:`McpToolError` when the result has ``isError: true``.
        """
        self._ensure_initialized()
        with self._lock:
            result = self._request_locked(
                "tools/call", {"name": name, "arguments": arguments or {}}
            )
        if result.get("isError"):
            raise _tool_error_from_result(name, result)
        structured = result.get("structuredContent")
        if isinstance(structured, dict):
            return structured
        if structured is not None:
            return {"result": structured}
        text = _first_text_content(result)
        if text is None:
            return {}
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            return {"text": text}
        return parsed if isinstance(parsed, dict) else {"result": parsed}

    def close(self) -> None:
        close = getattr(self._transport, "close", None)
        if callable(close):
            close()

    def __enter__(self) -> "McpClient":
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.close()

    # -- internals ------------------------------------------------------------

    def _ensure_initialized(self) -> None:
        if not self._initialized:
            self.initialize()

    def _request_locked(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        self._next_id += 1
        request_id = self._next_id
        payload = {"jsonrpc": "2.0", "id": request_id, "method": method, "params": params}
        response = self._send(payload)
        if response is None:
            raise McpTransportError(f"No response to MCP request {method!r}")
        if not isinstance(response, dict):
            raise McpProtocolError(-32600, "Malformed MCP response: expected an object")
        if response.get("id") != request_id:
            raise McpProtocolError(
                -32600,
                f"MCP response id {response.get('id')!r} does not match request id {request_id}",
            )
        error = response.get("error")
        if error is not None:
            if isinstance(error, dict):
                raise McpProtocolError(
                    int(error.get("code", -32603)),
                    str(error.get("message", "Unknown MCP error")),
                    error.get("data"),
                )
            raise McpProtocolError(-32603, "Malformed MCP error object")
        result = response.get("result")
        if not isinstance(result, dict):
            raise McpProtocolError(-32600, f"Malformed MCP result for {method!r}")
        return result

    def _notify_locked(self, method: str, params: dict[str, Any]) -> None:
        self._send({"jsonrpc": "2.0", "method": method, "params": params})

    def _send(self, payload: dict[str, Any]) -> dict[str, Any] | None:
        try:
            return self._transport.send(payload)
        except McpError:
            raise
        except Exception as exc:
            raise McpTransportError(f"MCP transport failure: {exc}") from exc


def _first_text_content(result: dict[str, Any]) -> str | None:
    content = result.get("content")
    if isinstance(content, list):
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                text = block.get("text")
                if isinstance(text, str):
                    return text
    return None


def _tool_error_from_result(name: str, result: dict[str, Any]) -> McpToolError:
    code: str | None = None
    message: str | None = None
    structured = result.get("structuredContent")
    candidates: list[Any] = [structured]
    text = _first_text_content(result)
    if text is not None:
        try:
            candidates.append(json.loads(text))
        except json.JSONDecodeError:
            message = text
    for candidate in candidates:
        if isinstance(candidate, dict) and isinstance(candidate.get("error"), dict):
            error = candidate["error"]
            if isinstance(error.get("code"), str):
                code = error["code"]
            if isinstance(error.get("message"), str):
                message = error["message"]
            break
    return McpToolError(
        message or f"MCP tool {name!r} reported an error", code=code, result=result
    )


class _StdioTransport:
    """Newline-delimited JSON over a subprocess's stdin/stdout."""

    def __init__(
        self,
        command: Sequence[str],
        *,
        env: Mapping[str, str] | None = None,
        cwd: str | None = None,
    ):
        if isinstance(command, str) or not command:
            raise ValueError("command must be a non-empty sequence of strings, not a shell string")
        self._process = subprocess.Popen(
            list(command),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            # stderr is inherited: MCP stdio servers log there, and an
            # undrained pipe would deadlock a chatty server.
            text=True,
            encoding="utf-8",
            bufsize=1,
            env=dict(env) if env is not None else None,
            cwd=cwd,
        )

    @property
    def process(self) -> subprocess.Popen:
        return self._process

    def send(self, payload: dict[str, Any]) -> dict[str, Any] | None:
        process = self._process
        if process.poll() is not None or process.stdin is None or process.stdout is None:
            raise McpTransportError(
                f"MCP server process is not running (exit code {process.returncode})"
            )
        try:
            process.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
            process.stdin.flush()
        except (BrokenPipeError, OSError) as exc:
            raise McpTransportError(f"Failed to write to MCP server stdin: {exc}") from exc
        if "id" not in payload:
            return None
        # Read until the response to our request arrives, skipping server
        # notifications (logging, progress) and rejecting server-initiated
        # requests (sampling/roots/elicitation are not supported).
        for _ in range(_MAX_SKIPPED_MESSAGES):
            line = process.stdout.readline()
            if not line:
                raise McpTransportError(
                    "MCP server closed stdout "
                    f"(exit code {process.poll()}) while awaiting a response"
                )
            line = line.strip()
            if not line:
                continue
            try:
                message = json.loads(line)
            except json.JSONDecodeError as exc:
                raise McpTransportError(f"MCP server sent non-JSON output: {line[:200]!r}") from exc
            if not isinstance(message, dict):
                raise McpTransportError("MCP server sent a non-object JSON message")
            if "method" in message and "id" in message:
                self._reject_server_request(message["id"])
                continue
            if "method" in message:
                continue  # server notification
            return message
        raise McpTransportError("MCP server sent too many messages without a response")

    def _reject_server_request(self, request_id: Any) -> None:
        process = self._process
        if process.stdin is None:
            return
        rejection = {
            "jsonrpc": "2.0",
            "id": request_id,
            "error": {"code": -32601, "message": "Method not found: client requests unsupported"},
        }
        try:
            process.stdin.write(json.dumps(rejection) + "\n")
            process.stdin.flush()
        except (BrokenPipeError, OSError):
            pass

    def close(self) -> None:
        process = self._process
        if process.poll() is not None:
            return
        if process.stdin is not None:
            try:
                process.stdin.close()
            except OSError:
                pass
        try:
            process.wait(timeout=5)
            return
        except subprocess.TimeoutExpired:
            pass
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)


class StdioMcpClient(McpClient):
    """MCP client that launches the server as a subprocess (stdio transport).

    ``command`` is an argv sequence executed directly (no shell), e.g.
    ``["uvx", "some-mcp-server"]`` or ``[sys.executable, "-m", "my_server"]``.
    Call :meth:`close` (or use as a context manager) to terminate it.
    """

    def __init__(
        self,
        command: Sequence[str],
        *,
        env: Mapping[str, str] | None = None,
        cwd: str | None = None,
        client_name: str = "agenthub",
        client_version: str = "0.1.0",
        protocol_version: str = LATEST_PROTOCOL_VERSION,
    ):
        self._stdio_transport = _StdioTransport(command, env=env, cwd=cwd)
        super().__init__(
            self._stdio_transport,
            client_name=client_name,
            client_version=client_version,
            protocol_version=protocol_version,
        )

    @property
    def process(self) -> subprocess.Popen:
        return self._stdio_transport.process


class _HttpTransport:
    """Streamable-HTTP transport: POST JSON-RPC, JSON or SSE response."""

    def __init__(
        self,
        url: str,
        *,
        headers: Mapping[str, str] | None = None,
        timeout: float = 30.0,
        transport: httpx.BaseTransport | None = None,
    ):
        merged = {"Accept": "application/json, text/event-stream"}
        if headers:
            merged.update(headers)
        # trust_env=False: MCP endpoints and their credentials must not be
        # silently routed through HTTP_PROXY etc. from the environment.
        self._client = httpx.Client(
            base_url=url, headers=merged, timeout=timeout, trust_env=False, transport=transport
        )
        self._session_id: str | None = None

    def send(self, payload: dict[str, Any]) -> dict[str, Any] | None:
        headers = {}
        if self._session_id:
            headers["Mcp-Session-Id"] = self._session_id
        try:
            response = self._client.post("", json=payload, headers=headers)
        except httpx.HTTPError as exc:
            raise McpTransportError(f"MCP HTTP request failed: {exc}") from exc
        session_id = response.headers.get("mcp-session-id")
        if session_id:
            self._session_id = session_id
        if response.status_code == 202:
            return None  # notification accepted, no body per streamable HTTP
        if response.status_code >= 400:
            # Status only: error bodies may echo request headers/credentials.
            raise McpTransportError(f"MCP HTTP request failed with status {response.status_code}")
        content_type = response.headers.get("content-type", "")
        if "text/event-stream" in content_type:
            return _parse_sse_response(response.text, payload.get("id"))
        try:
            message = response.json()
        except ValueError as exc:
            raise McpTransportError("MCP HTTP response was not valid JSON") from exc
        if not isinstance(message, dict):
            raise McpTransportError("MCP HTTP response was not a JSON object")
        return message

    def close(self) -> None:
        self._client.close()


def _parse_sse_response(body: str, request_id: Any) -> dict[str, Any]:
    """Extract the JSON-RPC response for ``request_id`` from an SSE body."""
    data_lines: list[str] = []
    events: list[str] = []
    for line in body.splitlines():
        if line.startswith("data:"):
            data_lines.append(line[len("data:"):].strip())
        elif not line.strip() and data_lines:
            events.append("\n".join(data_lines))
            data_lines = []
    if data_lines:
        events.append("\n".join(data_lines))
    fallback: dict[str, Any] | None = None
    for event in events:
        try:
            message = json.loads(event)
        except json.JSONDecodeError:
            continue
        if not isinstance(message, dict) or "method" in message:
            continue  # notification or server request; not our response
        if message.get("id") == request_id:
            return message
        fallback = fallback or message
    if fallback is not None:
        return fallback
    raise McpTransportError("MCP SSE response contained no JSON-RPC response")


class HttpMcpClient(McpClient):
    """MCP client for a streamable-HTTP MCP endpoint.

    ``headers`` typically carries ``Authorization`` for the remote server;
    they are sent on every request and never logged. ``transport`` allows
    injecting an ``httpx`` transport (e.g. ``httpx.MockTransport`` in tests).
    """

    def __init__(
        self,
        url: str,
        *,
        headers: Mapping[str, str] | None = None,
        timeout: float = 30.0,
        transport: httpx.BaseTransport | None = None,
        client_name: str = "agenthub",
        client_version: str = "0.1.0",
        protocol_version: str = LATEST_PROTOCOL_VERSION,
    ):
        super().__init__(
            _HttpTransport(url, headers=headers, timeout=timeout, transport=transport),
            client_name=client_name,
            client_version=client_version,
            protocol_version=protocol_version,
        )
