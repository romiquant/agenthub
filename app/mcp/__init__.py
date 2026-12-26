"""MCP (Model Context Protocol) server, client, and registry adapter.

Server side: expose AgentHub tools to external MCP clients, with execution
injected by the host so permission checks and the Tool Ledger still apply.
Client side: consume external MCP servers and register their tools into the
ConnectorRegistry like native connector tools. See docs/architecture/mcp.md.
"""

from app.mcp.adapter import build_arguments_model, register_mcp_tools
from app.mcp.client import (
    HttpMcpClient,
    McpClient,
    McpError,
    McpProtocolError,
    McpToolError,
    McpTransport,
    McpTransportError,
    StdioMcpClient,
)
from app.mcp.server import (
    LATEST_PROTOCOL_VERSION,
    SUPPORTED_PROTOCOL_VERSIONS,
    McpServer,
    run_stdio,
)

__all__ = [
    "LATEST_PROTOCOL_VERSION",
    "SUPPORTED_PROTOCOL_VERSIONS",
    "HttpMcpClient",
    "McpClient",
    "McpError",
    "McpProtocolError",
    "McpServer",
    "McpToolError",
    "McpTransport",
    "McpTransportError",
    "StdioMcpClient",
    "build_arguments_model",
    "register_mcp_tools",
    "run_stdio",
]
