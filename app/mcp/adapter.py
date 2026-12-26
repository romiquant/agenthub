"""Adapter: register external MCP tools into the ConnectorRegistry.

Each tool advertised by an :class:`~app.mcp.client.McpClient` becomes a
regular ``ToolDefinition`` whose arguments model is generated from the
tool's JSON Schema ``inputSchema``. From the Agent Runtime's perspective an
MCP-backed tool is indistinguishable from a native connector tool: it goes
through the same allow-list, permission, validation, and Tool Ledger path.
The executor simply forwards the validated arguments to ``client.call_tool``.
"""

import copy
import keyword
import re
from typing import Any, Literal, Union

from pydantic import BaseModel, ConfigDict, Field, create_model

from app.connectors.base import (
    ConnectorExecutionContext,
    ConnectorExecutionError,
    ToolDefinition,
    ToolOutcome,
    ToolPermission,
    ToolSideEffect,
)
from app.connectors.registry import ConnectorRegistry
from app.mcp.client import McpClient, McpProtocolError, McpToolError, McpTransportError

_MAX_SCHEMA_DEPTH = 8
_SAFE_ERROR_CODE = re.compile(r"^[A-Za-z0-9_.\-]{1,128}$")


def register_mcp_tools(
    client: McpClient,
    registry: ConnectorRegistry,
    *,
    connector_name: str,
    permission: ToolPermission = ToolPermission.READ,
    side_effect: ToolSideEffect = ToolSideEffect.READ_ONLY,
    name_prefix: str | None = None,
    idempotency_supported: bool = False,
) -> list[str]:
    """Register every tool from ``client`` into ``registry``.

    The caller (host configuration, not the remote server) decides the
    permission and side-effect class: a remote server must not be able to
    downgrade its own tools to READ. ``name_prefix`` namespaces tool names
    (e.g. ``"github."``) to avoid collisions between servers. Returns the
    registered tool names. Raises ``ValueError`` (from the registry) on a
    duplicate name; tools registered before the failure stay registered.
    """
    registered_names: list[str] = []
    for tool in client.list_tools():
        remote_name = tool.get("name")
        if not isinstance(remote_name, str) or not remote_name:
            continue
        schema = tool.get("inputSchema")
        if not isinstance(schema, dict):
            schema = {"type": "object", "properties": {}}
        definition = ToolDefinition(
            name=f"{name_prefix or ''}{remote_name}",
            connector=connector_name,
            description=str(tool.get("description") or ""),
            arguments_model=build_arguments_model(remote_name, schema),
            permission=permission,
            side_effect=side_effect,
            idempotency_supported=idempotency_supported,
        )
        registry.register_tool(definition, _McpToolExecutor(client, remote_name))
        registered_names.append(definition.name)
    return registered_names


class _McpToolExecutor:
    """Forwards validated arguments to the remote MCP server.

    ``context`` (tenant/user/attempt/fencing) is intentionally not forwarded:
    the remote server is outside our trust boundary, and ledger/permission
    enforcement happens in the router before this executor runs.
    """

    def __init__(self, client: McpClient, remote_name: str):
        self._client = client
        self._remote_name = remote_name

    def invoke(
        self, arguments: BaseModel, context: ConnectorExecutionContext
    ) -> dict[str, Any]:
        if isinstance(arguments, BaseModel):
            # by_alias restores original JSON property names; exclude_none
            # keeps unset optionals out of the payload (remote servers
            # commonly reject explicit nulls for optional parameters).
            payload = arguments.model_dump(mode="json", by_alias=True, exclude_none=True)
        else:
            payload = dict(arguments)
        try:
            return self._client.call_tool(self._remote_name, payload)
        except McpToolError as exc:
            # The tool ran and failed: known outcome, safe to surface the
            # (sanitized) remote error code to the ledger.
            code = exc.code if exc.code and _SAFE_ERROR_CODE.match(exc.code) else "mcp_tool_error"
            raise ConnectorExecutionError(code, ToolOutcome.FAILED) from exc
        except McpProtocolError as exc:
            # Rejected at the protocol layer before execution.
            raise ConnectorExecutionError("mcp_protocol_error", ToolOutcome.FAILED) from exc
        except McpTransportError as exc:
            # Delivery/response unknown: the tool may have executed, so the
            # ledger must reconcile rather than blindly retry.
            raise ConnectorExecutionError("mcp_transport_error", ToolOutcome.UNKNOWN) from exc


def build_arguments_model(tool_name: str, schema: dict[str, Any]) -> type[BaseModel]:
    """Generate a Pydantic model from a tool's JSON Schema ``inputSchema``.

    Supported: object properties, ``required``, ``enum``, ``default``,
    string/integer/number/boolean/array/object/null, nested objects,
    ``anyOf``/``oneOf`` unions, local ``$ref`` (``#/$defs/...``), and basic
    constraints (min/max, length, pattern, item counts). Anything more
    complex (``allOf``, ``patternProperties``, conditionals, recursive
    ``$ref``, ...) degrades to a ``dict[str, Any]`` field (or ``Any`` when
    the schema clearly is not an object) and is validated by the remote
    server instead. See docs/architecture/mcp.md.
    """
    return _model_from_schema(_model_name(tool_name), schema, root=schema, depth=0, seen_refs=())


def _model_from_schema(
    model_name: str,
    schema: dict[str, Any],
    *,
    root: dict[str, Any],
    depth: int,
    seen_refs: tuple[str, ...],
) -> type[BaseModel]:
    schema = _resolve_ref(schema, root) or {}
    properties = schema.get("properties")
    if not isinstance(properties, dict):
        properties = {}
    required = schema.get("required")
    required_names = set(required) if isinstance(required, list) else set()
    fields: dict[str, Any] = {}
    used_field_names: set[str] = set()
    for prop_name, prop_schema in properties.items():
        if not isinstance(prop_schema, dict):
            prop_schema = {}
        field_name = _field_name(prop_name, used_field_names)
        annotation, field = _field_from_schema(
            prop_schema,
            required=prop_name in required_names,
            root=root,
            depth=depth,
            seen_refs=seen_refs,
            nested_name=f"{model_name}_{_pascal_case(prop_name)}",
        )
        if field_name != prop_name:
            field.alias = prop_name
        fields[field_name] = (annotation, field)
    extra = "forbid" if schema.get("additionalProperties") is False else "allow"
    return create_model(
        model_name,
        __config__=ConfigDict(populate_by_name=True, extra=extra),
        **fields,
    )


def _field_from_schema(
    schema: dict[str, Any],
    *,
    required: bool,
    root: dict[str, Any],
    depth: int,
    seen_refs: tuple[str, ...],
    nested_name: str,
) -> tuple[Any, Any]:
    annotation = _annotation_from_schema(
        schema, root=root, depth=depth, seen_refs=seen_refs, nested_name=nested_name
    )
    constraints = _constraints_from_schema(schema)
    description = schema.get("description")
    if isinstance(description, str) and description:
        constraints["description"] = description
    has_default = "default" in schema
    if required and not has_default:
        return annotation, Field(..., **constraints)
    if has_default:
        default = copy.deepcopy(schema["default"])
        if default is None:
            annotation = _optional(annotation)
        if isinstance(default, (dict, list)):
            factory = lambda d=default: copy.deepcopy(d)  # noqa: E731
            return annotation, Field(default_factory=factory, **constraints)
        return annotation, Field(default=default, **constraints)
    # Optional without a declared default: default None, omitted on the wire.
    return _optional(annotation), Field(default=None, **constraints)


def _annotation_from_schema(
    schema: dict[str, Any],
    *,
    root: dict[str, Any],
    depth: int,
    seen_refs: tuple[str, ...],
    nested_name: str,
) -> Any:
    if depth > _MAX_SCHEMA_DEPTH:
        return dict[str, Any]
    ref = schema.get("$ref")
    if isinstance(ref, str):
        if ref in seen_refs:
            return dict[str, Any]  # recursive schema: degrade, server validates
        resolved = _resolve_ref(schema, root)
        if resolved is None:
            return dict[str, Any]
        return _annotation_from_schema(
            resolved, root=root, depth=depth + 1, seen_refs=(*seen_refs, ref),
            nested_name=nested_name,
        )
    enum = schema.get("enum")
    if isinstance(enum, list) and enum and all(
        isinstance(value, (str, int, float, bool)) or value is None for value in enum
    ):
        return Literal.__getitem__(tuple(enum))
    for combiner in ("anyOf", "oneOf"):
        variants = schema.get(combiner)
        if isinstance(variants, list) and variants:
            annotations = [
                _annotation_from_schema(
                    variant, root=root, depth=depth + 1, seen_refs=seen_refs,
                    nested_name=nested_name,
                )
                if isinstance(variant, dict)
                else Any
                for variant in variants
            ]
            unique = list(dict.fromkeys(annotations))
            return unique[0] if len(unique) == 1 else Union[tuple(unique)]
    schema_type = schema.get("type")
    if isinstance(schema_type, list):  # e.g. ["string", "null"]
        annotations = [
            _annotation_from_schema(
                {**schema, "type": single}, root=root, depth=depth + 1,
                seen_refs=seen_refs, nested_name=nested_name,
            )
            for single in schema_type
            if isinstance(single, str)
        ]
        unique = list(dict.fromkeys(annotations))
        if not unique:
            return Any
        return unique[0] if len(unique) == 1 else Union[tuple(unique)]
    if schema_type == "string":
        return str
    if schema_type == "integer":
        return int
    if schema_type == "number":
        return float
    if schema_type == "boolean":
        return bool
    if schema_type == "null":
        return type(None)
    if schema_type == "array":
        items = schema.get("items")
        if isinstance(items, dict):
            item_annotation = _annotation_from_schema(
                items, root=root, depth=depth + 1, seen_refs=seen_refs,
                nested_name=f"{nested_name}Item",
            )
            return list[item_annotation]
        return list[Any]
    if schema_type == "object" or "properties" in schema:
        if isinstance(schema.get("properties"), dict) and schema["properties"]:
            return _model_from_schema(
                nested_name, schema, root=root, depth=depth + 1, seen_refs=seen_refs
            )
        return dict[str, Any]
    # No usable type information (allOf, not, conditionals, free-form):
    # degrade to a dict field; the remote server remains the validator.
    return dict[str, Any]


def _constraints_from_schema(schema: dict[str, Any]) -> dict[str, Any]:
    constraints: dict[str, Any] = {}
    schema_type = schema.get("type")
    try:
        if schema_type in ("integer", "number"):
            if isinstance(schema.get("minimum"), (int, float)):
                constraints["ge"] = schema["minimum"]
            if isinstance(schema.get("maximum"), (int, float)):
                constraints["le"] = schema["maximum"]
            if isinstance(schema.get("exclusiveMinimum"), (int, float)):
                constraints["gt"] = schema["exclusiveMinimum"]
            if isinstance(schema.get("exclusiveMaximum"), (int, float)):
                constraints["lt"] = schema["exclusiveMaximum"]
        elif schema_type == "string":
            if isinstance(schema.get("minLength"), int):
                constraints["min_length"] = schema["minLength"]
            if isinstance(schema.get("maxLength"), int):
                constraints["max_length"] = schema["maxLength"]
            if isinstance(schema.get("pattern"), str):
                re.compile(schema["pattern"])  # validate before handing to pydantic
                constraints["pattern"] = schema["pattern"]
        elif schema_type == "array":
            if isinstance(schema.get("minItems"), int):
                constraints["min_length"] = schema["minItems"]
            if isinstance(schema.get("maxItems"), int):
                constraints["max_length"] = schema["maxItems"]
    except re.error:
        constraints.pop("pattern", None)
    return constraints


def _resolve_ref(schema: dict[str, Any], root: dict[str, Any]) -> dict[str, Any] | None:
    """Resolve a local JSON Pointer ``$ref`` against the root schema."""
    ref = schema.get("$ref")
    if not isinstance(ref, str):
        return schema
    if not ref.startswith("#/"):
        return None  # external refs are not fetched
    node: Any = root
    for raw_part in ref[2:].split("/"):
        part = raw_part.replace("~1", "/").replace("~0", "~")
        if not isinstance(node, dict) or part not in node:
            return None
        node = node[part]
    if not isinstance(node, dict):
        return None
    # Sibling keys next to $ref (e.g. description/default) win over the target.
    merged = {**node, **{k: v for k, v in schema.items() if k != "$ref"}}
    return merged


def _optional(annotation: Any) -> Any:
    if annotation is type(None):
        return annotation
    return Union[annotation, None]


def _field_name(prop_name: str, used: set[str]) -> str:
    candidate = re.sub(r"[^0-9a-zA-Z_]", "_", prop_name)
    if not candidate or candidate[0].isdigit() or candidate.startswith("_"):
        candidate = f"field_{candidate}"
    if keyword.iskeyword(candidate) or candidate in dir(BaseModel):
        candidate = f"{candidate}_"
    base, suffix = candidate, 2
    while candidate in used:
        candidate = f"{base}_{suffix}"
        suffix += 1
    used.add(candidate)
    return candidate


def _pascal_case(name: str) -> str:
    parts = re.split(r"[^0-9a-zA-Z]+", name)
    result = "".join(part[:1].upper() + part[1:] for part in parts if part)
    return result or "Field"


def _model_name(tool_name: str) -> str:
    return f"{_pascal_case(tool_name)}Arguments"
