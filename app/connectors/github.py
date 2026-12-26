import base64
import binascii
import re
from pathlib import PurePosixPath
from typing import Any
from urllib.parse import quote

import httpx
from pydantic import BaseModel, ConfigDict, Field

from app.connectors.base import (
    ConnectorExecutionContext,
    ConnectorExecutionError,
    ToolDefinition,
    ToolOutcome,
    ToolPermission,
    ToolSideEffect,
)
from app.connectors.registry import ConnectorRegistry


_REPOSITORY_RE = re.compile(r"^[A-Za-z0-9_.-]{1,100}/[A-Za-z0-9_.-]{1,100}$")
_MAX_FILE_BYTES = 900_000
_MAX_API_RESPONSE_BYTES = 2_097_152


class GitHubArguments(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    repository: str = Field(min_length=3, max_length=201, pattern=r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")


class GitHubFileArguments(GitHubArguments):
    path: str = Field(min_length=1, max_length=1024)


class GitHubConnector:
    """Read-only GitHub REST adapter with a fixed host and server-side repo allow-list."""

    name = "github"

    def __init__(
        self,
        *,
        allowed_repositories: set[str] | frozenset[str],
        token: str | None = None,
        transport: httpx.BaseTransport | None = None,
        timeout_seconds: float = 10.0,
    ):
        self._allowed_repositories = {
            repository.strip().lower()
            for repository in allowed_repositories
            if repository and repository.strip()
        }
        if not self._allowed_repositories:
            raise ValueError("GitHub Connector requires at least one allowed repository")
        if timeout_seconds <= 0 or timeout_seconds > 60:
            raise ValueError("timeout_seconds must be between 0 and 60")

        headers = {
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "AgentHub-Connector",
        }
        if token:
            headers["Authorization"] = f"Bearer {token}"

        self._client = httpx.Client(
            base_url="https://api.github.com",
            headers=headers,
            timeout=httpx.Timeout(timeout_seconds),
            transport=transport,
            follow_redirects=False,
            trust_env=False,
        )

    def register(self, registry: ConnectorRegistry) -> None:
        registry.register_tool(
            ToolDefinition(
                name="github.get_repository",
                connector=self.name,
                description="Read metadata for an allow-listed GitHub repository.",
                arguments_model=GitHubArguments,
                permission=ToolPermission.READ,
                side_effect=ToolSideEffect.READ_ONLY,
            ),
            self,
        )
        registry.register_tool(
            ToolDefinition(
                name="github.get_file",
                connector=self.name,
                description="Read a text file from an allow-listed GitHub repository.",
                arguments_model=GitHubFileArguments,
                permission=ToolPermission.READ,
                side_effect=ToolSideEffect.READ_ONLY,
            ),
            self,
        )

    def _require_allowed_repository(self, repository: str) -> str:
        if not _REPOSITORY_RE.fullmatch(repository):
            raise ConnectorExecutionError("INVALID_REPOSITORY", ToolOutcome.FAILED)
        normalized = repository.lower()
        if normalized not in self._allowed_repositories:
            raise ConnectorExecutionError("REPOSITORY_NOT_ALLOWLISTED", ToolOutcome.FAILED)
        return normalized

    @staticmethod
    def _raise_http_error(response: httpx.Response) -> None:
        if not response.is_success:
            # Do not persist raw GitHub response text; it can contain private metadata.
            raise ConnectorExecutionError(
                f"GITHUB_HTTP_{response.status_code}",
                ToolOutcome.FAILED,
            )

    def invoke(
        self,
        arguments: BaseModel,
        context: ConnectorExecutionContext,
    ) -> dict[str, Any]:
        if isinstance(arguments, GitHubFileArguments):
            return self.get_file(arguments, context)
        if isinstance(arguments, GitHubArguments):
            return self.get_repository(arguments, context)
        raise ConnectorExecutionError("INVALID_GITHUB_TOOL_ARGUMENTS", ToolOutcome.FAILED)

    def get_repository(
        self,
        arguments: GitHubArguments,
        _context: ConnectorExecutionContext,
    ) -> dict[str, Any]:
        repository = self._require_allowed_repository(arguments.repository)
        try:
            response = self._client.get(f"/repos/{repository}")
            self._raise_http_error(response)
            if len(response.content) > _MAX_API_RESPONSE_BYTES:
                raise ConnectorExecutionError("GITHUB_RESPONSE_TOO_LARGE", ToolOutcome.FAILED)
            payload = response.json()
        except ConnectorExecutionError:
            raise
        except httpx.TimeoutException as exc:
            raise ConnectorExecutionError("GITHUB_TIMEOUT", ToolOutcome.UNKNOWN) from exc
        except httpx.RequestError as exc:
            raise ConnectorExecutionError("GITHUB_TRANSPORT_ERROR", ToolOutcome.UNKNOWN) from exc
        except (ValueError, TypeError) as exc:
            raise ConnectorExecutionError("GITHUB_INVALID_RESPONSE", ToolOutcome.FAILED) from exc

        if not isinstance(payload, dict):
            raise ConnectorExecutionError("GITHUB_INVALID_RESPONSE", ToolOutcome.FAILED)
        return {
            "full_name": payload.get("full_name"),
            "description": payload.get("description"),
            "default_branch": payload.get("default_branch"),
            "private": payload.get("private"),
            "html_url": payload.get("html_url"),
        }

    def get_file(
        self,
        arguments: GitHubFileArguments,
        _context: ConnectorExecutionContext,
    ) -> dict[str, Any]:
        repository = self._require_allowed_repository(arguments.repository)
        path = arguments.path
        if (
            path.startswith("/")
            or "\\" in path
            or any(part in {"", ".", ".."} for part in path.split("/"))
            or PurePosixPath(path).is_absolute()
        ):
            raise ConnectorExecutionError("INVALID_REPOSITORY_PATH", ToolOutcome.FAILED)

        escaped_path = quote(path, safe="/")
        try:
            response = self._client.get(f"/repos/{repository}/contents/{escaped_path}")
            self._raise_http_error(response)
            if len(response.content) > _MAX_API_RESPONSE_BYTES:
                raise ConnectorExecutionError("GITHUB_RESPONSE_TOO_LARGE", ToolOutcome.FAILED)
            payload = response.json()
        except ConnectorExecutionError:
            raise
        except httpx.TimeoutException as exc:
            raise ConnectorExecutionError("GITHUB_TIMEOUT", ToolOutcome.UNKNOWN) from exc
        except httpx.RequestError as exc:
            raise ConnectorExecutionError("GITHUB_TRANSPORT_ERROR", ToolOutcome.UNKNOWN) from exc
        except (ValueError, TypeError) as exc:
            raise ConnectorExecutionError("GITHUB_INVALID_RESPONSE", ToolOutcome.FAILED) from exc

        if not isinstance(payload, dict) or payload.get("type") != "file":
            raise ConnectorExecutionError("GITHUB_PATH_IS_NOT_A_FILE", ToolOutcome.FAILED)
        if payload.get("encoding") != "base64" or not isinstance(payload.get("content"), str):
            raise ConnectorExecutionError("GITHUB_UNSUPPORTED_FILE_ENCODING", ToolOutcome.FAILED)

        try:
            raw = base64.b64decode("".join(payload["content"].split()), validate=True)
            if len(raw) > _MAX_FILE_BYTES:
                raise ConnectorExecutionError("GITHUB_FILE_TOO_LARGE", ToolOutcome.FAILED)
            content = raw.decode("utf-8")
        except (binascii.Error, UnicodeDecodeError) as exc:
            raise ConnectorExecutionError("GITHUB_INVALID_FILE_CONTENT", ToolOutcome.FAILED) from exc

        return {
            "repository": repository,
            "path": path,
            "sha": payload.get("sha"),
            "size": len(raw),
            "content": content,
        }

    def close(self) -> None:
        self._client.close()
