from dataclasses import dataclass

from app.config import Settings
from app.connectors.code_execution import CodeExecutionConnector
from app.connectors.github import GitHubConnector
from app.runtime.sandbox import GVisorSandboxExecutor, SandboxLimits
from app.connectors.registry import ConnectorRegistry


@dataclass
class ConnectorRuntime:
    registry: ConnectorRegistry
    connectors: list[object]

    def close(self) -> None:
        for connector in self.connectors:
            close = getattr(connector, "close", None)
            if callable(close):
                close()


def create_connector_runtime(settings: Settings) -> ConnectorRuntime:
    registry = ConnectorRegistry()
    connectors: list[object] = []

    allowed_repositories = {
        item.strip().lower()
        for item in settings.github_allowed_repositories.split(",")
        if item.strip()
    }
    if allowed_repositories:
        github = GitHubConnector(
            allowed_repositories=allowed_repositories,
            token=settings.github_token,
            timeout_seconds=settings.github_timeout_seconds,
        )
        github.register(registry)
        connectors.append(github)

    sandbox = GVisorSandboxExecutor(
        enabled=settings.sandbox_enabled,
        runsc_path=settings.sandbox_runsc_path,
        ignore_cgroups=settings.sandbox_ignore_cgroups,
        limits=SandboxLimits(
            timeout_seconds=settings.sandbox_timeout_seconds,
            cpu_seconds=settings.sandbox_cpu_seconds,
            memory_mb=settings.sandbox_memory_mb,
            file_size_mb=settings.sandbox_file_size_mb,
            max_processes=settings.sandbox_max_processes,
            output_bytes=settings.sandbox_output_bytes,
        ),
    )
    code_connector = CodeExecutionConnector(sandbox)
    code_connector.register(registry)
    connectors.append(code_connector)

    return ConnectorRuntime(registry=registry, connectors=connectors)
