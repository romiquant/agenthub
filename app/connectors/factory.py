from dataclasses import dataclass

from app.config import Settings
from app.connectors.github import GitHubConnector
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

    return ConnectorRuntime(registry=registry, connectors=connectors)
