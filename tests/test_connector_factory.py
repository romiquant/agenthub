from app.config import Settings
from app.connectors.factory import create_connector_runtime


def test_connector_factory_registers_only_server_allowlisted_repositories():
    settings = Settings(
        github_allowed_repositories="romiquant/agenthub, octocat/example",
        github_token="secret-test-token",
        github_timeout_seconds=5,
    )

    runtime = create_connector_runtime(settings)
    try:
        definitions = {tool.name: tool for tool in runtime.registry.list_tools()}
        assert set(definitions) == {
            "github.get_repository",
            "github.get_file",
            "code.execute_python",
        }
        assert definitions["github.get_repository"].permission.value == "read"
        assert definitions["github.get_file"].side_effect.value == "READ_ONLY"
    finally:
        runtime.close()


def test_connector_factory_registers_no_remote_tools_without_allowlist():
    runtime = create_connector_runtime(Settings(github_allowed_repositories=""))
    try:
        # No remote tools without an allow-list; the local sandboxed code
        # tool is always registered but WRITE-gated out of read-only Skills.
        assert [t.name for t in runtime.registry.list_tools()] == [
            "code.execute_python"
        ]
    finally:
        runtime.close()
