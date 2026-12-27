"""Declarative Skill registry, package loading, enforcement and API tests."""

import json
from pathlib import Path

import jwt
import pytest
from fastapi.testclient import TestClient
from pydantic import BaseModel, ConfigDict

from app.agent.llm import FakeLLMProvider
from app.agent.runtime import AgentRuntime
from app.agent.skill_registry import (
    RegisteredSkill,
    SkillBudget,
    SkillDefinition,
    SkillError,
    SkillRegistry,
    load_skill_package,
    load_skill_packages,
)
from app.agent.skills import builtin_skill_registry, register_agent_skills
from app.auth import Principal
from app.config import get_settings
from app.connectors.base import ToolDefinition, ToolPermission, ToolSideEffect
from app.connectors.github import GitHubArguments, GitHubFileArguments
from app.connectors.registry import ConnectorRegistry
from app.connectors.router import ToolRouter
from app.dependencies import get_skill_registry
from app.main import app
from app.runtime.repository import InMemoryTaskRepository
from app.runtime.runner import TaskHandlerRegistry, WorkerLoop
from app.runtime.service import TaskService
from app.runtime.tool_ledger import InMemoryToolExecutionLedger
from app.runtime.worker import WorkerService

PRINCIPAL = Principal(tenant_id="skill-tenant", user_id="skill-user")
REPO_ROOT = Path(__file__).resolve().parents[1]


class _In(BaseModel):
    model_config = ConfigDict(extra="allow")
    goal: str = ""


class _Out(BaseModel):
    model_config = ConfigDict(extra="allow")
    summary: str
    skill: str
    skill_version: str


def make_skill(name="demo", version="1.0.0", **overrides) -> RegisteredSkill:
    fields = {
        "name": name,
        "version": version,
        "description": "demo skill",
        "input_schema": _In.model_json_schema(),
        "output_schema": _Out.model_json_schema(),
        "allowed_tools": ["github.get_repository"],
        "required_permission": ToolPermission.READ,
        "system_prompt": "demo prompt",
    }
    fields.update(overrides)
    return RegisteredSkill(
        definition=SkillDefinition(**fields), input_model=_In, output_model=_Out
    )


def connector_registry() -> ConnectorRegistry:
    registry = ConnectorRegistry()
    for name, model, permission in (
        ("github.get_repository", GitHubArguments, ToolPermission.READ),
        ("github.get_file", GitHubFileArguments, ToolPermission.READ),
        ("code.execute_python", GitHubArguments, ToolPermission.WRITE),
    ):
        registry.register_tool(
            ToolDefinition(
                name=name,
                connector="test",
                description=name,
                arguments_model=model,
                permission=permission,
                side_effect=ToolSideEffect.READ_ONLY,
            ),
            _NoopExecutor(),
        )
    return registry


class _NoopExecutor:
    def invoke(self, arguments, context):
        return {}


# -- registry -----------------------------------------------------------

def test_registry_multi_version_and_default_resolution():
    registry = SkillRegistry()
    registry.register(make_skill(version="1.0.0"))
    registry.register(make_skill(version="1.2.0"))
    registry.register(make_skill(version="2.0.0"))
    assert registry.resolve("demo").version == "2.0.0"
    assert registry.resolve("demo", "1.2.0").version == "1.2.0"
    with pytest.raises(SkillError) as exc:
        registry.resolve("demo", "9.9.9")
    assert exc.value.code == "SKILL_NOT_FOUND"


def test_registry_explicit_default_wins_over_highest():
    registry = SkillRegistry()
    registry.register(make_skill(version="1.0.0", default=True))
    registry.register(make_skill(version="2.0.0"))
    assert registry.resolve("demo").version == "1.0.0"
    with pytest.raises(SkillError) as exc:
        registry.register(make_skill(version="3.0.0", default=True))
    assert exc.value.code == "SKILL_DEFAULT_CONFLICT"


def test_registry_duplicate_version_conflicts():
    registry = SkillRegistry()
    registry.register(make_skill())
    with pytest.raises(SkillError) as exc:
        registry.register(make_skill())
    assert exc.value.code == "SKILL_VERSION_CONFLICT"


def test_definition_rejects_bad_name_and_version():
    with pytest.raises(Exception):
        make_skill(name="Bad Name")
    with pytest.raises(Exception):
        make_skill(version="1.0")


def test_builtin_skills_declared():
    registry = builtin_skill_registry()
    assert registry.names() == ["agent_execution", "code_analysis"]
    code = registry.resolve("code_analysis")
    assert code.definition.allowed_tools == [
        "github.get_repository",
        "github.get_file",
    ]
    assert code.definition.eval_dataset


# -- package loading ------------------------------------------------------

def write_package(root: Path, manifest: dict, prompt="prompt text") -> Path:
    package = root / manifest.get("name", "pkg")
    package.mkdir(parents=True)
    (package / "skill.json").write_text(json.dumps(manifest))
    if prompt is not None:
        (package / "prompt.md").write_text(prompt)
    return package


BASE_MANIFEST = {
    "name": "pkg-skill",
    "version": "0.1.0",
    "description": "package skill",
    "input_schema": {
        "type": "object",
        "required": ["repository"],
        "properties": {"repository": {"type": "string"}},
    },
    "output_schema": {"type": "object", "required": ["summary"]},
    "allowed_tools": ["github.get_repository"],
    "required_permission": "read",
}


def test_package_loads_and_validates_input(tmp_path):
    package = write_package(tmp_path, dict(BASE_MANIFEST))
    skill = load_skill_package(package, connectors=connector_registry())
    assert skill.definition.system_prompt == "prompt text"
    assert skill.validate_input({"repository": "a/b"})["repository"] == "a/b"
    with pytest.raises(SkillError) as exc:
        skill.validate_input({})
    assert exc.value.code == "SKILL_INPUT_INVALID"


def test_package_unknown_tool_rejected(tmp_path):
    manifest = dict(BASE_MANIFEST, allowed_tools=["nope.tool"])
    package = write_package(tmp_path, manifest)
    with pytest.raises(SkillError) as exc:
        load_skill_package(package, connectors=connector_registry())
    assert exc.value.code == "SKILL_TOOL_UNKNOWN"


def test_package_permission_above_ceiling_rejected(tmp_path):
    manifest = dict(
        BASE_MANIFEST,
        allowed_tools=["code.execute_python"],
        required_permission="write",
    )
    package = write_package(tmp_path, manifest)
    with pytest.raises(SkillError) as exc:
        load_skill_package(
            package,
            connectors=connector_registry(),
            max_permission=ToolPermission.READ,
        )
    assert exc.value.code == "SKILL_PERMISSION_EXCEEDS_CEILING"


def test_package_tool_permission_above_skill_rejected(tmp_path):
    manifest = dict(BASE_MANIFEST, allowed_tools=["code.execute_python"])
    package = write_package(tmp_path, manifest)
    with pytest.raises(SkillError) as exc:
        load_skill_package(
            package,
            connectors=connector_registry(),
            max_permission=ToolPermission.WRITE,
        )
    assert exc.value.code == "SKILL_TOOL_PERMISSION_EXCEEDS_SKILL"


def test_package_missing_prompt_rejected(tmp_path):
    package = write_package(tmp_path, dict(BASE_MANIFEST), prompt=None)
    with pytest.raises(SkillError) as exc:
        load_skill_package(package)
    assert exc.value.code == "SKILL_PACKAGE_INVALID"


def test_example_package_in_repo_loads():
    skill = load_skill_package(
        REPO_ROOT / "skills" / "repo-brief", connectors=connector_registry()
    )
    assert skill.name == "repo-brief"
    registry = SkillRegistry()
    loaded = load_skill_packages(
        REPO_ROOT / "skills", registry, connectors=connector_registry()
    )
    assert [s.name for s in loaded] == ["repo-brief"]


# -- runtime enforcement ---------------------------------------------------

class FakeGitHub:
    def __init__(self, content="# hi"):
        self.calls = []
        self.content = content

    def invoke(self, arguments, context):
        self.calls.append(type(arguments).__name__)
        if isinstance(arguments, GitHubFileArguments):
            return {
                "repository": arguments.repository,
                "path": arguments.path,
                "sha": "x",
                "size": 1,
                "content": self.content,
            }
        return {
            "full_name": arguments.repository,
            "description": "d",
            "default_branch": "main",
            "private": False,
            "html_url": "https://example.invalid",
        }


def make_loop(registry=None, llm=None, content="# hi"):
    repository = InMemoryTaskRepository()
    tasks = TaskService(repository)
    worker = WorkerService(repository, lease_seconds=30)
    ledger = InMemoryToolExecutionLedger(repository)
    github = FakeGitHub(content=content)
    connectors = ConnectorRegistry()
    for name, model in (
        ("github.get_repository", GitHubArguments),
        ("github.get_file", GitHubFileArguments),
    ):
        connectors.register_tool(
            ToolDefinition(
                name=name,
                connector="github",
                description=name,
                arguments_model=model,
                permission=ToolPermission.READ,
                side_effect=ToolSideEffect.READ_ONLY,
            ),
            github,
        )
    runtime = AgentRuntime(
        llm=llm or FakeLLMProvider(),
        router=ToolRouter(connectors),
        allowed_tools={"github.get_repository", "github.get_file"},
        allowed_permissions={ToolPermission.READ},
    )
    handlers = TaskHandlerRegistry()
    register_agent_skills(handlers, runtime, registry=registry)
    loop = WorkerLoop(
        worker, handlers, "worker-a", heartbeat_interval=0.05, tool_ledger=ledger
    )
    return tasks, loop, github


def test_skill_allowlist_narrows_runtime_tools():
    registry = SkillRegistry()
    registry.register(make_skill(name="narrow", allowed_tools=["github.get_repository"]))
    tasks, loop, github = make_loop(registry=registry)
    tasks.submit(
        PRINCIPAL,
        "narrow",
        {"goal": "Analyze", "repository": "romiquant/agenthub", "paths": ["README.md"]},
    )
    outcome = loop.run_once()
    # The loop wants github.get_file too; the declaration denies it.
    # Denied tools never execute, the denial is recorded, and the loop
    # reroutes (drops the todo) instead of failing outright.
    assert outcome["status"] == "succeeded"
    result = outcome["task"]["result"]
    assert [d["tool_name"] for d in result["denied_tool_calls"]] == [
        "github.get_file"
    ]
    assert github.calls == ["GitHubArguments"]


def test_skill_input_validation_structured_error():
    tasks, loop, github = make_loop()
    tasks.submit(PRINCIPAL, "code_analysis", {"goal": "x", "repository": "no-slash"})
    outcome = loop.run_once()
    assert outcome["status"] == "failed"
    assert github.calls == []


def test_skill_budget_token_termination():
    registry = SkillRegistry()
    registry.register(
        make_skill(
            name="tiny",
            allowed_tools=["github.get_repository", "github.get_file"],
            budget=SkillBudget(max_tokens=256, max_steps=16),
        )
    )
    tasks, loop, _ = make_loop(registry=registry, content="x" * 8000)
    tasks.submit(
        PRINCIPAL,
        "tiny",
        {
            "goal": "Analyze the repository structure in depth " * 20,
            "repository": "romiquant/agenthub",
            "paths": ["README.md"],
        },
    )
    outcome = loop.run_once()
    assert outcome["status"] == "failed"


def test_skill_version_pinning_via_task_input():
    registry = builtin_skill_registry()
    registry.register(
        make_skill(
            name="code_analysis",
            version="2.0.0",
            allowed_tools=["github.get_repository", "github.get_file"],
        )
    )
    tasks, loop, _ = make_loop(registry=registry)
    tasks.submit(
        PRINCIPAL,
        "code_analysis",
        {
            "goal": "Analyze",
            "repository": "romiquant/agenthub",
            "paths": [],
            "skill_version": "2.0.0",
        },
    )
    outcome = loop.run_once()
    assert outcome["status"] == "succeeded"
    assert outcome["task"]["result"]["skill_version"] == "2.0.0"


def test_package_skill_runs_end_to_end():
    registry = builtin_skill_registry()
    load_skill_packages(
        REPO_ROOT / "skills", registry, connectors=connector_registry()
    )
    tasks, loop, github = make_loop(registry=registry)
    tasks.submit(
        PRINCIPAL,
        "repo-brief",
        {"goal": "Brief", "repository": "romiquant/agenthub", "paths": ["README.md"]},
    )
    outcome = loop.run_once()
    assert outcome["status"] == "succeeded"
    result = outcome["task"]["result"]
    assert result["skill"] == "repo-brief"
    assert result["skill_version"] == "1.0.0"
    assert github.calls


# -- API -------------------------------------------------------------------

def token(role=None):
    claims = {"sub": "alice", "tenant_id": "acme", "exp": 4102444800}
    if role:
        claims["role"] = role
    return jwt.encode(claims, get_settings().jwt_secret, algorithm="HS256")


@pytest.fixture()
def client():
    app.dependency_overrides[get_skill_registry] = builtin_skill_registry
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_skills_api_lists_without_prompt(client):
    response = client.get(
        "/api/v1/skills", headers={"Authorization": f"Bearer {token()}"}
    )
    assert response.status_code == 200
    skills = response.json()["skills"]
    assert {s["name"] for s in skills} == {"agent_execution", "code_analysis"}
    assert all("system_prompt" not in s for s in skills)
    assert all(s["version"] == "1.0.0" for s in skills)


def test_skills_api_detail_prompt_admin_only(client):
    headers = {"Authorization": f"Bearer {token()}"}
    response = client.get("/api/v1/skills/code_analysis", headers=headers)
    assert response.status_code == 200
    assert "system_prompt" not in response.json()
    assert response.json()["allowed_tools"] == [
        "github.get_repository",
        "github.get_file",
    ]
    admin = {"Authorization": f"Bearer {token(role='admin')}"}
    response = client.get("/api/v1/skills/code_analysis", headers=admin)
    assert "system_prompt" in response.json()


def test_skills_api_requires_auth_and_404(client):
    assert client.get("/api/v1/skills").status_code == 401
    headers = {"Authorization": f"Bearer {token()}"}
    assert client.get("/api/v1/skills/nope", headers=headers).status_code == 404
    assert (
        client.get("/api/v1/skills/code_analysis?version=9.9.9", headers=headers)
        .status_code
        == 404
    )
