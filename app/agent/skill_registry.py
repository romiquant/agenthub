"""Declarative Skill registry: versioned capability declarations.

A Skill is a declaration, not code: name, semantic version, input/output
JSON Schemas, tool allow-list, required permission class, system prompt,
eval-set reference and execution budget. The runtime enforces the
declaration (allow-list intersection, input/output validation, budget
termination); the registry owns versioning and conflict detection;
packages on disk (``skill.yaml``/``skill.json`` + prompt file) are
validated against the Connector Registry before they can register, so a
Skill can never declare tools that do not exist or permissions above the
deployment ceiling.
"""

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from app.connectors.base import ToolPermission
from app.connectors.registry import ConnectorRegistry

PERMISSION_RANK = {ToolPermission.READ: 0, ToolPermission.WRITE: 1, ToolPermission.ADMIN: 2}
_SEMVER = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")
_NAME = re.compile(r"^[a-z][a-z0-9_-]*$")


class SkillError(Exception):
    """Structured Skill failure; ``code`` is stable, ``details`` machine-readable."""

    def __init__(self, code: str, message: str, details: Any = None):
        super().__init__(message)
        self.code = code
        self.details = details


class SkillBudget(BaseModel):
    model_config = ConfigDict(extra="forbid")

    timeout_seconds: float = Field(default=300.0, gt=0, le=3600)
    max_steps: int = Field(default=16, ge=1, le=128)
    max_tokens: int = Field(default=16384, ge=256)
    max_review_rounds: int = Field(default=2, ge=0, le=8)


class SkillDefinition(BaseModel):
    """The declaration. Schemas are JSON Schema dicts (generated from
    Pydantic models for built-ins, authored in the package for disk Skills).
    ``allowed_tools`` may contain ``"*"`` meaning every tool at or below
    ``required_permission``; explicit names are preferred."""

    model_config = ConfigDict(extra="forbid")

    name: str
    version: str
    description: str = Field(min_length=1, max_length=1024)
    input_schema: dict[str, Any]
    output_schema: dict[str, Any]
    allowed_tools: list[str] = Field(default_factory=list)
    required_permission: ToolPermission = ToolPermission.READ
    system_prompt: str = Field(min_length=1, max_length=32768)
    eval_dataset: str | None = None
    budget: SkillBudget = Field(default_factory=SkillBudget)
    default: bool = False

    @field_validator("name")
    @classmethod
    def _valid_name(cls, value: str) -> str:
        if not _NAME.match(value):
            raise ValueError("skill name must match ^[a-z][a-z0-9_-]*$")
        return value

    @field_validator("version")
    @classmethod
    def _valid_version(cls, value: str) -> str:
        if not _SEMVER.match(value):
            raise ValueError("skill version must be semantic (MAJOR.MINOR.PATCH)")
        return value

    @property
    def version_key(self) -> tuple[int, int, int]:
        major, minor, patch = self.version.split(".")
        return int(major), int(minor), int(patch)

    def public_dict(self, *, include_prompt: bool = False) -> dict[str, Any]:
        data = self.model_dump(mode="json")
        if not include_prompt:
            data.pop("system_prompt", None)
        return data


def _schema_errors(schema: dict[str, Any], value: Any, path: str = "$") -> list[str]:
    """Minimal JSON-Schema validation (type/required/properties/items/enum).

    Enough to enforce package-declared contracts without a new dependency;
    built-in Skills validate through their Pydantic models instead.
    """
    errors: list[str] = []
    expected = schema.get("type")
    type_ok = {
        "object": isinstance(value, dict),
        "array": isinstance(value, list),
        "string": isinstance(value, str),
        "integer": isinstance(value, int) and not isinstance(value, bool),
        "number": isinstance(value, (int, float)) and not isinstance(value, bool),
        "boolean": isinstance(value, bool),
        "null": value is None,
    }
    if expected in type_ok and not type_ok[expected]:
        return [f"{path}: expected {expected}"]
    if "enum" in schema and value not in schema["enum"]:
        errors.append(f"{path}: not in enum {schema['enum']}")
    if isinstance(value, dict):
        for key in schema.get("required", []):
            if key not in value:
                errors.append(f"{path}.{key}: required")
        properties = schema.get("properties", {})
        if schema.get("additionalProperties") is False:
            for key in value:
                if key not in properties:
                    errors.append(f"{path}.{key}: additional property not allowed")
        for key, subschema in properties.items():
            if key in value and isinstance(subschema, dict):
                errors += _schema_errors(subschema, value[key], f"{path}.{key}")
    if isinstance(value, list) and isinstance(schema.get("items"), dict):
        for index, item in enumerate(value):
            errors += _schema_errors(schema["items"], item, f"{path}[{index}]")
    if isinstance(value, str) and schema.get("minLength", 0) > len(value):
        errors.append(f"{path}: shorter than minLength {schema['minLength']}")
    return errors


@dataclass(frozen=True)
class RegisteredSkill:
    definition: SkillDefinition
    input_model: type[BaseModel] | None = None
    output_model: type[BaseModel] | None = None

    @property
    def name(self) -> str:
        return self.definition.name

    @property
    def version(self) -> str:
        return self.definition.version

    def validate_input(self, task_input: dict[str, Any]) -> dict[str, Any]:
        if self.input_model is not None:
            try:
                return self.input_model.model_validate(task_input).model_dump()
            except ValidationError as exc:
                raise SkillError(
                    "SKILL_INPUT_INVALID",
                    f"input for skill {self.name}@{self.version} failed validation",
                    details=[
                        {"loc": list(e["loc"]), "msg": e["msg"], "type": e["type"]}
                        for e in exc.errors()
                    ],
                ) from exc
        errors = _schema_errors(self.definition.input_schema, task_input)
        if errors:
            raise SkillError(
                "SKILL_INPUT_INVALID",
                f"input for skill {self.name}@{self.version} failed validation",
                details=errors,
            )
        return dict(task_input)

    def validate_output(self, result: dict[str, Any]) -> None:
        if self.output_model is not None:
            try:
                self.output_model.model_validate(result)
                return
            except ValidationError as exc:
                raise SkillError(
                    "SKILL_OUTPUT_INVALID",
                    f"output of skill {self.name}@{self.version} failed validation",
                    details=[
                        {"loc": list(e["loc"]), "msg": e["msg"], "type": e["type"]}
                        for e in exc.errors()
                    ],
                ) from exc
        errors = _schema_errors(self.definition.output_schema, result)
        if errors:
            raise SkillError(
                "SKILL_OUTPUT_INVALID",
                f"output of skill {self.name}@{self.version} failed validation",
                details=errors,
            )


class SkillRegistry:
    """Multi-version registry. Default resolution: explicit ``default``
    flag wins, otherwise the highest semantic version."""

    def __init__(self):
        self._skills: dict[tuple[str, str], RegisteredSkill] = {}

    def register(self, skill: RegisteredSkill) -> RegisteredSkill:
        key = (skill.name, skill.version)
        if key in self._skills:
            raise SkillError(
                "SKILL_VERSION_CONFLICT",
                f"skill {skill.name}@{skill.version} is already registered",
            )
        if skill.definition.default:
            for existing in self._skills.values():
                if existing.name == skill.name and existing.definition.default:
                    raise SkillError(
                        "SKILL_DEFAULT_CONFLICT",
                        f"skill {skill.name} already has default "
                        f"{existing.version}; cannot also default {skill.version}",
                    )
        self._skills[key] = skill
        return skill

    def resolve(self, name: str, version: str | None = None) -> RegisteredSkill:
        if version is not None:
            skill = self._skills.get((name, version))
            if skill is None:
                raise SkillError(
                    "SKILL_NOT_FOUND", f"skill {name}@{version} is not registered"
                )
            return skill
        candidates = [s for s in self._skills.values() if s.name == name]
        if not candidates:
            raise SkillError("SKILL_NOT_FOUND", f"skill {name} is not registered")
        defaults = [s for s in candidates if s.definition.default]
        if defaults:
            return defaults[0]
        return max(candidates, key=lambda s: s.definition.version_key)

    def list_skills(self) -> list[RegisteredSkill]:
        return sorted(
            self._skills.values(),
            key=lambda s: (s.name, s.definition.version_key),
        )

    def names(self) -> list[str]:
        return sorted({name for name, _ in self._skills})


def validate_against_connectors(
    definition: SkillDefinition,
    connectors: ConnectorRegistry,
    *,
    max_permission: ToolPermission = ToolPermission.READ,
) -> None:
    """A Skill may only declare existing tools at or below its own
    permission, and its permission may not exceed the deployment ceiling."""
    if PERMISSION_RANK[definition.required_permission] > PERMISSION_RANK[max_permission]:
        raise SkillError(
            "SKILL_PERMISSION_EXCEEDS_CEILING",
            f"skill {definition.name} requires {definition.required_permission} "
            f"but deployment ceiling is {max_permission}",
        )
    for tool_name in definition.allowed_tools:
        if tool_name == "*":
            continue
        tool = connectors.get_tool(tool_name)
        if tool is None:
            raise SkillError(
                "SKILL_TOOL_UNKNOWN",
                f"skill {definition.name} declares unknown tool {tool_name}",
            )
        if (
            PERMISSION_RANK[tool.definition.permission]
            > PERMISSION_RANK[definition.required_permission]
        ):
            raise SkillError(
                "SKILL_TOOL_PERMISSION_EXCEEDS_SKILL",
                f"tool {tool_name} is {tool.definition.permission} but skill "
                f"{definition.name} only requires {definition.required_permission}",
            )


def load_skill_package(
    package_dir: Path,
    *,
    connectors: ConnectorRegistry | None = None,
    max_permission: ToolPermission = ToolPermission.READ,
) -> RegisteredSkill:
    """Load one Skill package directory: skill.yaml|skill.json + prompt file.

    The manifest carries every declaration field except ``system_prompt``,
    which lives in the prompt file (``prompt_file``, default ``prompt.md``)
    so prompts stay reviewable as plain text. Any integrity failure
    rejects the whole package with a specific error; nothing is
    half-registered.
    """
    package_dir = Path(package_dir)
    manifest_path = next(
        (p for p in (package_dir / "skill.yaml", package_dir / "skill.json") if p.is_file()),
        None,
    )
    if manifest_path is None:
        raise SkillError(
            "SKILL_PACKAGE_INVALID",
            f"{package_dir} contains neither skill.yaml nor skill.json",
        )
    try:
        if manifest_path.suffix == ".yaml":
            import yaml

            manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
        else:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise SkillError(
            "SKILL_PACKAGE_INVALID", f"cannot parse {manifest_path}: {exc}"
        ) from exc
    if not isinstance(manifest, dict):
        raise SkillError("SKILL_PACKAGE_INVALID", f"{manifest_path} must be a mapping")
    prompt_file = manifest.pop("prompt_file", "prompt.md")
    if not isinstance(prompt_file, str) or "/" in prompt_file or prompt_file.startswith("."):
        raise SkillError(
            "SKILL_PACKAGE_INVALID", "prompt_file must be a plain file name in the package"
        )
    prompt_path = package_dir / prompt_file
    if not prompt_path.is_file():
        raise SkillError(
            "SKILL_PACKAGE_INVALID", f"prompt file {prompt_file} missing in {package_dir}"
        )
    manifest["system_prompt"] = prompt_path.read_text(encoding="utf-8").strip()
    try:
        definition = SkillDefinition.model_validate(manifest)
    except ValidationError as exc:
        raise SkillError(
            "SKILL_PACKAGE_INVALID",
            f"invalid skill declaration in {manifest_path}",
            details=[
                {"loc": list(e["loc"]), "msg": e["msg"], "type": e["type"]}
                for e in exc.errors()
            ],
        ) from exc
    if connectors is not None:
        validate_against_connectors(
            definition, connectors, max_permission=max_permission
        )
    return RegisteredSkill(definition=definition)


def load_skill_packages(
    root: Path,
    registry: SkillRegistry,
    *,
    connectors: ConnectorRegistry | None = None,
    max_permission: ToolPermission = ToolPermission.READ,
) -> list[RegisteredSkill]:
    """Load every package directory under ``root`` (sorted, fail-fast)."""
    root = Path(root)
    if not root.is_dir():
        raise SkillError("SKILL_PACKAGE_INVALID", f"skill packages dir {root} not found")
    loaded = []
    for child in sorted(p for p in root.iterdir() if p.is_dir()):
        skill = load_skill_package(
            child, connectors=connectors, max_permission=max_permission
        )
        registry.register(skill)
        loaded.append(skill)
    return loaded
