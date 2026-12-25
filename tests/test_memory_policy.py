import pytest

from app.memory.policy import (
    MemoryType,
    MemoryWritePolicy,
    PolicyAction,
)


@pytest.fixture
def policy():
    return MemoryWritePolicy()


def test_explicit_user_request_is_allowed(policy):
    result = policy.evaluate(
        text="Remember that I prefer Python for backend services.",
        write_intent="explicit_user_request",
        user_confirmed=False,
        memory_type="semantic",
    )
    assert result.action is PolicyAction.ALLOW
    assert result.reason == "approved_semantic_memory"


def test_runtime_recommendation_requires_confirmation(policy):
    result = policy.evaluate(
        text="The user seems to prefer Python.",
        write_intent="runtime_recommendation",
        user_confirmed=False,
        memory_type="semantic",
    )
    assert result.action is PolicyAction.REQUIRE_CONFIRMATION


def test_confirmed_runtime_recommendation_is_allowed(policy):
    result = policy.evaluate(
        text="The user prefers Python for backend services.",
        write_intent="runtime_recommendation",
        user_confirmed=True,
        memory_type="procedural",
    )
    assert result.action is PolicyAction.ALLOW
    assert result.reason == "approved_procedural_memory"


@pytest.mark.parametrize(
    "text",
    [
        "api_key=sk-proj-123456789012345678901234",
        "password: correct-horse-battery-staple",
        "Authorization: Bearer abcdefghijklmnopqrstuvwxyz123456",
        "-----BEGIN RSA PRIVATE KEY-----",
        "AWS key AKIA1234567890ABCDEF",
        "GitHub token ghp_abcdefghijklmnopqrstuvwxyz123456",
    ],
)
def test_credential_like_content_is_rejected(policy, text):
    result = policy.evaluate(
        text=text,
        write_intent="explicit_user_request",
        user_confirmed=True,
        memory_type="semantic",
    )
    assert result.action is PolicyAction.REJECT
    assert result.reason == "credential_like_content_not_allowed"


def test_task_local_context_is_rejected_even_after_confirmation(policy):
    result = policy.evaluate(
        text="Use staging only for this task.",
        write_intent="task_local",
        user_confirmed=True,
        memory_type="episodic",
    )
    assert result.action is PolicyAction.REJECT
    assert result.reason == "task_local_context_belongs_in_runtime_checkpoint"


def test_invalid_policy_fields_are_rejected(policy):
    result = policy.evaluate(
        text="A normal fact.",
        write_intent="unknown",
        user_confirmed=True,
        memory_type=MemoryType.SEMANTIC.value,
    )
    assert result.action is PolicyAction.REJECT
    assert result.reason == "invalid_write_policy_fields"


def test_prompt_like_secret_description_is_not_mistaken_for_credential(policy):
    result = policy.evaluate(
        text="The team policy says API keys must never be committed.",
        write_intent="explicit_user_request",
        user_confirmed=False,
        memory_type="procedural",
    )
    assert result.action is PolicyAction.ALLOW
