"""Tolerate common LLM output shapes: null arguments, flat final answer."""

from app.agent.runtime import AgentDecision, PlanStep, TodoItem


def test_flat_final_answer_is_wrapped():
    d = AgentDecision.model_validate(
        {"action": "final", "summary": "hi", "findings": ["x"], "evidence": []}
    )
    assert d.final_answer is not None
    assert d.final_answer.summary == "hi"
    assert d.final_answer.findings == ["x"]


def test_nested_final_answer_preserved():
    d = AgentDecision.model_validate(
        {"action": "final", "final_answer": {"summary": "ok"}}
    )
    assert d.final_answer.summary == "ok"


def test_null_arguments_coerced_to_empty_dict():
    d = AgentDecision.model_validate(
        {"action": "final", "arguments": None, "final_answer": {"summary": "ok"}}
    )
    assert d.arguments == {}
    assert TodoItem.model_validate({"id": "a", "title": "t", "arguments": None}).arguments == {}
    assert PlanStep.model_validate({"id": "a", "title": "t", "arguments": None}).arguments == {}