"""LLM provider abstraction.

Providers return a parsed JSON object; structured-output validation happens
in the Agent runtime with Pydantic models, so a malformed model response can
never silently become an action.
"""

import json
import re
from typing import Any, Protocol

import httpx


class LLMError(Exception):
    def __init__(self, code: str, *, retryable: bool = False):
        super().__init__(code)
        self.code = code
        self.retryable = retryable


class LLMProvider(Protocol):
    name: str

    def complete_json(self, *, system: str, user: str) -> dict[str, Any]: ...


class OpenAICompatibleProvider:
    """Chat-completions provider for OpenAI and compatible endpoints."""

    name = "openai-compatible"

    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        base_url: str = "https://api.openai.com/v1",
        timeout_seconds: float = 60.0,
        transport: httpx.BaseTransport | None = None,
    ):
        if not api_key:
            raise ValueError("api_key is required for the OpenAI-compatible provider")
        if not model:
            raise ValueError("model is required")
        self._model = model
        self._client = httpx.Client(
            base_url=base_url.rstrip("/"),
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            timeout=httpx.Timeout(timeout_seconds),
            transport=transport,
            follow_redirects=False,
            trust_env=False,
        )

    def complete_json(self, *, system: str, user: str) -> dict[str, Any]:
        try:
            response = self._client.post(
                "/chat/completions",
                json={
                    "model": self._model,
                    "temperature": 0,
                    "response_format": {"type": "json_object"},
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                },
            )
        except httpx.TimeoutException as exc:
            raise LLMError("LLM_TIMEOUT", retryable=True) from exc
        except httpx.RequestError as exc:
            raise LLMError("LLM_TRANSPORT_ERROR", retryable=True) from exc
        if response.status_code == 429 or response.status_code >= 500:
            raise LLMError(f"LLM_HTTP_{response.status_code}", retryable=True)
        if not response.is_success:
            raise LLMError(f"LLM_HTTP_{response.status_code}")
        try:
            payload = response.json()
            content = payload["choices"][0]["message"]["content"]
            parsed = json.loads(content)
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise LLMError("LLM_INVALID_JSON", retryable=True) from exc
        if not isinstance(parsed, dict):
            raise LLMError("LLM_INVALID_JSON", retryable=True)
        return parsed

    def close(self) -> None:
        self._client.close()


def _extract_state(user: str) -> dict[str, Any]:
    """Fake provider input contract: the runtime embeds a JSON state block."""
    match = re.search(r"<state>\n(.*?)\n</state>", user, re.DOTALL)
    if not match:
        return {}
    try:
        parsed = json.loads(match.group(1))
    except ValueError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


class FakeLLMProvider:
    """Deterministic offline provider.

    It implements the same Planner/Executor/Reviewer decision rules from the
    structured state the runtime passes in, so the full chain (planning,
    tool routing through the ledger, checkpointing, review) runs and is
    evaluated without any API key. It is a rule-based stand-in for a model,
    not a source of canned task answers: decisions derive from the task
    input and the observations collected so far.
    """

    name = "fake"

    def complete_json(self, *, system: str, user: str) -> dict[str, Any]:
        state = _extract_state(user)
        if "ROLE: PLANNER" in system:
            return self._plan(state)
        if "ROLE: EXECUTOR" in system:
            return self._execute(state)
        if "ROLE: REVIEWER" in system:
            return self._review(state)
        raise LLMError("FAKE_PROVIDER_UNKNOWN_ROLE")

    @staticmethod
    def _plan(state: dict[str, Any]) -> dict[str, Any]:
        task_input = state.get("task_input") or {}
        repository = task_input.get("repository")
        paths = task_input.get("paths") or []
        steps: list[dict[str, Any]] = []
        if repository:
            steps.append(
                {
                    "id": "repo-metadata",
                    "title": f"Read repository metadata for {repository}",
                    "tool_name": "github.get_repository",
                    "arguments": {"repository": repository},
                }
            )
            for index, path in enumerate(paths):
                steps.append(
                    {
                        "id": f"file-{index}",
                        "title": f"Read {path}",
                        "tool_name": "github.get_file",
                        "arguments": {"repository": repository, "path": path},
                    }
                )
        if state.get("knowledge_citations"):
            steps.append(
                {
                    "id": "knowledge",
                    "title": "Ground the answer in retrieved knowledge",
                    "tool_name": None,
                    "arguments": {},
                }
            )
        if not steps:
            steps.append(
                {
                    "id": "answer",
                    "title": "Answer from available context",
                    "tool_name": None,
                    "arguments": {},
                }
            )
        return {
            "goal": state.get("goal", ""),
            "steps": steps,
            "success_criteria": [
                "Every planned tool step has a recorded observation",
                "The final answer cites the evidence it used",
            ],
        }

    @staticmethod
    def _execute(state: dict[str, Any]) -> dict[str, Any]:
        plan = state.get("plan") or {}
        observations = state.get("observations") or []
        done_steps = {item.get("step_id") for item in observations}
        for step in plan.get("steps", []):
            if step.get("tool_name") and step.get("id") not in done_steps:
                return {
                    "action": "tool_call",
                    "step_id": step["id"],
                    "tool_name": step["tool_name"],
                    "arguments": step.get("arguments") or {},
                    "rationale": step.get("title", ""),
                    "final_answer": None,
                }
        return {
            "action": "final",
            "step_id": None,
            "tool_name": None,
            "arguments": {},
            "rationale": "All planned tool steps have observations",
            "final_answer": FakeLLMProvider._compose_answer(state),
        }

    @staticmethod
    def _compose_answer(state: dict[str, Any]) -> dict[str, Any]:
        observations = state.get("observations") or []
        findings: list[str] = []
        evidence: list[dict[str, Any]] = []
        repository = None
        for item in observations:
            result = item.get("result") or {}
            tool = item.get("tool_name")
            if tool == "github.get_repository":
                repository = result.get("full_name")
                findings.append(
                    "Repository "
                    f"{result.get('full_name')} (default branch "
                    f"{result.get('default_branch')}, private={result.get('private')}): "
                    f"{result.get('description') or 'no description'}"
                )
                evidence.append({"tool": tool, "ref": result.get("html_url")})
            elif tool == "github.get_file":
                content = str(result.get("content") or "")
                first_lines = [
                    line.strip() for line in content.splitlines() if line.strip()
                ][:3]
                findings.append(
                    f"{result.get('path')} ({result.get('size')} bytes) starts with: "
                    + " / ".join(first_lines)
                )
                evidence.append(
                    {"tool": tool, "ref": f"{result.get('repository')}:{result.get('path')}"}
                )
            else:
                findings.append(f"{tool} returned {sorted(result.keys())}")
                evidence.append({"tool": tool, "ref": item.get("step_id")})
        for citation in state.get("knowledge_citations") or []:
            findings.append(f"Knowledge source {citation} supports the analysis")
            evidence.append({"tool": "knowledge.search", "ref": citation})
        summary = (
            f"Analysis of {repository} based on {len(observations)} tool observations."
            if repository
            else f"Completed with {len(observations)} tool observations."
        )
        if state.get("review_issues"):
            summary += " Revised after reviewer feedback: " + "; ".join(
                str(issue) for issue in state["review_issues"]
            )
        return {"summary": summary, "findings": findings, "evidence": evidence}

    @staticmethod
    def _review(state: dict[str, Any]) -> dict[str, Any]:
        plan = state.get("plan") or {}
        observations = state.get("observations") or []
        done_steps = {item.get("step_id") for item in observations}
        missing = [
            step["id"]
            for step in plan.get("steps", [])
            if step.get("tool_name") and step["id"] not in done_steps
        ]
        answer = state.get("final_answer") or {}
        issues: list[str] = []
        if missing:
            issues.append(f"Missing observations for steps: {', '.join(missing)}")
        if not answer.get("summary"):
            issues.append("Final answer has no summary")
        if observations and not answer.get("evidence"):
            issues.append("Final answer does not cite tool evidence")
        return {"approved": not issues, "issues": issues}
