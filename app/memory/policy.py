import re
from dataclasses import dataclass
from enum import StrEnum


class MemoryType(StrEnum):
    SEMANTIC = "semantic"
    EPISODIC = "episodic"
    PROCEDURAL = "procedural"


class WriteIntent(StrEnum):
    EXPLICIT_USER_REQUEST = "explicit_user_request"
    RUNTIME_RECOMMENDATION = "runtime_recommendation"
    TASK_LOCAL = "task_local"


class PolicyAction(StrEnum):
    ALLOW = "allow"
    REQUIRE_CONFIRMATION = "require_confirmation"
    REJECT = "reject"


@dataclass(frozen=True)
class WritePolicyDecision:
    action: PolicyAction
    reason: str


class MemoryWriteRejected(Exception):
    """Raised when a candidate violates a deterministic memory write rule."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


class MemoryConfirmationRequired(Exception):
    """Raised when a Runtime recommendation has not received user confirmation."""

    def __init__(self, memory_type: MemoryType):
        super().__init__("Runtime-recommended memory requires user confirmation")
        self.memory_type = MemoryType(memory_type)

    def response(self) -> dict[str, str]:
        return {
            "status": "confirmation_required",
            "reason": "runtime_recommendation_requires_user_confirmation",
            "memory_type": self.memory_type.value,
        }


# Defense in depth only. These patterns catch common credential formats, not every secret.
_CREDENTIAL_PATTERNS = (
    re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----", re.IGNORECASE),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_-]{20,}\b"),
    re.compile(r"\bBearer\s+[A-Za-z0-9._~+/=-]{20,}", re.IGNORECASE),
    re.compile(
        r"\b(?:api[_-]?key|access[_-]?token|refresh[_-]?token|password|passwd|"
        r"client[_-]?secret|secret[_-]?key)\b\s*[:=]\s*['\"]?[^\s'\",;]{8,}",
        re.IGNORECASE,
    ),
)


def contains_credential_like_content(text: str) -> bool:
    return any(pattern.search(text) for pattern in _CREDENTIAL_PATTERNS)


class MemoryWritePolicy:
    """Deterministic gate before any candidate is sent to the long-term memory engine."""

    def evaluate(
        self,
        *,
        text: str,
        write_intent: str,
        user_confirmed: bool,
        memory_type: str,
    ) -> WritePolicyDecision:
        try:
            intent = WriteIntent(write_intent)
            kind = MemoryType(memory_type)
        except ValueError:
            return WritePolicyDecision(PolicyAction.REJECT, "invalid_write_policy_fields")

        if contains_credential_like_content(text):
            return WritePolicyDecision(PolicyAction.REJECT, "credential_like_content_not_allowed")

        if intent is WriteIntent.TASK_LOCAL:
            return WritePolicyDecision(
                PolicyAction.REJECT,
                "task_local_context_belongs_in_runtime_checkpoint",
            )

        if intent is WriteIntent.RUNTIME_RECOMMENDATION and not user_confirmed:
            return WritePolicyDecision(
                PolicyAction.REQUIRE_CONFIRMATION,
                "runtime_recommendation_requires_user_confirmation",
            )

        # user_confirmed is meaningful only as a trusted Runtime contract:
        # it must be set from a direct user request or a real confirmation action,
        # never copied from an LLM classification result.
        return WritePolicyDecision(PolicyAction.ALLOW, f"approved_{kind.value}_memory")

    def assert_allowed(
        self,
        *,
        text: str,
        write_intent: str,
        user_confirmed: bool,
        memory_type: str,
    ) -> None:
        decision = self.evaluate(
            text=text,
            write_intent=write_intent,
            user_confirmed=user_confirmed,
            memory_type=memory_type,
        )
        if decision.action is PolicyAction.REQUIRE_CONFIRMATION:
            raise MemoryConfirmationRequired(MemoryType(memory_type))
        if decision.action is PolicyAction.REJECT:
            raise MemoryWriteRejected(decision.reason)
