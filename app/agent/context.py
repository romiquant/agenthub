"""Explicit token context budgeting for agent prompts.

The runtime previously injected a fixed top-5 memories and top-5 knowledge
snippets, each clipped at 2000 characters. That is an item-count heuristic,
not a context budget: five long CJK snippets and five short ASCII snippets
differ by an order of magnitude in prompt cost.

This module makes the budget explicit:

* :class:`HeuristicTokenEstimator` estimates token counts deterministically
  (CJK characters count ~1 token each, other text ~4 characters/token).
  It is an estimator, not a real tokenizer; inject a model-specific
  tokenizer through the :class:`TokenEstimator` protocol when exact counts
  matter. Budgeting with a conservative estimate is safe: overestimating
  only leaves slack.
* :class:`ContextBudget` splits the window into reserved output, reserved
  system prompt, and ratio-based sections (memory / knowledge /
  observations).
* :func:`allocate` fills one section greedily in relevance order with a
  fixed, testable policy:

  1. Items are considered highest score first (stable for ties).
  2. Duplicates (normalized text) are dropped, keeping the best-scored copy.
  3. An item that fits is included whole.
  4. An item that does not fit is truncated to the remaining budget --
     with an explicit marker -- only when at least ``min_truncate_tokens``
     remain; truncation fills the section and allocation stops.
  5. Otherwise the item is skipped and smaller later items may still fit.

  Every allocation returns usage statistics so callers can checkpoint and
  report exactly what entered the prompt and what was left out.
"""

import math
import re
from dataclasses import dataclass, field
from typing import Any, Protocol

TRUNCATION_MARKER = "…[truncated]"
DEFAULT_MIN_TRUNCATE_TOKENS = 64


class TokenEstimator(Protocol):
    """Replaceable token counter (heuristic by default, real tokenizer ok)."""

    def estimate(self, text: str) -> int: ...


def _is_cjk(char: str) -> bool:
    code = ord(char)
    return (
        0x4E00 <= code <= 0x9FFF  # CJK unified ideographs
        or 0x3400 <= code <= 0x4DBF  # extension A
        or 0x3040 <= code <= 0x30FF  # hiragana / katakana
        or 0xAC00 <= code <= 0xD7AF  # hangul syllables
        or 0xF900 <= code <= 0xFAFF  # compatibility ideographs
    )


class HeuristicTokenEstimator:
    """Deterministic estimate: CJK ~1 token/char, other text ~4 chars/token.

    Real BPE tokenizers land near these ratios for mixed Chinese/English
    prompts. The estimate is intentionally slightly conservative so a
    budget enforced against it does not overflow the real window.
    """

    def estimate(self, text: str) -> int:
        if not text:
            return 0
        cjk = sum(1 for char in text if _is_cjk(char))
        other = len(text) - cjk
        return max(1, cjk + math.ceil(other / 4))


def truncate_to_tokens(
    text: str,
    max_tokens: int,
    estimator: TokenEstimator,
    *,
    marker: str = TRUNCATION_MARKER,
) -> str:
    """Longest prefix of ``text`` (plus marker) within ``max_tokens``."""
    if max_tokens <= 0:
        return ""
    if estimator.estimate(text) <= max_tokens:
        return text
    if estimator.estimate(marker) > max_tokens:
        # No room even for the marker; hard-clip by characters.
        low, high = 0, len(text)
        while low < high:
            mid = (low + high + 1) // 2
            if estimator.estimate(text[:mid]) <= max_tokens:
                low = mid
            else:
                high = mid - 1
        return text[:low]
    low, high = 0, len(text)
    while low < high:
        mid = (low + high + 1) // 2
        if estimator.estimate(text[:mid] + marker) <= max_tokens:
            low = mid
        else:
            high = mid - 1
    return text[:low] + marker


@dataclass(frozen=True)
class ContextBudget:
    """Token budget for one agent prompt.

    ``total_tokens`` is the model window share this runtime may use.
    Output and system-prompt reserves come off the top; the remaining
    ``available_tokens`` are split across sections by ratio. Ratios may
    sum to less than 1 (the remainder is slack for goal/plan/state);
    they may not exceed 1.
    """

    total_tokens: int = 8192
    reserved_output_tokens: int = 1024
    reserved_system_tokens: int = 1024
    memory_ratio: float = 0.25
    knowledge_ratio: float = 0.55
    observations_ratio: float = 0.20
    candidate_limit: int = 20

    def __post_init__(self) -> None:
        if self.total_tokens <= 0:
            raise ValueError("total_tokens must be positive")
        if self.reserved_output_tokens < 0 or self.reserved_system_tokens < 0:
            raise ValueError("reserved tokens must be non-negative")
        if self.reserved_output_tokens + self.reserved_system_tokens >= self.total_tokens:
            raise ValueError("reserved tokens must leave room for context")
        ratios = (self.memory_ratio, self.knowledge_ratio, self.observations_ratio)
        if any(ratio < 0 or ratio > 1 for ratio in ratios):
            raise ValueError("section ratios must be within [0, 1]")
        if sum(ratios) > 1.0 + 1e-9:
            raise ValueError("section ratios must sum to at most 1")
        if self.candidate_limit < 1:
            raise ValueError("candidate_limit must be positive")

    @property
    def available_tokens(self) -> int:
        return (
            self.total_tokens
            - self.reserved_output_tokens
            - self.reserved_system_tokens
        )

    def section_budget(self, section: str) -> int:
        ratios = {
            "memory": self.memory_ratio,
            "knowledge": self.knowledge_ratio,
            "observations": self.observations_ratio,
        }
        if section not in ratios:
            raise ValueError(f"unknown context section: {section}")
        return int(self.available_tokens * ratios[section])

    def describe(self) -> dict[str, Any]:
        return {
            "total_tokens": self.total_tokens,
            "reserved_output_tokens": self.reserved_output_tokens,
            "reserved_system_tokens": self.reserved_system_tokens,
            "available_tokens": self.available_tokens,
            "section_budgets": {
                section: self.section_budget(section)
                for section in ("memory", "knowledge", "observations")
            },
            "candidate_limit": self.candidate_limit,
        }


@dataclass
class ContextItem:
    """One candidate for a context section, with its relevance score."""

    text: str
    score: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class SelectedItem:
    item: ContextItem
    text: str  # possibly truncated
    tokens: int
    truncated: bool = False


@dataclass
class Allocation:
    selected: list[SelectedItem]
    usage: dict[str, Any]


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().casefold()


def allocate(
    items: list[ContextItem],
    budget_tokens: int,
    estimator: TokenEstimator,
    *,
    min_truncate_tokens: int = DEFAULT_MIN_TRUNCATE_TOKENS,
) -> Allocation:
    """Fill one section under ``budget_tokens`` (policy in module docstring)."""
    ordered = sorted(enumerate(items), key=lambda pair: (-pair[1].score, pair[0]))
    selected: list[SelectedItem] = []
    seen: set[str] = set()
    used = 0
    dropped_duplicates = 0
    dropped_over_budget = 0
    truncated_count = 0

    for position, (_, item) in enumerate(ordered):
        normalized = _normalize(item.text)
        if not normalized:
            dropped_over_budget += 1
            continue
        if normalized in seen:
            dropped_duplicates += 1
            continue
        seen.add(normalized)
        tokens = estimator.estimate(item.text)
        remaining = budget_tokens - used
        if tokens <= remaining:
            selected.append(SelectedItem(item=item, text=item.text, tokens=tokens))
            used += tokens
            continue
        if remaining >= min_truncate_tokens:
            text = truncate_to_tokens(item.text, remaining, estimator)
            text_tokens = estimator.estimate(text)
            selected.append(
                SelectedItem(item=item, text=text, tokens=text_tokens, truncated=True)
            )
            used += text_tokens
            truncated_count += 1
            # Section is now full; everything not yet considered is dropped
            # without a dedup check, so it counts as over-budget.
            dropped_over_budget += len(ordered) - position - 1
            break
        dropped_over_budget += 1

    usage = {
        "budget_tokens": budget_tokens,
        "used_tokens": used,
        "candidates": len(items),
        "selected": len(selected),
        "dropped_duplicates": dropped_duplicates,
        "dropped_over_budget": max(0, dropped_over_budget),
        "truncated": truncated_count,
    }
    return Allocation(selected=selected, usage=usage)
