"""Guardrails for input/output validation, cost limits, and safety checks."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from typing import Any


class GuardrailError(Exception):
    """Raised when a guardrail check fails."""

    pass


class Guardrail(ABC):
    """Abstract base class for guardrails."""

    @abstractmethod
    async def check_input(self, text: str) -> str:
        """Validate and optionally transform input text.

        Returns the (potentially modified) text, or raises GuardrailError.
        """
        ...

    @abstractmethod
    async def check_output(self, text: str) -> str:
        """Validate and optionally transform output text.

        Returns the (potentially modified) text, or raises GuardrailError.
        """
        ...


class CostGuardrail(Guardrail):
    """Guardrail that tracks and limits token/cost usage.

    Usage:
        guard = CostGuardrail(max_tokens=100_000, max_cost_usd=5.0)
        agent = Agent(llm=..., guardrails=[guard])
    """

    # Approximate costs per 1M tokens (input/output)
    MODEL_COSTS: dict[str, tuple[float, float]] = {
        "gpt-4o": (2.50, 10.00),
        "gpt-4o-mini": (0.15, 0.60),
        "gpt-4-turbo": (10.00, 30.00),
        "claude-sonnet-4-20250514": (3.00, 15.00),
        "claude-haiku-3-5-20241022": (0.80, 4.00),
    }

    def __init__(
        self,
        max_tokens: int | None = None,
        max_cost_usd: float | None = None,
    ) -> None:
        self.max_tokens = max_tokens
        self.max_cost_usd = max_cost_usd
        self.total_tokens = 0
        self.total_cost_usd = 0.0

    def track_usage(self, prompt_tokens: int, completion_tokens: int, model: str = "") -> None:
        """Track token usage and estimated cost."""
        total = prompt_tokens + completion_tokens
        self.total_tokens += total

        costs = self.MODEL_COSTS.get(model, (5.0, 15.0))  # default estimate
        cost = (prompt_tokens / 1_000_000 * costs[0]) + (completion_tokens / 1_000_000 * costs[1])
        self.total_cost_usd += cost

    async def check_input(self, text: str) -> str:
        if self.max_tokens and self.total_tokens >= self.max_tokens:
            raise GuardrailError(
                f"Token limit exceeded: {self.total_tokens}/{self.max_tokens} tokens used."
            )
        if self.max_cost_usd and self.total_cost_usd >= self.max_cost_usd:
            raise GuardrailError(
                f"Cost limit exceeded: ${self.total_cost_usd:.4f}/${self.max_cost_usd:.2f} spent."
            )
        return text

    async def check_output(self, text: str) -> str:
        return text


class ContentGuardrail(Guardrail):
    """Guardrail that filters content based on patterns or blocked terms.

    Usage:
        guard = ContentGuardrail(
            blocked_patterns=[r"password:\\s*\\S+", r"api_key:\\s*\\S+"],
            blocked_terms=["confidential", "secret"],
        )
    """

    def __init__(
        self,
        blocked_patterns: list[str] | None = None,
        blocked_terms: list[str] | None = None,
        redact: bool = True,
    ) -> None:
        self.blocked_patterns = [re.compile(p, re.IGNORECASE) for p in (blocked_patterns or [])]
        self.blocked_terms = [t.lower() for t in (blocked_terms or [])]
        self.redact = redact

    def _check(self, text: str) -> str:
        # Check blocked terms
        for term in self.blocked_terms:
            if term in text.lower():
                if self.redact:
                    text = re.sub(re.escape(term), "[REDACTED]", text, flags=re.IGNORECASE)
                else:
                    raise GuardrailError(f"Blocked content detected: '{term}'")

        # Check blocked patterns
        for pattern in self.blocked_patterns:
            if pattern.search(text):
                if self.redact:
                    text = pattern.sub("[REDACTED]", text)
                else:
                    raise GuardrailError(f"Blocked pattern detected: '{pattern.pattern}'")

        return text

    async def check_input(self, text: str) -> str:
        return self._check(text)

    async def check_output(self, text: str) -> str:
        return self._check(text)


class MaxLengthGuardrail(Guardrail):
    """Guardrail that limits input and output length."""

    def __init__(self, max_input_chars: int = 50_000, max_output_chars: int = 50_000) -> None:
        self.max_input_chars = max_input_chars
        self.max_output_chars = max_output_chars

    async def check_input(self, text: str) -> str:
        if len(text) > self.max_input_chars:
            raise GuardrailError(
                f"Input too long: {len(text)} chars (max {self.max_input_chars})"
            )
        return text

    async def check_output(self, text: str) -> str:
        if len(text) > self.max_output_chars:
            return text[: self.max_output_chars] + "\n...[truncated]"
        return text
