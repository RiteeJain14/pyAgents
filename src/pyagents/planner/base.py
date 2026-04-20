"""Base planner interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class Planner(ABC):
    """Abstract base class for planning strategies.

    A planner determines HOW the agent should approach a task:
    - Which tools to consider
    - What order to try things in
    - When to stop iterating
    """

    @abstractmethod
    def get_system_instructions(self) -> str:
        """Return planning-specific instructions to add to the system prompt."""
        ...

    @abstractmethod
    def should_continue(self, steps: list[dict[str, Any]], max_iterations: int) -> bool:
        """Determine whether the agent should continue iterating."""
        ...
