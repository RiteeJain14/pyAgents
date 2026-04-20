"""Base memory interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class Memory(ABC):
    """Abstract base class for agent memory."""

    @abstractmethod
    async def store(self, key: str, value: str, metadata: dict[str, Any] | None = None) -> None:
        """Store a memory entry."""
        ...

    @abstractmethod
    async def recall(self, query: str, top_k: int = 5) -> str:
        """Recall relevant memories for a query."""
        ...

    @abstractmethod
    async def clear(self) -> None:
        """Clear all memories."""
        ...
