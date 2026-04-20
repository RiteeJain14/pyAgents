"""In-memory storage backend."""

from __future__ import annotations

from collections import deque
from typing import Any

from pyagents.memory.base import Memory


class InMemoryMemory(Memory):
    """Simple in-memory storage with a sliding window.

    Stores recent interactions and returns them as context.
    Useful for prototyping and short-lived agents.
    """

    def __init__(self, max_entries: int = 50) -> None:
        self._entries: deque[dict[str, Any]] = deque(maxlen=max_entries)

    async def store(self, key: str, value: str, metadata: dict[str, Any] | None = None) -> None:
        """Store a key-value pair in memory."""
        self._entries.append(
            {"key": key, "value": value, "metadata": metadata or {}}
        )

    async def recall(self, query: str, top_k: int = 5) -> str:
        """Return recent memories as context string."""
        if not self._entries:
            return ""
        recent = list(self._entries)[-top_k:]
        parts = []
        for entry in recent:
            parts.append(f"Q: {entry['key']}\nA: {entry['value']}")
        return "\n---\n".join(parts)

    async def clear(self) -> None:
        """Clear all memory entries."""
        self._entries.clear()

    def __len__(self) -> int:
        return len(self._entries)
