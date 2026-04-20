"""SQLite-backed persistent memory."""

from __future__ import annotations

import json
import sqlite3
from typing import Any

from pyagents.memory.base import Memory


class SQLiteMemory(Memory):
    """Persistent memory storage using SQLite.

    Stores interactions in a local SQLite database for
    long-running agents that need memory across sessions.
    """

    def __init__(self, db_path: str = "pyagents_memory.db") -> None:
        self._db_path = db_path
        self._conn = sqlite3.connect(db_path)
        self._setup()

    def _setup(self) -> None:
        """Create the memory table if it doesn't exist."""
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS memories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                key TEXT NOT NULL,
                value TEXT NOT NULL,
                metadata TEXT DEFAULT '{}',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_memories_key ON memories(key)"
        )
        self._conn.commit()

    async def store(self, key: str, value: str, metadata: dict[str, Any] | None = None) -> None:
        """Store a key-value pair in SQLite."""
        self._conn.execute(
            "INSERT INTO memories (key, value, metadata) VALUES (?, ?, ?)",
            (key, value, json.dumps(metadata or {})),
        )
        self._conn.commit()

    async def recall(self, query: str, top_k: int = 5) -> str:
        """Recall recent memories (simple recency-based retrieval).

        For semantic search, consider using an embedding-based memory backend.
        """
        cursor = self._conn.execute(
            "SELECT key, value FROM memories ORDER BY created_at DESC LIMIT ?",
            (top_k,),
        )
        rows = cursor.fetchall()
        if not rows:
            return ""
        parts = [f"Q: {row[0]}\nA: {row[1]}" for row in reversed(rows)]
        return "\n---\n".join(parts)

    async def clear(self) -> None:
        """Delete all memory entries."""
        self._conn.execute("DELETE FROM memories")
        self._conn.commit()

    def close(self) -> None:
        """Close the database connection."""
        self._conn.close()

    def __del__(self) -> None:
        try:
            self._conn.close()
        except Exception:
            pass
