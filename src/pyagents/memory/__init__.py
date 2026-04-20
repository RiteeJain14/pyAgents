"""Memory backends for agents."""

from pyagents.memory.base import Memory
from pyagents.memory.local import InMemoryMemory

__all__ = ["Memory", "InMemoryMemory"]
