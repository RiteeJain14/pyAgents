"""Tests for memory backends."""

import pytest

from pyagents.memory.local import InMemoryMemory


@pytest.mark.asyncio
async def test_in_memory_store_and_recall():
    mem = InMemoryMemory()
    await mem.store("hello", "world")
    result = await mem.recall("anything")
    assert "hello" in result
    assert "world" in result


@pytest.mark.asyncio
async def test_in_memory_empty_recall():
    mem = InMemoryMemory()
    result = await mem.recall("test")
    assert result == ""


@pytest.mark.asyncio
async def test_in_memory_max_entries():
    mem = InMemoryMemory(max_entries=3)
    for i in range(5):
        await mem.store(f"key_{i}", f"value_{i}")
    assert len(mem) == 3


@pytest.mark.asyncio
async def test_in_memory_clear():
    mem = InMemoryMemory()
    await mem.store("a", "b")
    await mem.clear()
    assert len(mem) == 0
    result = await mem.recall("a")
    assert result == ""


@pytest.mark.asyncio
async def test_in_memory_recall_top_k():
    mem = InMemoryMemory()
    for i in range(10):
        await mem.store(f"q{i}", f"a{i}")
    result = await mem.recall("test", top_k=3)
    # Should contain the last 3 entries
    assert "q9" in result
    assert "q7" in result
