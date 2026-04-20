"""Tests for the tool system."""

import pytest

from pyagents.tools import Tool, ToolRegistry, tool


def test_tool_decorator_basic():
    @tool(description="Add two numbers")
    def add(a: int, b: int) -> int:
        return a + b

    assert hasattr(add, "_tool")
    t = add._tool
    assert t.name == "add"
    assert t.description == "Add two numbers"
    assert "a" in t.parameters
    assert "b" in t.parameters
    assert t.parameters["a"]["type"] == "integer"


def test_tool_decorator_custom_name():
    @tool(name="my_search", description="Search the web")
    def search(query: str) -> str:
        return f"results for {query}"

    assert search._tool.name == "my_search"


def test_tool_decorator_uses_docstring():
    @tool()
    def greet(name: str) -> str:
        """Say hello to someone."""
        return f"Hello, {name}!"

    assert greet._tool.description == "Say hello to someone."


def test_tool_optional_params():
    @tool(description="Fetch data")
    def fetch(url: str, timeout: int = 30) -> str:
        return url

    t = fetch._tool
    assert t.parameters["url"].get("optional") is None
    assert t.parameters["timeout"]["optional"] is True
    assert t.parameters["timeout"]["default"] == 30


def test_tool_to_schema():
    @tool(description="Add numbers")
    def add(a: int, b: int) -> int:
        return a + b

    schema = add._tool.to_schema()
    assert schema["type"] == "function"
    assert schema["function"]["name"] == "add"
    assert "a" in schema["function"]["parameters"]["properties"]
    assert "a" in schema["function"]["parameters"]["required"]


@pytest.mark.asyncio
async def test_tool_execute():
    @tool(description="Multiply")
    def multiply(a: int, b: int) -> int:
        return a * b

    result = await multiply._tool.execute(a=3, b=7)
    assert result == 21


@pytest.mark.asyncio
async def test_tool_execute_async():
    @tool(description="Async add")
    async def async_add(a: int, b: int) -> int:
        return a + b

    result = await async_add._tool.execute(a=5, b=3)
    assert result == 8


def test_registry_register_decorated():
    @tool(description="Test tool")
    def my_tool(x: str) -> str:
        return x

    registry = ToolRegistry()
    registry.register(my_tool)
    assert "my_tool" in registry
    assert len(registry) == 1


def test_registry_register_tool_instance():
    t = Tool(name="custom", description="A custom tool", parameters={"x": {"type": "string"}})
    registry = ToolRegistry()
    registry.register(t)
    assert registry.get("custom") is t


def test_registry_list_tools():
    @tool(description="Tool A")
    def a(x: str) -> str:
        return x

    @tool(description="Tool B")
    def b(x: str) -> str:
        return x

    registry = ToolRegistry()
    registry.register(a)
    registry.register(b)
    assert len(registry.list_tools()) == 2


def test_registry_to_schemas():
    @tool(description="Test")
    def my_fn(val: str) -> str:
        return val

    registry = ToolRegistry()
    registry.register(my_fn)
    schemas = registry.to_schemas()
    assert len(schemas) == 1
    assert schemas[0]["function"]["name"] == "my_fn"


def test_registry_unregistered_func_raises():
    def plain_func(x: str) -> str:
        return x

    registry = ToolRegistry()
    with pytest.raises(ValueError, match="not decorated"):
        registry.register(plain_func)
