"""Tool system with decorator-based registration and automatic schema generation."""

from __future__ import annotations

import inspect
import json
from typing import Any, Callable, get_type_hints

from pydantic import BaseModel, Field


class Tool(BaseModel):
    """Represents a callable tool that an agent can use."""

    name: str
    description: str
    parameters: dict[str, Any] = Field(default_factory=dict)
    func: Callable[..., Any] | None = Field(default=None, exclude=True)

    model_config = {"arbitrary_types_allowed": True}

    def to_schema(self) -> dict[str, Any]:
        """Convert to JSON Schema format compatible with LLM APIs."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": self.parameters,
                    "required": [
                        k for k, v in self.parameters.items() if not v.get("optional", False)
                    ],
                },
            },
        }

    async def execute(self, **kwargs: Any) -> Any:
        """Execute the tool with given arguments."""
        if self.func is None:
            raise ValueError(f"Tool '{self.name}' has no callable function attached.")
        result = self.func(**kwargs)
        if inspect.isawaitable(result):
            return await result
        return result


def _python_type_to_json_schema(type_hint: Any) -> dict[str, Any]:
    """Convert Python type hints to JSON Schema types."""
    type_map: dict[Any, dict[str, str]] = {
        str: {"type": "string"},
        int: {"type": "integer"},
        float: {"type": "number"},
        bool: {"type": "boolean"},
        list: {"type": "array"},
        dict: {"type": "object"},
    }

    origin = getattr(type_hint, "__origin__", None)
    if origin is list:
        args = getattr(type_hint, "__args__", ())
        item_schema = _python_type_to_json_schema(args[0]) if args else {}
        return {"type": "array", "items": item_schema}
    if origin is dict:
        return {"type": "object"}

    return type_map.get(type_hint, {"type": "string"})


def tool(
    name: str | None = None,
    description: str | None = None,
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Decorator to register a function as an agent tool.

    Usage:
        @tool(description="Search the web for a query")
        def web_search(query: str, max_results: int = 5) -> str:
            ...

        @tool()
        async def fetch_data(url: str) -> dict:
            '''Fetch data from a URL.'''
            ...
    """

    def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
        tool_name = name or func.__name__
        tool_description = description or func.__doc__ or f"Tool: {tool_name}"
        tool_description = tool_description.strip()

        # Build parameter schema from type hints
        hints = get_type_hints(func)
        sig = inspect.signature(func)
        parameters: dict[str, Any] = {}

        for param_name, param in sig.parameters.items():
            if param_name in ("self", "cls"):
                continue
            param_type = hints.get(param_name, str)
            if param_type is inspect.Parameter.empty:
                param_type = str

            schema = _python_type_to_json_schema(param_type)
            schema["description"] = f"Parameter: {param_name}"

            if param.default is not inspect.Parameter.empty:
                schema["optional"] = True
                schema["default"] = param.default

            parameters[param_name] = schema

        tool_obj = Tool(
            name=tool_name,
            description=tool_description,
            parameters=parameters,
            func=func,
        )

        # Attach the tool metadata to the function
        func._tool = tool_obj  # type: ignore[attr-defined]
        return func

    return decorator


class ToolRegistry:
    """Registry for managing available tools."""

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool_or_func: Tool | Callable[..., Any]) -> Tool:
        """Register a tool or a @tool-decorated function."""
        if isinstance(tool_or_func, Tool):
            self._tools[tool_or_func.name] = tool_or_func
            return tool_or_func

        tool_obj = getattr(tool_or_func, "_tool", None)
        if tool_obj is None:
            raise ValueError(
                f"Function '{tool_or_func.__name__}' is not decorated with @tool. "
                "Use @tool() decorator or pass a Tool instance."
            )
        self._tools[tool_obj.name] = tool_obj
        return tool_obj

    def get(self, name: str) -> Tool | None:
        """Get a tool by name."""
        return self._tools.get(name)

    def list_tools(self) -> list[Tool]:
        """List all registered tools."""
        return list(self._tools.values())

    def to_schemas(self) -> list[dict[str, Any]]:
        """Get all tools as JSON Schema definitions for LLM APIs."""
        return [t.to_schema() for t in self._tools.values()]

    def __len__(self) -> int:
        return len(self._tools)

    def __contains__(self, name: str) -> bool:
        return name in self._tools
