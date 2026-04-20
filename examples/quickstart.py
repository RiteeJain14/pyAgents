"""PyAgents Quick Start — A simple math agent with tools."""

import asyncio
import os

from pyagents import Agent, tool
from pyagents.llm.openai import OpenAIBackend
from pyagents.logging import setup_logging


# Define tools with the @tool decorator
@tool(description="Add two numbers together")
def add(a: int, b: int) -> int:
    """Add two numbers and return the result."""
    return a + b


@tool(description="Multiply two numbers together")
def multiply(a: int, b: int) -> int:
    """Multiply two numbers and return the result."""
    return a * b


@tool(description="Subtract b from a")
def subtract(a: int, b: int) -> int:
    """Subtract b from a and return the result."""
    return a - b


async def main() -> None:
    # Optional: enable logging to see what the agent is doing
    setup_logging()

    # Create an agent with tools
    agent = Agent(
        llm=OpenAIBackend(model="gpt-4o"),
        tools=[add, multiply, subtract],
        system_prompt="You are a helpful math assistant. Always use tools for calculations.",
        verbose=True,
    )

    # Run the agent
    result = await agent.run("What is (15 + 7) * 3 - 10?")

    print(f"\nAnswer: {result.output}")
    print(f"Steps taken: {result.iterations}")
    print(f"Total tokens: {result.total_tokens}")
    print(f"Duration: {result.total_duration_ms:.0f}ms")


if __name__ == "__main__":
    asyncio.run(main())
