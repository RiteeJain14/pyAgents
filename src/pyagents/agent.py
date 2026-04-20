"""Core Agent class — the heart of PyAgents."""

from __future__ import annotations

import json
import logging
import time
from typing import Any, Callable

from pydantic import BaseModel, Field

from pyagents.guardrails import Guardrail
from pyagents.llm.base import LLMBackend, LLMResponse, Message, Role
from pyagents.memory.base import Memory
from pyagents.memory.local import InMemoryMemory
from pyagents.planner.base import Planner
from pyagents.planner.react import ReActPlanner
from pyagents.tools import Tool, ToolRegistry

logger = logging.getLogger("pyagents")


class AgentConfig(BaseModel):
    """Configuration for an Agent."""

    name: str = "Agent"
    system_prompt: str = "You are a helpful AI assistant."
    max_iterations: int = 10
    max_tokens: int | None = None
    temperature: float = 0.7
    verbose: bool = False


class StepResult(BaseModel):
    """Result of a single agent step."""

    iteration: int
    thought: str = ""
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    tool_results: list[dict[str, Any]] = Field(default_factory=list)
    response: str = ""
    tokens_used: int = 0
    duration_ms: float = 0


class AgentResult(BaseModel):
    """Final result from an agent run."""

    output: str
    steps: list[StepResult] = Field(default_factory=list)
    total_tokens: int = 0
    total_duration_ms: float = 0
    iterations: int = 0

    @property
    def success(self) -> bool:
        return len(self.output) > 0


class Agent:
    """A configurable AI agent with tool use, memory, and planning.

    Usage:
        from pyagents import Agent, tool
        from pyagents.llm.openai import OpenAIBackend

        @tool(description="Add two numbers")
        def add(a: int, b: int) -> int:
            return a + b

        agent = Agent(
            llm=OpenAIBackend(model="gpt-4o"),
            tools=[add],
            system_prompt="You are a helpful math assistant.",
        )
        result = await agent.run("What is 2 + 3?")
        print(result.output)
    """

    def __init__(
        self,
        llm: LLMBackend,
        tools: list[Callable[..., Any] | Tool] | None = None,
        memory: Memory | None = None,
        planner: Planner | None = None,
        guardrails: list[Guardrail] | None = None,
        name: str = "Agent",
        system_prompt: str = "You are a helpful AI assistant.",
        max_iterations: int = 10,
        temperature: float = 0.7,
        max_tokens: int | None = None,
        verbose: bool = False,
    ) -> None:
        self.llm = llm
        self.memory = memory or InMemoryMemory()
        self.planner = planner or ReActPlanner()
        self.guardrails = guardrails or []
        self.config = AgentConfig(
            name=name,
            system_prompt=system_prompt,
            max_iterations=max_iterations,
            temperature=temperature,
            max_tokens=max_tokens,
            verbose=verbose,
        )

        # Register tools
        self.tool_registry = ToolRegistry()
        for t in tools or []:
            self.tool_registry.register(t)

        # Execution history
        self._history: list[Message] = []

    @property
    def name(self) -> str:
        return self.config.name

    async def run(self, prompt: str) -> AgentResult:
        """Run the agent with a user prompt.

        This is the main entry point. The agent will:
        1. Check input guardrails
        2. Build conversation context (system prompt + memory + tools)
        3. Iterate: call LLM → parse tool calls → execute tools → repeat
        4. Check output guardrails
        5. Store result in memory
        """
        start_time = time.monotonic()

        # Input guardrails
        for guard in self.guardrails:
            prompt = await guard.check_input(prompt)

        # Build initial messages
        messages: list[Message] = [
            Message.system(self.config.system_prompt),
        ]

        # Add relevant memory
        memory_context = await self.memory.recall(prompt)
        if memory_context:
            messages.append(
                Message.system(f"Relevant context from memory:\n{memory_context}")
            )

        messages.append(Message.user(prompt))
        self._history = messages.copy()

        steps: list[StepResult] = []
        tool_schemas = self.tool_registry.to_schemas() if len(self.tool_registry) > 0 else None

        for iteration in range(1, self.config.max_iterations + 1):
            step_start = time.monotonic()

            # Call LLM
            response = await self.llm.chat(
                messages=messages,
                tools=tool_schemas,
                temperature=self.config.temperature,
                max_tokens=self.config.max_tokens,
            )

            step = StepResult(
                iteration=iteration,
                tokens_used=response.usage.total_tokens,
            )

            msg = response.message

            # No tool calls → final response
            if not msg.tool_calls:
                step.response = msg.content
                step.duration_ms = (time.monotonic() - step_start) * 1000
                steps.append(step)
                messages.append(msg)
                break

            # Process tool calls
            step.thought = msg.content
            messages.append(msg)

            for tc in msg.tool_calls:
                func_info = tc.get("function", {})
                tool_name = func_info.get("name", "")
                arguments_str = func_info.get("arguments", "{}")

                try:
                    arguments = json.loads(arguments_str) if isinstance(arguments_str, str) else arguments_str
                except json.JSONDecodeError:
                    arguments = {}

                step.tool_calls.append({"name": tool_name, "arguments": arguments})

                tool_obj = self.tool_registry.get(tool_name)
                if tool_obj is None:
                    result_str = f"Error: Tool '{tool_name}' not found."
                else:
                    try:
                        result = await tool_obj.execute(**arguments)
                        result_str = str(result)
                    except Exception as e:
                        result_str = f"Error executing tool '{tool_name}': {e}"

                step.tool_results.append({"name": tool_name, "result": result_str})

                messages.append(
                    Message.tool_result(
                        content=result_str,
                        tool_call_id=tc.get("id", ""),
                        name=tool_name,
                    )
                )

                if self.config.verbose:
                    logger.info(f"[{self.name}] Tool: {tool_name}({arguments}) → {result_str[:200]}")

            step.duration_ms = (time.monotonic() - step_start) * 1000
            steps.append(step)
        else:
            # Max iterations reached — get final response without tools
            response = await self.llm.chat(
                messages=messages,
                temperature=self.config.temperature,
                max_tokens=self.config.max_tokens,
            )
            final_step = StepResult(
                iteration=self.config.max_iterations + 1,
                response=response.message.content,
                tokens_used=response.usage.total_tokens,
            )
            steps.append(final_step)

        output = steps[-1].response if steps else ""

        # Output guardrails
        for guard in self.guardrails:
            output = await guard.check_output(output)

        # Store in memory
        await self.memory.store(prompt, output)

        total_duration = (time.monotonic() - start_time) * 1000
        total_tokens = sum(s.tokens_used for s in steps)

        self._history = messages

        return AgentResult(
            output=output,
            steps=steps,
            total_tokens=total_tokens,
            total_duration_ms=total_duration,
            iterations=len(steps),
        )

    async def chat(self, message: str) -> str:
        """Convenience method for simple chat. Returns just the output string."""
        result = await self.run(message)
        return result.output

    def get_history(self) -> list[Message]:
        """Return the full conversation history from the last run."""
        return self._history.copy()
