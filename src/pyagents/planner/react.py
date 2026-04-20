"""ReAct (Reasoning + Acting) planning strategy."""

from __future__ import annotations

from typing import Any

from pyagents.planner.base import Planner


class ReActPlanner(Planner):
    """ReAct planning strategy.

    Implements the Reasoning + Acting paradigm where the agent
    alternates between thinking (reasoning) and acting (tool use)
    in a loop until the task is completed.

    Reference: Yao et al., "ReAct: Synergizing Reasoning and Acting
    in Language Models" (2022)
    """

    INSTRUCTIONS = """You are an AI agent that follows the ReAct paradigm.
For each step:
1. **Thought**: Reason about what you know and what you need to do next.
2. **Action**: Choose a tool to call (if needed) with the right arguments.
3. **Observation**: Review the tool's result.
4. **Repeat** until you can provide a final answer.

When you have enough information to answer, provide your final response directly
without calling any more tools."""

    def get_system_instructions(self) -> str:
        return self.INSTRUCTIONS

    def should_continue(self, steps: list[dict[str, Any]], max_iterations: int) -> bool:
        """Continue if we haven't exceeded max iterations and the last step used tools."""
        if len(steps) >= max_iterations:
            return False
        if not steps:
            return True
        last = steps[-1]
        # Stop if the last step had no tool calls (meaning the agent gave a final answer)
        return bool(last.get("tool_calls"))


class PlanAndExecutePlanner(Planner):
    """Plan-and-Execute strategy.

    The agent first creates a plan (list of steps), then executes
    each step sequentially. Good for complex multi-step tasks.
    """

    INSTRUCTIONS = """You are an AI agent that follows a Plan-and-Execute approach.

When given a task:
1. **Plan**: First, create a numbered step-by-step plan to accomplish the task.
2. **Execute**: Then execute each step one at a time, using available tools.
3. **Verify**: After each step, verify the result before moving to the next.
4. **Adapt**: If a step fails, revise your plan and try an alternative approach.

Start by outlining your plan, then execute it step by step."""

    def get_system_instructions(self) -> str:
        return self.INSTRUCTIONS

    def should_continue(self, steps: list[dict[str, Any]], max_iterations: int) -> bool:
        if len(steps) >= max_iterations:
            return False
        if not steps:
            return True
        return bool(steps[-1].get("tool_calls"))
