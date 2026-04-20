"""Multi-agent orchestration — coordinate teams of agents."""

from __future__ import annotations

import asyncio
import logging
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field

logger = logging.getLogger("pyagents.orchestrator")


class DelegationStrategy(str, Enum):
    """How tasks are delegated to agents in a team."""

    SEQUENTIAL = "sequential"  # Agents run one after another
    PARALLEL = "parallel"  # Agents run concurrently
    ROUTER = "router"  # A router agent decides who handles each task


class TeamConfig(BaseModel):
    """Configuration for a team of agents."""

    name: str = "Team"
    strategy: DelegationStrategy = DelegationStrategy.SEQUENTIAL
    shared_context: bool = True
    max_rounds: int = 5


class AgentTask(BaseModel):
    """A task assigned to an agent within the orchestrator."""

    agent_name: str
    prompt: str
    result: str = ""
    status: str = "pending"


class OrchestratorResult(BaseModel):
    """Result from an orchestrated multi-agent run."""

    final_output: str
    agent_results: list[AgentTask] = Field(default_factory=list)
    rounds: int = 0


class Orchestrator:
    """Coordinates multiple agents working together.

    Usage:
        from pyagents import Agent, Orchestrator, TeamConfig
        from pyagents.orchestrator import DelegationStrategy

        researcher = Agent(llm=llm, name="Researcher", system_prompt="You research topics...")
        writer = Agent(llm=llm, name="Writer", system_prompt="You write articles...")

        team = Orchestrator(
            agents=[researcher, writer],
            config=TeamConfig(name="Content Team", strategy=DelegationStrategy.SEQUENTIAL),
        )
        result = await team.run("Write a blog post about quantum computing")
    """

    def __init__(
        self,
        agents: list[Any],  # list[Agent] — using Any to avoid circular import
        config: TeamConfig | None = None,
    ) -> None:
        self.agents = {agent.name: agent for agent in agents}
        self.config = config or TeamConfig()
        self._context: list[str] = []

    async def run(self, prompt: str) -> OrchestratorResult:
        """Run the orchestrated workflow."""
        strategy = self.config.strategy

        if strategy == DelegationStrategy.SEQUENTIAL:
            return await self._run_sequential(prompt)
        elif strategy == DelegationStrategy.PARALLEL:
            return await self._run_parallel(prompt)
        elif strategy == DelegationStrategy.ROUTER:
            return await self._run_router(prompt)
        else:
            raise ValueError(f"Unknown delegation strategy: {strategy}")

    async def _run_sequential(self, prompt: str) -> OrchestratorResult:
        """Agents run one after another, each building on the previous result."""
        tasks: list[AgentTask] = []
        current_prompt = prompt
        context_parts: list[str] = []

        for agent_name, agent in self.agents.items():
            # Build prompt with accumulated context
            full_prompt = current_prompt
            if self.config.shared_context and context_parts:
                context = "\n\n---\nPrevious agent outputs:\n" + "\n\n".join(context_parts)
                full_prompt = f"{current_prompt}\n{context}"

            logger.info(f"[{self.config.name}] Running agent: {agent_name}")
            result = await agent.run(full_prompt)

            task = AgentTask(
                agent_name=agent_name,
                prompt=full_prompt,
                result=result.output,
                status="completed",
            )
            tasks.append(task)
            context_parts.append(f"[{agent_name}]: {result.output}")

        return OrchestratorResult(
            final_output=tasks[-1].result if tasks else "",
            agent_results=tasks,
            rounds=len(tasks),
        )

    async def _run_parallel(self, prompt: str) -> OrchestratorResult:
        """All agents run concurrently on the same prompt."""
        tasks: list[AgentTask] = []

        async def run_agent(name: str, agent: Any) -> AgentTask:
            logger.info(f"[{self.config.name}] Running agent in parallel: {name}")
            result = await agent.run(prompt)
            return AgentTask(
                agent_name=name,
                prompt=prompt,
                result=result.output,
                status="completed",
            )

        results = await asyncio.gather(
            *[run_agent(name, agent) for name, agent in self.agents.items()]
        )
        tasks = list(results)

        # Combine all results
        combined = "\n\n".join(
            f"## {t.agent_name}\n{t.result}" for t in tasks
        )

        return OrchestratorResult(
            final_output=combined,
            agent_results=tasks,
            rounds=1,
        )

    async def _run_router(self, prompt: str) -> OrchestratorResult:
        """First agent acts as a router, deciding which agent handles the task.

        The first agent in the list is the router. It receives the prompt
        and must respond with the name of the agent that should handle it.
        """
        agent_names = list(self.agents.keys())
        if len(agent_names) < 2:
            raise ValueError("Router strategy requires at least 2 agents (1 router + 1 worker).")

        router_name = agent_names[0]
        router = self.agents[router_name]
        worker_names = agent_names[1:]

        # Ask the router which agent should handle this
        routing_prompt = (
            f"You are a routing agent. Given the following task, decide which agent "
            f"should handle it. Available agents: {', '.join(worker_names)}.\n\n"
            f"Task: {prompt}\n\n"
            f"Respond with ONLY the agent name, nothing else."
        )

        router_result = await router.run(routing_prompt)
        chosen_name = router_result.output.strip()

        # Find the chosen agent (fuzzy match)
        chosen_agent = None
        for name in worker_names:
            if name.lower() in chosen_name.lower() or chosen_name.lower() in name.lower():
                chosen_agent = self.agents[name]
                chosen_name = name
                break

        if chosen_agent is None:
            chosen_name = worker_names[0]
            chosen_agent = self.agents[chosen_name]
            logger.warning(
                f"Router chose '{router_result.output}' which doesn't match any agent. "
                f"Defaulting to '{chosen_name}'."
            )

        logger.info(f"[{self.config.name}] Router selected: {chosen_name}")
        result = await chosen_agent.run(prompt)

        return OrchestratorResult(
            final_output=result.output,
            agent_results=[
                AgentTask(
                    agent_name=router_name,
                    prompt=routing_prompt,
                    result=f"Routed to: {chosen_name}",
                    status="completed",
                ),
                AgentTask(
                    agent_name=chosen_name,
                    prompt=prompt,
                    result=result.output,
                    status="completed",
                ),
            ],
            rounds=2,
        )
