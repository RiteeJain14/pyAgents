"""PyAgents Multi-Agent Example — A research + writing team."""

import asyncio

from pyagents import Agent, Orchestrator, TeamConfig, tool
from pyagents.llm.openai import OpenAIBackend
from pyagents.orchestrator import DelegationStrategy


@tool(description="Search for information on a topic (simulated)")
def search(query: str) -> str:
    """Simulated search — replace with real search API."""
    return (
        f"Search results for '{query}':\n"
        "1. AI agents are autonomous systems that can perceive, decide, and act.\n"
        "2. Key frameworks include LangChain, CrewAI, and AutoGen.\n"
        "3. The market for AI agent platforms is expected to grow 40% annually.\n"
        "4. Major challenges include reliability, cost, and safety."
    )


async def main() -> None:
    llm = OpenAIBackend(model="gpt-4o")

    # Create specialized agents
    researcher = Agent(
        llm=llm,
        name="Researcher",
        tools=[search],
        system_prompt=(
            "You are a thorough researcher. Search for relevant information "
            "and compile detailed research notes with key findings."
        ),
    )

    writer = Agent(
        llm=llm,
        name="Writer",
        system_prompt=(
            "You are an engaging blog writer. Using the research provided, "
            "write a compelling, well-structured blog post. "
            "Use headers, examples, and a conversational tone."
        ),
    )

    # Orchestrate the team
    team = Orchestrator(
        agents=[researcher, writer],
        config=TeamConfig(
            name="Content Team",
            strategy=DelegationStrategy.SEQUENTIAL,
            shared_context=True,
        ),
    )

    result = await team.run("Write a short blog post about the future of AI agents")

    print("=" * 60)
    print("FINAL OUTPUT")
    print("=" * 60)
    print(result.final_output)
    print(f"\nAgents involved: {len(result.agent_results)}")
    print(f"Rounds: {result.rounds}")


if __name__ == "__main__":
    asyncio.run(main())
