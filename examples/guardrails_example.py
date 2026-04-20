"""PyAgents Guardrails Example — Cost limits and content filtering."""

import asyncio

from pyagents import Agent, CostGuardrail, ContentGuardrail
from pyagents.guardrails import MaxLengthGuardrail
from pyagents.llm.openai import OpenAIBackend


async def main() -> None:
    # Set up guardrails
    cost_guard = CostGuardrail(
        max_tokens=50_000,   # Stop after 50k tokens
        max_cost_usd=0.50,   # Stop after $0.50 spent
    )

    content_guard = ContentGuardrail(
        blocked_terms=["password", "api_key", "secret"],
        blocked_patterns=[r"\b\d{3}-\d{2}-\d{4}\b"],  # SSN pattern
        redact=True,  # Replace with [REDACTED] instead of raising error
    )

    length_guard = MaxLengthGuardrail(
        max_input_chars=10_000,
        max_output_chars=5_000,
    )

    # Create agent with guardrails
    agent = Agent(
        llm=OpenAIBackend(model="gpt-4o"),
        system_prompt="You are a helpful assistant.",
        guardrails=[cost_guard, content_guard, length_guard],
    )

    # This will have sensitive terms redacted from the output
    result = await agent.run("Generate a sample config file for a web app.")
    print(result.output)

    # Check cost tracking
    print(f"\nTokens used: {cost_guard.total_tokens}")
    print(f"Estimated cost: ${cost_guard.total_cost_usd:.4f}")


if __name__ == "__main__":
    asyncio.run(main())
