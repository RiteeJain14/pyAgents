"""Tests for guardrails."""

import pytest

from pyagents.guardrails import (
    ContentGuardrail,
    CostGuardrail,
    GuardrailError,
    MaxLengthGuardrail,
)


@pytest.mark.asyncio
async def test_cost_guardrail_allows_under_limit():
    guard = CostGuardrail(max_tokens=1000)
    result = await guard.check_input("test")
    assert result == "test"


@pytest.mark.asyncio
async def test_cost_guardrail_blocks_over_limit():
    guard = CostGuardrail(max_tokens=100)
    guard.total_tokens = 100
    with pytest.raises(GuardrailError, match="Token limit exceeded"):
        await guard.check_input("test")


@pytest.mark.asyncio
async def test_cost_guardrail_tracks_usage():
    guard = CostGuardrail()
    guard.track_usage(500, 200, "gpt-4o")
    assert guard.total_tokens == 700
    assert guard.total_cost_usd > 0


@pytest.mark.asyncio
async def test_content_guardrail_redact():
    guard = ContentGuardrail(blocked_terms=["password"], redact=True)
    result = await guard.check_output("Your password is abc123")
    assert "[REDACTED]" in result
    assert "password" not in result.lower().replace("[redacted]", "")


@pytest.mark.asyncio
async def test_content_guardrail_raises():
    guard = ContentGuardrail(blocked_terms=["secret"], redact=False)
    with pytest.raises(GuardrailError, match="Blocked content"):
        await guard.check_output("This is a secret message")


@pytest.mark.asyncio
async def test_content_guardrail_pattern():
    guard = ContentGuardrail(
        blocked_patterns=[r"\b\d{3}-\d{2}-\d{4}\b"],
        redact=True,
    )
    result = await guard.check_output("SSN: 123-45-6789")
    assert "123-45-6789" not in result
    assert "[REDACTED]" in result


@pytest.mark.asyncio
async def test_max_length_guardrail_input():
    guard = MaxLengthGuardrail(max_input_chars=10)
    with pytest.raises(GuardrailError, match="Input too long"):
        await guard.check_input("x" * 20)


@pytest.mark.asyncio
async def test_max_length_guardrail_output_truncates():
    guard = MaxLengthGuardrail(max_output_chars=10)
    result = await guard.check_output("x" * 50)
    assert len(result) < 50
    assert "truncated" in result
