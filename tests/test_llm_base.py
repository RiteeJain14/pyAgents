"""Tests for LLM base classes."""

from pyagents.llm.base import LLMResponse, Message, Role, UsageStats


def test_message_system():
    msg = Message.system("You are helpful")
    assert msg.role == Role.SYSTEM
    assert msg.content == "You are helpful"


def test_message_user():
    msg = Message.user("Hello")
    assert msg.role == Role.USER
    assert msg.content == "Hello"


def test_message_assistant():
    msg = Message.assistant("Hi there", tool_calls=[{"id": "1"}])
    assert msg.role == Role.ASSISTANT
    assert msg.tool_calls is not None
    assert len(msg.tool_calls) == 1


def test_message_tool_result():
    msg = Message.tool_result("42", tool_call_id="tc_1", name="calculator")
    assert msg.role == Role.TOOL
    assert msg.content == "42"
    assert msg.tool_call_id == "tc_1"


def test_usage_stats():
    usage = UsageStats(prompt_tokens=100, completion_tokens=50, total_tokens=150)
    assert usage.total_tokens == 150


def test_llm_response():
    resp = LLMResponse(
        message=Message.assistant("Hello"),
        usage=UsageStats(prompt_tokens=10, completion_tokens=5, total_tokens=15),
        model="gpt-4o",
    )
    assert resp.model == "gpt-4o"
    assert resp.usage.total_tokens == 15
