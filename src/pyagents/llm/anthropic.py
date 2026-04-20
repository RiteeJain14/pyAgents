"""Anthropic LLM backend."""

from __future__ import annotations

import json
from typing import Any

from pyagents.llm.base import LLMBackend, LLMResponse, Message, Role, UsageStats


class AnthropicBackend(LLMBackend):
    """Backend for Anthropic Claude models."""

    def __init__(
        self,
        model: str = "claude-sonnet-4-20250514",
        api_key: str | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(model, **kwargs)
        try:
            from anthropic import AsyncAnthropic
        except ImportError:
            raise ImportError(
                "anthropic package is required for AnthropicBackend. "
                "Install it with: pip install pyagents-ai[anthropic]"
            )
        self._client = AsyncAnthropic(api_key=api_key)

    async def chat(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.7,
        max_tokens: int | None = None,
        **kwargs: Any,
    ) -> LLMResponse:
        """Send a chat completion request to Anthropic."""
        # Extract system message
        system_msg = ""
        chat_messages = []
        for msg in messages:
            if msg.role == Role.SYSTEM:
                system_msg = msg.content
            elif msg.role == Role.TOOL:
                chat_messages.append(
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": msg.tool_call_id,
                                "content": msg.content,
                            }
                        ],
                    }
                )
            else:
                chat_messages.append({"role": msg.role.value, "content": msg.content})

        # Convert tools to Anthropic format
        anthropic_tools = None
        if tools:
            anthropic_tools = []
            for t in tools:
                func = t.get("function", {})
                anthropic_tools.append(
                    {
                        "name": func.get("name", ""),
                        "description": func.get("description", ""),
                        "input_schema": func.get("parameters", {"type": "object", "properties": {}}),
                    }
                )

        params: dict[str, Any] = {
            "model": self.model,
            "messages": chat_messages,
            "temperature": temperature,
            "max_tokens": max_tokens or 4096,
        }
        if system_msg:
            params["system"] = system_msg
        if anthropic_tools:
            params["tools"] = anthropic_tools

        params.update(kwargs)
        response = await self._client.messages.create(**params)

        # Parse response
        content_text = ""
        tool_calls = None
        for block in response.content:
            if block.type == "text":
                content_text += block.text
            elif block.type == "tool_use":
                if tool_calls is None:
                    tool_calls = []
                tool_calls.append(
                    {
                        "id": block.id,
                        "type": "function",
                        "function": {
                            "name": block.name,
                            "arguments": json.dumps(block.input),
                        },
                    }
                )

        usage = UsageStats(
            prompt_tokens=response.usage.input_tokens,
            completion_tokens=response.usage.output_tokens,
            total_tokens=response.usage.input_tokens + response.usage.output_tokens,
        )
        self._track_usage(usage)

        return LLMResponse(
            message=Message(
                role=Role.ASSISTANT,
                content=content_text,
                tool_calls=tool_calls,
            ),
            usage=usage,
            model=response.model,
            raw={"id": response.id, "stop_reason": response.stop_reason},
        )
