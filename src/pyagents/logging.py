"""Structured logging and observability for PyAgents."""

from __future__ import annotations

import json
import logging
import sys
import time
from typing import Any


class AgentFormatter(logging.Formatter):
    """Custom formatter for agent logs with structured output."""

    COLORS = {
        "DEBUG": "\033[36m",    # Cyan
        "INFO": "\033[32m",     # Green
        "WARNING": "\033[33m",  # Yellow
        "ERROR": "\033[31m",    # Red
        "RESET": "\033[0m",
    }

    def __init__(self, use_colors: bool = True, json_mode: bool = False) -> None:
        super().__init__()
        self.use_colors = use_colors
        self.json_mode = json_mode

    def format(self, record: logging.LogRecord) -> str:
        if self.json_mode:
            return json.dumps(
                {
                    "timestamp": self.formatTime(record),
                    "level": record.levelname,
                    "logger": record.name,
                    "message": record.getMessage(),
                }
            )

        level = record.levelname
        if self.use_colors:
            color = self.COLORS.get(level, "")
            reset = self.COLORS["RESET"]
            level = f"{color}{level}{reset}"

        return f"[{self.formatTime(record)}] {level} | {record.name} | {record.getMessage()}"


def setup_logging(
    level: int = logging.INFO,
    json_mode: bool = False,
    use_colors: bool = True,
) -> None:
    """Configure PyAgents logging.

    Usage:
        from pyagents.logging import setup_logging
        setup_logging(level=logging.DEBUG)
    """
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(AgentFormatter(use_colors=use_colors, json_mode=json_mode))

    logger = logging.getLogger("pyagents")
    logger.setLevel(level)
    logger.addHandler(handler)
    logger.propagate = False


class ExecutionTracer:
    """Traces agent execution for observability.

    Usage:
        tracer = ExecutionTracer()
        with tracer.span("tool_call", tool="web_search"):
            result = await search(query)
        tracer.report()
    """

    def __init__(self) -> None:
        self._spans: list[dict[str, Any]] = []
        self._start_time = time.monotonic()

    def span(self, name: str, **metadata: Any) -> _Span:
        """Create a timed span."""
        return _Span(name, self._spans, **metadata)

    def report(self) -> dict[str, Any]:
        """Generate an execution report."""
        total_ms = (time.monotonic() - self._start_time) * 1000
        return {
            "total_duration_ms": round(total_ms, 2),
            "spans": self._spans,
            "span_count": len(self._spans),
        }


class _Span:
    """A timed execution span."""

    def __init__(self, name: str, spans: list[dict[str, Any]], **metadata: Any) -> None:
        self._name = name
        self._spans = spans
        self._metadata = metadata
        self._start: float = 0

    def __enter__(self) -> _Span:
        self._start = time.monotonic()
        return self

    def __exit__(self, *args: Any) -> None:
        duration = (time.monotonic() - self._start) * 1000
        self._spans.append(
            {
                "name": self._name,
                "duration_ms": round(duration, 2),
                **self._metadata,
            }
        )
