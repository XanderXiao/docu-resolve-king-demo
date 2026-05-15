"""Timing utilities for logging operation duration with input/output context."""

from __future__ import annotations

import time
from contextlib import contextmanager
from typing import Any

from src.common.logging import get_logger

logger = get_logger("timing")


class OperationTimer:
    """Track operation timing with structured logging.

    Usage:
        timer = OperationTimer("answer_generate", query="...", chunks=5)
        ... do work ...
        timer.done(status="ok", answer_len=120)
    """

    def __init__(self, operation: str, **inputs: Any) -> None:
        self.operation = operation
        self.inputs = inputs
        self._start = time.time()

    def done(self, **outputs: Any) -> float:
        """Log operation completion and return elapsed ms."""
        elapsed_ms = round((time.time() - self._start) * 1000, 1)
        # outputs override inputs to avoid duplicate kwarg errors
        merged = {**self.inputs, **outputs}
        logger.info(
            f"{self.operation}_done",
            operation=self.operation,
            elapsed_ms=elapsed_ms,
            **merged,
        )
        return elapsed_ms

    def fail(self, error: str) -> float:
        """Log operation failure and return elapsed ms."""
        elapsed_ms = round((time.time() - self._start) * 1000, 1)
        logger.warning(
            f"{self.operation}_fail",
            operation=self.operation,
            elapsed_ms=elapsed_ms,
            error=error,
            **self.inputs,
        )
        return elapsed_ms


@contextmanager
def timed(operation: str, **inputs: Any):
    """Context manager that logs operation start, duration, and result.

    Usage:
        with timed("vector_index_build", chunk_count=len(chunks)) as t:
            ... do work ...
            t["status"] = "ok"
    """
    timer = OperationTimer(operation, **inputs)
    result: dict[str, Any] = {}
    try:
        yield result
        timer.done(**result)
    except Exception as e:
        timer.fail(str(e))
        raise
