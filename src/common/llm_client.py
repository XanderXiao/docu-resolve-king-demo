"""Unified LLM call wrapper with structured input/output and timing."""

from __future__ import annotations

import time
from typing import Any

from openai import OpenAI

from src.common.config import AppConfig
from src.common.logging import get_logger
from src.common.models import LLMCallInput, LLMCallOutput

logger = get_logger("llm_client")


class LLMClient:
    """Central LLM client that wraps all model calls with timing and logging.

    Every call goes through this layer so we have:
    - consistent input/output types (LLMCallInput / LLMCallOutput)
    - structured logging of inputs, outputs, and latency
    - token usage tracking
    - uniform error handling
    """

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self._client = OpenAI(
            api_key=config.llm_api_key or "dummy",
            base_url=config.llm_base_url,
            timeout=config.llm_timeout,
            max_retries=config.llm_max_retries,
        )

    def call(self, input_data: LLMCallInput) -> LLMCallOutput:
        """Execute an LLM chat completion with timing and logging.

        Args:
            input_data: LLMCallInput with operation name, messages, model, etc.

        Returns:
            LLMCallOutput with content, token usage, and latency_ms.
        """
        start = time.time()

        log_inputs: dict[str, Any] = {
            "operation": input_data.operation,
            "model": input_data.model,
            "message_count": len(input_data.messages),
            "total_prompt_chars": sum(len(m.get("content", "")) for m in input_data.messages),
            "temperature": input_data.temperature,
            "max_tokens": input_data.max_tokens,
        }

        logger.info("llm_call_start", **log_inputs)
        logger.debug(
            "llm_call_messages",
            operation=input_data.operation,
            messages=[
                {"role": m["role"], "preview": m["content"][:500]}
                for m in input_data.messages
            ],
        )

        try:
            response = self._client.chat.completions.create(
                model=input_data.model,
                messages=input_data.messages,
                temperature=input_data.temperature,
                max_tokens=input_data.max_tokens,
            )

            content = response.choices[0].message.content or ""
            usage = response.usage

            prompt_tokens = usage.prompt_tokens if usage else 0
            completion_tokens = usage.completion_tokens if usage else 0
            total_tokens = usage.total_tokens if usage else 0

            elapsed_ms = round((time.time() - start) * 1000, 1)

            logger.info(
                "llm_call_done",
                operation=input_data.operation,
                model=input_data.model,
                latency_ms=elapsed_ms,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
                response_chars=len(content),
                response_preview=content[:300],
            )

            return LLMCallOutput(
                content=content,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
                latency_ms=elapsed_ms,
                success=True,
            )

        except Exception as e:
            elapsed_ms = round((time.time() - start) * 1000, 1)
            logger.error(
                "llm_call_error",
                operation=input_data.operation,
                model=input_data.model,
                latency_ms=elapsed_ms,
                error=str(e),
            )
            return LLMCallOutput(
                content="",
                latency_ms=elapsed_ms,
                success=False,
                error=str(e),
            )


class EmbeddingClient:
    """Central embedding client wrapper with timing and logging."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self._client = OpenAI(
            api_key=config.embedding_api_key or "dummy",
            base_url=config.embedding_base_url,
        )
        self._model = config.embedding_model

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Generate embeddings for a list of texts with timing and logging.

        Args:
            texts: List of text strings to embed.

        Returns:
            List of embedding vectors.
        """
        start = time.time()

        logger.info(
            "embedding_call_start",
            model=self._model,
            text_count=len(texts),
            total_chars=sum(len(t) for t in texts),
        )

        try:
            response = self._client.embeddings.create(
                model=self._model,
                input=texts,
            )
            sorted_data = sorted(response.data, key=lambda x: x.index)
            embeddings = [item.embedding for item in sorted_data]

            elapsed_ms = round((time.time() - start) * 1000, 1)
            logger.info(
                "embedding_call_done",
                model=self._model,
                embedding_count=len(embeddings),
                dimension=len(embeddings[0]) if embeddings else 0,
                latency_ms=elapsed_ms,
            )
            return embeddings

        except Exception as e:
            elapsed_ms = round((time.time() - start) * 1000, 1)
            logger.error(
                "embedding_call_error",
                model=self._model,
                latency_ms=elapsed_ms,
                error=str(e),
            )
            return []
