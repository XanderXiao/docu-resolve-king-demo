"""查询反射：评估初次检索结果并在必要时重写查询。"""

from __future__ import annotations

import logging
import time
from typing import Any, Optional

from src.common.config import AppConfig
from src.common.llm_client import LLMClient
from src.common.models import Chunk, LLMCallInput

logger = logging.getLogger(__name__)


class ReflectionRetriever:
    """评估初次检索结果并在必要时重写查询。

    Input (retrieve method):
        query: str — 原始查询
        first_pass_results: list[Chunk] — 初次检索结果
        retriever: Any — 检索器实例
        chunk_map: dict | None — 分块映射

    Output:
        list[Chunk] — 评估后（可能含重写查询后合并）的检索结果
    """

    _TOP_SCORE_THRESHOLD = 0.5
    _MIN_COUNT_THRESHOLD = 5

    def __init__(self, config: AppConfig, llm_client: LLMClient | None = None) -> None:
        self._config = config
        self.llm: Optional[LLMClient] = llm_client or LLMClient(config)

    def retrieve(
        self,
        query: str,
        first_pass_results: list[Chunk],
        retriever: Any,
        chunk_map: Optional[dict] = None,
    ) -> list[Chunk]:
        """评估初次检索结果并在必要时重写查询。

        Input:
            query: str — 原始查询
            first_pass_results: list[Chunk] — 初次检索结果
            retriever: Any — 检索器实例
            chunk_map: dict | None — 分块映射

        Output:
            list[Chunk] — 最终检索结果
        """
        start = time.time()

        if self._results_sufficient(first_pass_results):
            elapsed_ms = round((time.time() - start) * 1000, 1)
            logger.info("reflection_sufficient", chunk_count=len(first_pass_results), ms=elapsed_ms)
            return first_pass_results

        logger.info("reflection_insufficient", query=query[:80], chunk_count=len(first_pass_results))

        rewritten = self._rewrite_query(query, first_pass_results)
        second_pass: list[Chunk] = retriever.retrieve(rewritten, chunk_map=chunk_map)
        merged = self._merge_results(first_pass_results, second_pass)

        elapsed_ms = round((time.time() - start) * 1000, 1)
        logger.info(
            "reflection_done",
            rewritten=rewritten[:80],
            second_count=len(second_pass),
            merged_count=len(merged),
            ms=elapsed_ms,
        )

        return merged

    def _results_sufficient(self, results: list[Chunk]) -> bool:
        """检查检索结果是否满足质量阈值。"""
        if not results:
            return False

        top_score = max(c.relevance_score for c in results)
        return top_score >= self._TOP_SCORE_THRESHOLD or len(results) >= self._MIN_COUNT_THRESHOLD

    def _rewrite_query(self, query: str, results: list[Chunk]) -> str:
        """使用 LLM 分析初次检索结果并重写查询。

        Input:
            query: str — 原始查询
            results: list[Chunk] — 初次检索结果

        Output:
            str — 重写后的查询
        """
        snippets: list[str] = []
        for c in results[:3]:
            preview = c.content[:200].replace("\n", " ")
            snippets.append(f"[score:{c.relevance_score:.2f}] {preview}")

        context_str = "\n".join(snippets) if snippets else "（无检索结果）"

        prompt = (
            "你是一个技术文档检索助手。用户提出了一个问题，但初次检索结果不理想。\n"
            "请分析以下信息，重新构造一个更适合检索的查询语句。\n\n"
            f"原始问题：{query}\n\n"
            f"初次检索结果摘要：\n{context_str}\n\n"
            "请生成一个更精确的检索查询，要求：\n"
            "1. 包含与问题最相关的技术术语\n"
            "2. 简洁明确，不超过 20 个字\n"
            "3. 只输出查询语句本身，不要解释\n\n"
            "检索查询："
        )

        input_data = LLMCallInput(
            operation="reflection_rewrite",
            model=self._config.llm_model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,
            max_tokens=100,
            timeout=self._config.llm_timeout,
        )

        if not self.llm:
            return query

        output = self.llm.call(input_data)

        if not output.success:
            logger.warning("reflection_rewrite_error", error=output.error)
            return query

        rewritten = output.content.strip()
        logger.info(
            "reflection_rewrite_done",
            original=query[:80],
            rewritten=rewritten[:80],
            latency_ms=output.latency_ms,
        )

        return rewritten if rewritten else query

    @staticmethod
    def _merge_results(first: list[Chunk], second: list[Chunk]) -> list[Chunk]:
        """按 chunk_id 合并两个结果列表，保留较高分数。

        Input:
            first: list[Chunk] — 第一次检索结果
            second: list[Chunk] — 第二次检索结果

        Output:
            list[Chunk] — 合并去重后的结果
        """
        merged: dict[str, Chunk] = {}

        for chunk in first:
            merged[chunk.chunk_id] = chunk

        for chunk in second:
            existing = merged.get(chunk.chunk_id)
            if existing is None or chunk.relevance_score > existing.relevance_score:
                merged[chunk.chunk_id] = chunk

        return sorted(merged.values(), key=lambda c: c.relevance_score, reverse=True)
