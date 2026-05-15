"""查询扩展：基于同义词匹配、HyDE 和 LLM 分解的查询扩展。"""

from __future__ import annotations

import logging
import time
from typing import Optional

from src.common.config import AppConfig
from src.common.llm_client import LLMClient
from src.common.models import LLMCallInput

logger = logging.getLogger(__name__)

DOMAIN_SYNONYMS: dict[str, list[str]] = {
    "公差": ["公差", "偏差", "容差", "公差带"],
    "粗糙度": ["粗糙度", "光洁度", "表面粗糙度"],
    "键槽": ["键槽", "槽宽"],
    "配合": ["配合", "间隙", "过盈"],
}


class QueryExpander:
    """使用同义词匹配、HyDE 和 LLM 分解的查询扩展。

    Methods:
        expand_synonyms(query) -> list[str]: 基于同义词扩展查询
        hyde_search(query) -> str: 生成假设性回答用于 HyDE
        decompose_query(query) -> list[str]: 将复杂查询分解为子查询
    """

    def __init__(self, config: AppConfig, llm_client: LLMClient | None = None) -> None:
        self._config = config
        self.llm: Optional[LLMClient] = llm_client or LLMClient(config)

    def expand_synonyms(self, query: str) -> list[str]:
        """在查询中查找领域术语，返回原始查询和扩展查询列表。

        Input:
            query: str — 原始查询

        Output:
            list[str] — 扩展后的查询列表（含原始查询）
        """
        results = [query]

        for term, synonyms in DOMAIN_SYNONYMS.items():
            if term in query:
                for syn in synonyms:
                    if syn != term:
                        expanded = query.replace(term, syn)
                        results.append(expanded)

        return results

    def hyde_search(self, query: str) -> str:
        """使用 LLM 生成假设性回答，用于 HyDE（假设性文档嵌入）。

        Input:
            query: str — 原始查询

        Output:
            str — 假设性回答文本，用作替代查询
        """
        start = time.time()
        prompt = (
            "请根据以下问题生成一个简短的假设性回答。"
            "回答应该像来自技术文档的片段，包含相关的专业术语和数值。\n\n"
            f"问题：{query}\n\n"
            "假设性回答："
        )

        if not self.llm:
            return query

        input_data = LLMCallInput(
            operation="hyde_generate",
            model=self._config.llm_model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.5,
            max_tokens=300,
            timeout=self._config.llm_timeout,
        )

        output = self.llm.call(input_data)

        if not output.success:
            logger.warning("hyde_generate_error", error=output.error)
            return query

        elapsed_ms = round((time.time() - start) * 1000, 1)
        logger.info("hyde_generate_done", latency_ms=elapsed_ms, prompt_tokens=output.prompt_tokens)
        return output.content.strip()

    def decompose_query(self, query: str) -> list[str]:
        """使用 LLM 将复杂查询分解为更简单的子查询。

        Input:
            query: str — 原始查询

        Output:
            list[str] — 子查询列表
        """
        start = time.time()
        prompt = (
            "将以下复杂问题拆分为 2-4 个更简单的子问题，每个子问题应聚焦于一个具体方面。\n"
            "每行输出一个子问题，不要添加编号或其他格式。\n\n"
            f"原始问题：{query}\n\n"
            "子问题："
        )

        if not self.llm:
            return [query]

        input_data = LLMCallInput(
            operation="query_decompose",
            model=self._config.llm_model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,
            max_tokens=200,
            timeout=self._config.llm_timeout,
        )

        output = self.llm.call(input_data)

        if not output.success:
            logger.warning("query_decompose_error", error=output.error)
            return [query]

        sub_queries: list[str] = []
        for line in output.content.strip().split("\n"):
            line = line.strip()
            if line:
                cleaned = line.lstrip("0123456789.-•) ")
                if cleaned:
                    sub_queries.append(cleaned)

        elapsed_ms = round((time.time() - start) * 1000, 1)
        logger.info(
            "query_decompose_done",
            sub_count=len(sub_queries),
            latency_ms=elapsed_ms,
            prompt_tokens=output.prompt_tokens,
        )

        return sub_queries if sub_queries else [query]
