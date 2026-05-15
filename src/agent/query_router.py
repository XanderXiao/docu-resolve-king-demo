"""查询路由：通过规则 + 可选 LLM 将查询分类为快速路径或深度路径。"""

from __future__ import annotations

import json
import re
import time
from typing import Any

from src.common.config import AppConfig
from src.common.llm_client import LLMClient
from src.common.logging import get_logger
from src.common.models import LLMCallInput, RouteDecision

logger = get_logger("query_router")

FAST_PATTERNS = [
    (r"标准号|条款|编号|页码", "询问具体标准号、条款或页码"),
    (r"是什么|是多少|定义", "询问定义或是什么的问题"),
    (r"GBT|GB/T|ISO|DIN", "引用了具体标准代号"),
]

COMPLEX_PATTERNS = [
    (r"有哪些|分别|对比|区别|关系", "询问列举、对比或关系"),
    (r"为什么|如何理解|怎么看待", "询问解释或理解方式"),
    (r"包括.*和.*以及", "询问需要综合归纳的多部分内容"),
]


class QueryRouter:
    """将输入查询路由到快速路径（单次检索）或深度路径（ReAct 循环）。

    Input (route method):
        query: str — 用户查询

    Output:
        RouteDecision — 路径选择（fast/deep）、置信度、理由
    """

    def __init__(self, config: AppConfig, llm_client: LLMClient | None = None) -> None:
        self.config = config
        self._fast_compiled = [(re.compile(p), r) for p, r in FAST_PATTERNS]
        self._complex_compiled = [(re.compile(p), r) for p, r in COMPLEX_PATTERNS]
        self.llm: LLMClient | None = None

        if not config.agent_rule_only:
            self.llm = llm_client or LLMClient(config)

    def route(self, query: str) -> RouteDecision:
        """先用规则将查询分类为 fast 或 deep，规则不明确时使用可选 LLM。

        Input:
            query: str — 用户查询

        Output:
            RouteDecision — 路由决策
        """
        route_start = time.time()

        for pattern, reason in self._complex_compiled:
            if pattern.search(query):
                elapsed_ms = round((time.time() - route_start) * 1000, 1)
                decision = RouteDecision(path="deep", confidence=0.85, reason=f"复杂模式: {reason}")
                logger.info("route_done", method="rule", route="deep", reason=reason, ms=elapsed_ms)
                return decision

        for pattern, reason in self._fast_compiled:
            if pattern.search(query):
                elapsed_ms = round((time.time() - route_start) * 1000, 1)
                decision = RouteDecision(path="fast", confidence=0.85, reason=f"快速模式: {reason}")
                logger.info("route_done", method="rule", route="fast", reason=reason, ms=elapsed_ms)
                return decision

        if self.config.agent_rule_only:
            elapsed_ms = round((time.time() - route_start) * 1000, 1)
            decision = RouteDecision(
                path=self.config.agent_default_path,
                confidence=0.5,
                reason="没有匹配到模式，使用默认路径",
            )
            logger.info("route_done", method="rule_default", route=decision.path, ms=elapsed_ms)
            return decision

        decision = self._llm_classify(query)
        elapsed_ms = round((time.time() - route_start) * 1000, 1)
        logger.info("route_done", method="llm", route=decision.path, ms=elapsed_ms)
        return decision

    def _llm_classify(self, query: str) -> RouteDecision:
        """当规则无法明确分类时，使用 LLM 判断查询复杂度。

        Input:
            query: str — 用户查询

        Output:
            RouteDecision — LLM 分类结果
        """
        if not self.llm:
            return RouteDecision(
                path=self.config.agent_default_path,
                confidence=0.5,
                reason="LLM 客户端不可用，使用默认路径",
            )

        prompt = (
            "你是一个查询分类助手。判断以下查询是简单查询还是复杂查询。\n"
            "简单查询(fast): 查找具体条款、标准号、定义、单一事实。\n"
            "复杂查询(deep): 需要多步推理、对比分析、综合归纳、解释原因。\n\n"
            f"查询: {query}\n\n"
            '请以JSON格式回复: {"path": "fast"或"deep", "confidence": 0.0-1.0, "reason": "分类理由"}'
        )

        input_data = LLMCallInput(
            operation="query_route",
            model=self.config.llm_model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,
            max_tokens=200,
            timeout=self.config.llm_timeout,
        )

        output = self.llm.call(input_data)

        if not output.success:
            logger.warning("llm_route_error", error=output.error)
            return RouteDecision(
                path=self.config.agent_default_path,
                confidence=0.5,
                reason=f"LLM 错误: {output.error}",
            )

        try:
            result = json.loads(output.content)
        except json.JSONDecodeError:
            logger.warning("llm_route_parse_error", content=output.content[:200])
            return RouteDecision(
                path=self.config.agent_default_path,
                confidence=0.5,
                reason="LLM 响应解析失败",
            )

        path = result.get("path", self.config.agent_default_path)
        if path not in ("fast", "deep"):
            path = self.config.agent_default_path

        logger.info(
            "llm_route_result",
            path=path,
            confidence=result.get("confidence", 0.5),
            reason=result.get("reason", ""),
            latency_ms=output.latency_ms,
        )

        return RouteDecision(
            path=path,
            confidence=float(result.get("confidence", 0.5)),
            reason=result.get("reason", "LLM 分类"),
        )
