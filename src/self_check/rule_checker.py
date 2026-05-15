"""基于规则的校验器，用于根据检索结果验证生成回答的合法性。"""

from __future__ import annotations

import logging
import re

from src.common.config import AppConfig
from src.common.models import CheckResult, Chunk, GeneratedAnswer

logger = logging.getLogger(__name__)


class RuleBasedChecker:
    """对生成回答执行确定性的规则校验。

    五项检查：
    1. 检索结果为空 → 必须拒绝回答。
    2. 引用页码超出检索范围。
    3. 最高检索分数低于阈值。
    4. 引用页码与检索页码无交集（可能存在幻觉）。
    5. 数值一致性：回答中的数值与来源中的数值是否匹配。

    每个问题从置信度中扣除 0.15。
    """

    CONFIDENCE_DEDUCTION = 0.10

    def __init__(self, config: AppConfig) -> None:
        self.config = config

    def check(self, answer: GeneratedAnswer, retrieval: list[Chunk]) -> CheckResult:
        """执行全部规则校验并返回 CheckResult。"""
        issues: list[str] = []
        confidence = 1.0

        # 检查 0：LLM 明确表示证据不足且答案包含拒答关键词 → 拒绝
        if answer.sufficiency == "insufficient" and not answer.references:
            answer_lower = answer.answer.lower()
            refusal_keywords = ["无法回答", "无法直接回答", "没有找到", "未提及",
                                "未找到", "未包含", "不能回答", "不足以回答",
                                "无法直接得出", "无法得出", "无法确定", "没有明确"]
            if any(kw in answer_lower for kw in refusal_keywords):
                return CheckResult(
                    should_refuse=True,
                    issues=["LLM 判定证据不足且明确表示无法回答"],
                    confidence=0.0,
                    top_retrieval_score=0.0,
                )

        # 检查 1：检索结果为空
        if not retrieval:
            return CheckResult(
                should_refuse=True,
                issues=["未检索到相关文档，无法回答"],
                confidence=0.0,
                top_retrieval_score=0.0,
            )

        top_score = max(c.relevance_score for c in retrieval)

        # 检查 2：引用页码超出范围
        max_page = max(c.source_page for c in retrieval)
        retrieval_pages = {c.source_page for c in retrieval}

        for ref in answer.references:
            if ref.page > max_page:
                issues.append(f"引用页码 {ref.page} 超出检索范围（最大页码: {max_page}）")
                confidence -= self.CONFIDENCE_DEDUCTION

        # 检查 3：最高检索分数低于阈值
        threshold = self.config.retrieval_relevance_threshold
        if top_score < threshold:
            issues.append(
                f"最高检索相关度 {top_score:.3f} 低于阈值 {threshold}"
            )
            confidence -= self.CONFIDENCE_DEDUCTION

        # 检查 4：引用页码与检索页码无交集
        citation_pages = {ref.page for ref in answer.references}
        if citation_pages and not citation_pages.intersection(retrieval_pages):
            issues.append(
                f"引用页码 {sorted(citation_pages)} 与检索结果页码 "
                f"{sorted(retrieval_pages)} 无交集，可能存在幻觉"
            )
            confidence -= self.CONFIDENCE_DEDUCTION

        # 检查 5：数值一致性
        if self.config.self_check_number_match_strict:
            source_numbers = self._extract_numbers_from_chunks(retrieval)
            answer_numbers = self._extract_numbers(answer.answer)

            ungrounded_numbers = [
                num for num in answer_numbers if num not in source_numbers
            ]
            if ungrounded_numbers:
                issues.append(
                    f"回答中存在未在来源中出现的数值: {ungrounded_numbers[:5]}"
                )
                confidence -= self.CONFIDENCE_DEDUCTION

        # 判断是否应拒绝回答
        should_refuse = confidence <= 0.0

        # 将置信度限制在 [0, 1] 范围内
        confidence = max(0.0, min(1.0, confidence))

        return CheckResult(
            should_refuse=should_refuse,
            issues=issues,
            confidence=confidence,
            top_retrieval_score=top_score,
        )

    @staticmethod
    def _extract_numbers(text: str) -> list[str]:
        """从文本中提取数值字符串（整数和小数）。"""
        return re.findall(r"\d+(?:\.\d+)?", text)

    @staticmethod
    def _extract_numbers_from_chunks(chunks: list[Chunk]) -> set[str]:
        """从给定文本块内容中提取全部数值。"""
        numbers: set[str] = set()
        for chunk in chunks:
            numbers.update(re.findall(r"\d+(?:\.\d+)?", chunk.content))
        return numbers
