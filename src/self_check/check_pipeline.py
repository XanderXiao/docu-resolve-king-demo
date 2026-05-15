"""组合式自检流水线：规则校验 + 事实一致性校验。"""

from __future__ import annotations

import logging
import time
from typing import Any

from src.common.config import AppConfig
from src.common.models import Chunk, FinalCheckResult, GeneratedAnswer
from src.self_check.faithfulness import FaithfulnessChecker
from src.self_check.rule_checker import RuleBasedChecker

logger = logging.getLogger(__name__)


class SelfCheckPipeline:
    """双层自检流水线。

    第一层：基于规则的确定性校验。
    第二层：基于 LLM 的事实一致性校验。

    判定逻辑：
    - 规则校验要求拒绝 → 立即返回拒绝。
    - 组合置信度 < 拒绝阈值 → 拒绝。
    - 组合置信度 < 低置信度阈值 → 低置信度。
    - 组合置信度 >= 低置信度阈值 → 通过。
    """

    def __init__(self, config: AppConfig, llm_client: Any = None) -> None:
        self.config = config
        self.rule_checker = RuleBasedChecker(config)
        self.faithfulness_checker = FaithfulnessChecker(config, llm_client=llm_client)

    def check(self, answer: GeneratedAnswer, retrieval: list[Chunk]) -> FinalCheckResult:
        """执行完整的自检流水线并返回 FinalCheckResult。

        Input:
            answer: GeneratedAnswer — 生成的答案
            retrieval: list[Chunk] — 检索结果

        Output:
            FinalCheckResult — 最终检查结果（status, confidence, reason）

        Steps:
            1. Rule Check: 基于规则的确定性校验
                Input: GeneratedAnswer, retrieval
                Output: CheckResult

            2. Faithfulness Check: 基于 LLM 的事实一致性校验
                Input: answer text, retrieval
                Output: FaithfulnessResult
        """
        check_start = time.time()

        logger.info(
            "self_check_start",
            answer_len=len(answer.answer),
            chunk_count=len(retrieval),
            confidence=round(answer.confidence, 3),
        )

        # Step 1: rule-based check
        rule_start = time.time()
        rule_result = self.rule_checker.check(answer, retrieval)
        rule_ms = round((time.time() - rule_start) * 1000, 1)

        logger.info(
            "self_check_rule_done",
            confidence=round(rule_result.confidence, 3),
            should_refuse=rule_result.should_refuse,
            top_score=round(rule_result.top_retrieval_score, 3),
            issues=rule_result.issues,
            ms=rule_ms,
        )

        # Rule checker refuses — skip faithfulness LLM call
        if rule_result.should_refuse:
            total_ms = round((time.time() - check_start) * 1000, 1)
            result = FinalCheckResult(
                status="refused",
                confidence=0.0,
                reason="检索结果为空或相关度过低，拒绝回答",
                rule_check=rule_result,
                faithfulness_check=None,
            )
            logger.info("self_check_done", status=result.status, rule_ms=rule_ms, faithfulness_ms=0, total_ms=total_ms, faithfulness_skipped=True)
            return result

        # Skip faithfulness LLM call when rule check passes with high confidence.
        # This saves a 5-10s API call on the fast path.
        if rule_result.confidence >= 0.8:
            from src.common.models import FaithfulnessResult

            total_ms = round((time.time() - check_start) * 1000, 1)
            faithfulness_result = FaithfulnessResult(
                faithful=True,
                ungrounded_statements=[],
                confidence=0.9,
            )
            combined_confidence = rule_result.confidence * faithfulness_result.confidence
            reason = "规则检查通过，跳过事实核查"

            if combined_confidence < self.config.self_check_confidence_refuse:
                status = "refused"
            elif combined_confidence < self.config.self_check_confidence_low:
                status = "low_confidence"
            else:
                status = "passed"

            result = FinalCheckResult(
                status=status,
                confidence=combined_confidence,
                reason=reason,
                rule_check=rule_result,
                faithfulness_check=faithfulness_result,
            )
            logger.info("self_check_done", status=status, rule_ms=rule_ms, faithfulness_ms=0, total_ms=total_ms, faithfulness_skipped=True)
            return result

        # Step 2: faithfulness check
        faith_start = time.time()
        faithfulness_result = self.faithfulness_checker.check(answer.answer, retrieval)
        faith_ms = round((time.time() - faith_start) * 1000, 1)

        logger.info(
            "self_check_faithfulness_done",
            faithful=faithfulness_result.faithful,
            confidence=round(faithfulness_result.confidence, 3),
            ungrounded=len(faithfulness_result.ungrounded_statements),
            ms=faith_ms,
        )

        # Calculate combined confidence
        combined_confidence = rule_result.confidence * faithfulness_result.confidence

        # Build reason description
        reasons: list[str] = []
        if rule_result.issues:
            reasons.append(f"规则检查问题: {'; '.join(rule_result.issues)}")
        if not faithfulness_result.faithful:
            reasons.append(
                f"事实核查发现无依据陈述: "
                f"{'; '.join(faithfulness_result.ungrounded_statements)}"
            )
        if not reasons:
            reasons.append("所有检查通过")

        reason = " | ".join(reasons)

        # Determine final status
        if combined_confidence < self.config.self_check_confidence_refuse:
            status = "refused"
        elif combined_confidence < self.config.self_check_confidence_low:
            status = "low_confidence"
        else:
            status = "passed"

        total_ms = round((time.time() - check_start) * 1000, 1)

        result = FinalCheckResult(
            status=status,
            confidence=combined_confidence,
            reason=reason,
            rule_check=rule_result,
            faithfulness_check=faithfulness_result,
        )

        logger.info(
            "self_check_done",
            status=status,
            combined_confidence=round(combined_confidence, 3),
            rule_ms=rule_ms,
            faithfulness_ms=faith_ms,
            total_ms=total_ms,
        )

        return result
