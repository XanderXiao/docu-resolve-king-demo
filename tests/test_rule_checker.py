"""基于规则的自检流程测试。"""

import pytest

from src.common.config import AppConfig
from src.common.models import Chunk, GeneratedAnswer, Reference
from src.self_check.rule_checker import RuleBasedChecker


def _make_chunk(page: int, content: str, score: float = 0.8) -> Chunk:
    return Chunk(
        chunk_id=f"chunk_p{page}_para_0",
        content=content,
        chunk_type="paragraph",
        source_page=page,
        relevance_score=score,
    )


def _make_config(**kwargs) -> AppConfig:
    """创建带覆盖参数的测试配置。"""
    base = {
        "retrieval_relevance_threshold": 0.3,
        "self_check_number_match_strict": True,
    }
    base.update(kwargs)
    return AppConfig(**base)


class TestInsufficientEvidence:
    """检查 0：LLM 判定证据不足且答案包含拒答关键词 → 必须拒绝。"""

    def test_insufficient_with_refusal_text_refuses(self):
        config = _make_config()
        checker = RuleBasedChecker(config)
        answer = GeneratedAnswer(
            answer="根据提供的参考材料，无法回答此问题",
            references=[],
            sufficiency="insufficient",
        )
        retrieval = [_make_chunk(page=1, content="一些相关内容", score=0.8)]
        result = checker.check(answer, retrieval)
        assert result.should_refuse is True
        assert result.confidence == 0.0
        assert any("证据不足" in issue for issue in result.issues)

    def test_insufficient_without_refusal_text_passes(self):
        """sufficiency=insufficient 但答案不含拒答关键词 → 不立即拒绝。"""
        config = _make_config()
        checker = RuleBasedChecker(config)
        answer = GeneratedAnswer(
            answer="材料中提到了相关内容但信息有限",
            references=[],
            sufficiency="insufficient",
        )
        retrieval = [_make_chunk(page=1, content="相关内容", score=0.8)]
        result = checker.check(answer, retrieval)
        assert result.should_refuse is False
        assert result.confidence > 0.0

    def test_insufficient_with_refs_passes(self):
        """sufficiency=insufficient 但有引用 → 不立即拒绝。"""
        config = _make_config()
        checker = RuleBasedChecker(config)
        answer = GeneratedAnswer(
            answer="部分回答",
            references=[Reference(page=1)],
            sufficiency="insufficient",
        )
        retrieval = [_make_chunk(page=1, content="相关内容", score=0.8)]
        result = checker.check(answer, retrieval)
        assert result.should_refuse is False
        assert result.confidence > 0.0

    def test_partial_sufficiency_passes(self):
        """sufficiency=partial → 不触发拒答。"""
        config = _make_config()
        checker = RuleBasedChecker(config)
        answer = GeneratedAnswer(
            answer="部分回答",
            references=[],
            sufficiency="partial",
        )
        retrieval = [_make_chunk(page=1, content="相关内容", score=0.8)]
        result = checker.check(answer, retrieval)
        assert result.should_refuse is False


class TestEmptyRetrieval:
    """检查 1：空检索结果必须拒绝回答。"""

    def test_empty_retrieval_refuses(self):
        config = _make_config()
        checker = RuleBasedChecker(config)
        answer = GeneratedAnswer(answer="这是一条回答", references=[Reference(page=1)])
        result = checker.check(answer, retrieval=[])
        assert result.should_refuse is True
        assert result.confidence == 0.0
        assert len(result.issues) > 0


class TestCitationPageRange:
    """检查 2：引用页码超出范围。"""

    def test_citation_page_exceeds_max(self):
        config = _make_config()
        checker = RuleBasedChecker(config)
        answer = GeneratedAnswer(
            answer="根据标准规定",
            references=[Reference(page=10)],
        )
        retrieval = [_make_chunk(page=3, content="标准内容")]
        result = checker.check(answer, retrieval)
        assert any("超出检索范围" in issue for issue in result.issues)
        assert result.confidence < 1.0

    def test_citation_page_within_range(self):
        config = _make_config()
        checker = RuleBasedChecker(config)
        answer = GeneratedAnswer(
            answer="根据第3页规定",
            references=[Reference(page=2)],
        )
        retrieval = [_make_chunk(page=3, content="标准内容")]
        result = checker.check(answer, retrieval)
        assert not any("超出检索范围" in issue for issue in result.issues)


class TestScoreThreshold:
    """检查 3：最高分低于阈值。"""

    def test_low_score_triggers_issue(self):
        config = _make_config(retrieval_relevance_threshold=0.5)
        checker = RuleBasedChecker(config)
        answer = GeneratedAnswer(answer="回答内容", references=[])
        retrieval = [_make_chunk(page=1, content="低分内容", score=0.2)]
        result = checker.check(answer, retrieval)
        assert any("低于阈值" in issue for issue in result.issues)
        assert result.confidence < 1.0

    def test_high_score_passes(self):
        config = _make_config(retrieval_relevance_threshold=0.3)
        checker = RuleBasedChecker(config)
        answer = GeneratedAnswer(answer="回答内容", references=[])
        retrieval = [_make_chunk(page=1, content="高分内容", score=0.8)]
        result = checker.check(answer, retrieval)
        assert not any("低于阈值" in issue for issue in result.issues)


class TestCitationOverlap:
    """检查 4：引用页码与检索页码无重叠。"""

    def test_no_overlap_triggers_hallucination_warning(self):
        config = _make_config()
        checker = RuleBasedChecker(config)
        answer = GeneratedAnswer(
            answer="回答",
            references=[Reference(page=5), Reference(page=6)],
        )
        retrieval = [_make_chunk(page=1, content="内容"), _make_chunk(page=2, content="内容")]
        result = checker.check(answer, retrieval)
        assert any("幻觉" in issue for issue in result.issues)

    def test_overlap_passes(self):
        config = _make_config()
        checker = RuleBasedChecker(config)
        answer = GeneratedAnswer(
            answer="回答",
            references=[Reference(page=1)],
        )
        retrieval = [_make_chunk(page=1, content="内容"), _make_chunk(page=2, content="内容")]
        result = checker.check(answer, retrieval)
        assert not any("幻觉" in issue for issue in result.issues)


class TestNumberConsistency:
    """检查 5：回答中的数值必须有来源依据。"""

    def test_ungrounded_number_detected(self):
        config = _make_config(self_check_number_match_strict=True)
        checker = RuleBasedChecker(config)
        answer = GeneratedAnswer(
            answer="硬度应达到HRC 65",
            references=[],
        )
        retrieval = [_make_chunk(page=1, content="材料强度应≥400MPa")]
        result = checker.check(answer, retrieval)
        assert any("数值" in issue for issue in result.issues)

    def test_grounded_number_passes(self):
        config = _make_config(self_check_number_match_strict=True)
        checker = RuleBasedChecker(config)
        answer = GeneratedAnswer(
            answer="强度应≥400MPa",
            references=[],
        )
        retrieval = [_make_chunk(page=1, content="材料强度应≥400MPa")]
        result = checker.check(answer, retrieval)
        assert not any("数值" in issue for issue in result.issues)

    def test_number_check_disabled(self):
        config = _make_config(self_check_number_match_strict=False)
        checker = RuleBasedChecker(config)
        answer = GeneratedAnswer(
            answer="硬度应达到HRC 99",
            references=[],
        )
        retrieval = [_make_chunk(page=1, content="材料说明")]
        result = checker.check(answer, retrieval)
        assert not any("数值" in issue for issue in result.issues)


class TestConfidenceClamping:
    """置信度应被限制在 [0, 1] 范围内。"""

    def test_confidence_never_negative(self):
        config = _make_config(retrieval_relevance_threshold=0.9)
        checker = RuleBasedChecker(config)
        # 同时触发多个问题
        answer = GeneratedAnswer(
            answer="回答中有很多数值 999 和 888",
            references=[Reference(page=100)],
        )
        retrieval = [_make_chunk(page=1, content="内容", score=0.1)]
        result = checker.check(answer, retrieval)
        assert result.confidence >= 0.0


class TestNumberExtraction:
    """测试数值提取辅助方法。"""

    def test_extract_integers(self):
        nums = RuleBasedChecker._extract_numbers("400和500.5以及3.14")
        assert "400" in nums
        assert "500.5" in nums
        assert "3.14" in nums

    def test_extract_no_numbers(self):
        nums = RuleBasedChecker._extract_numbers("没有数字的文本")
        assert nums == []
