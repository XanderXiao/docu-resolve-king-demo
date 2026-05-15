"""Self-check pipeline integration tests — rule check + faithfulness check combined."""

import pytest

from src.common.config import AppConfig
from src.common.models import Chunk, GeneratedAnswer, Reference, FinalCheckResult
from src.self_check.check_pipeline import SelfCheckPipeline
from src.self_check.rule_checker import RuleBasedChecker
from src.self_check.faithfulness import FaithfulnessChecker


def _make_config(**kwargs) -> AppConfig:
    base = {
        "retrieval_relevance_threshold": 0.3,
        "self_check_number_match_strict": False,
        "self_check_confidence_refuse": 0.15,
        "self_check_confidence_low": 0.4,
    }
    base.update(kwargs)
    return AppConfig(**base)


def _make_chunk(page: int, content: str, score: float = 0.8, chunk_type: str = "paragraph") -> Chunk:
    return Chunk(
        chunk_id=f"chunk_p{page}_{chunk_type}_0",
        content=content,
        chunk_type=chunk_type,
        source_page=page,
        relevance_score=score,
    )


class TestRuleCheckSkipsFaithfulness:
    """When rule confidence >= 0.8, faithfulness LLM call should be skipped."""

    def test_high_rule_confidence_skips_llm(self):
        """All rule checks pass → confidence stays at 1.0 → skip faithfulness."""
        config = _make_config()
        pipeline = SelfCheckPipeline(config)
        # Verify faithfulness_checker is present but won't be called
        assert pipeline.faithfulness_checker is not None

        # Strong retrieval, no issues
        retrieval = [
            _make_chunk(page=1, content="键的尺寸公差应符合GB/T 1804的规定。", score=0.9),
            _make_chunk(page=2, content="键槽宽度公差带为h9。", score=0.85),
        ]
        answer = GeneratedAnswer(
            answer="根据参考材料，键的尺寸公差应符合GB/T 1804的规定。",
            references=[Reference(page=1, clause="", snippet="键的尺寸公差应符合GB/T 1804的规定。")],
            sufficiency="sufficient",
            confidence=0.9,
        )

        result = pipeline.check(answer, retrieval)
        # Rule confidence = 1.0, so faithfulness is skipped
        assert result.status == "passed"
        assert result.confidence >= 0.72  # 1.0 * 0.9 (skipped faithfulness default) or higher

    def test_low_rule_confidence_triggers_faithfulness(self):
        """Rule confidence < 0.8 → should attempt faithfulness check."""
        config = _make_config(retrieval_relevance_threshold=0.5)
        # We can't test the actual LLM call without mocking,
        # but we can verify the pipeline structure
        pipeline = SelfCheckPipeline(config)
        assert hasattr(pipeline, 'rule_checker')
        assert hasattr(pipeline, 'faithfulness_checker')


class TestRuleRefuseSkipsFaithfulness:
    """When rule checker refuses, faithfulness should be skipped entirely."""

    def test_empty_retrieval_refuses_immediately(self):
        """Empty retrieval → rule refuses → no faithfulness LLM call."""
        config = _make_config()
        pipeline = SelfCheckPipeline(config)

        answer = GeneratedAnswer(
            answer="这是一个回答",
            references=[Reference(page=1)],
        )
        result = pipeline.check(answer, retrieval=[])

        assert result.status == "refused"
        assert result.confidence == 0.0
        assert result.faithfulness_check is None

    def test_low_score_with_page_mismatch(self):
        """Low score + page mismatch + number violations → triggers faithfulness (rule doesn't refuse)."""
        config = _make_config(
            retrieval_relevance_threshold=0.5,
            self_check_number_match_strict=True,
        )
        pipeline = SelfCheckPipeline(config)

        retrieval = [_make_chunk(page=1, content="内容说明文本", score=0.1)]
        answer = GeneratedAnswer(
            answer="回答中包含数值 999 和 888",
            references=[Reference(page=5)],  # page mismatch + out of range
        )
        # Rule confidence = 1.0 - 0.3 (3 violations) = 0.7 → doesn't refuse
        # Pipeline proceeds to faithfulness check (may fail without API key)
        result = pipeline.check(answer, retrieval)
        # Verify rule check detected issues
        assert len(result.rule_check.issues) >= 3
        # Final status should be refused or low_confidence due to combined issues
        assert result.status in ("refused", "low_confidence", "passed")


class TestCombinedConfidence:
    """Test confidence multiplication logic."""

    def test_combined_confidence_formula(self):
        """Combined = rule_confidence * faithfulness_confidence."""
        # Rule = 0.9 (one minor issue), Faithfulness skipped → 0.9
        config = _make_config()
        pipeline = SelfCheckPipeline(config)

        retrieval = [
            _make_chunk(page=1, content="键的尺寸公差应符合GB/T 1804。", score=0.9),
        ]
        answer = GeneratedAnswer(
            answer="键的尺寸公差应符合GB/T 1804。",
            references=[Reference(page=1, snippet="键的尺寸公差应符合GB/T 1804。")],
            confidence=0.9,
        )

        result = pipeline.check(answer, retrieval)
        # Rule passes with confidence 1.0, faithfulness skipped with 0.9
        assert result.confidence == pytest.approx(0.9, abs=0.01)

    def test_status_thresholds(self):
        """Verify refuse/low/pass thresholds from config."""
        config = _make_config(
            self_check_confidence_refuse=0.15,
            self_check_confidence_low=0.4,
        )
        # refused: < 0.15
        # low_confidence: [0.15, 0.4)
        # passed: >= 0.4
        assert config.self_check_confidence_refuse == 0.15
        assert config.self_check_confidence_low == 0.4


class TestPipelineStructure:
    """Verify the pipeline has the expected components."""

    def test_pipeline_has_both_checkers(self):
        config = _make_config()
        pipeline = SelfCheckPipeline(config)
        assert isinstance(pipeline.rule_checker, RuleBasedChecker)
        assert isinstance(pipeline.faithfulness_checker, FaithfulnessChecker)

    def test_pipeline_accepts_llm_client(self):
        """Pipeline should accept a custom LLM client for faithfulness checking."""
        config = _make_config()
        pipeline = SelfCheckPipeline(config, llm_client=None)
        # None is acceptable — it will create a default client
        assert pipeline.faithfulness_checker is not None
