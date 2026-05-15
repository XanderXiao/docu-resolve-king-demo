"""生产环境安全防护测试。"""

import time

import pytest

from src.common.config import AppConfig
from src.common.models import ActionRecord, AgentState, Chunk
from src.agent.guardrail import ProductionGuardrail


def _make_config(**kwargs) -> AppConfig:
    base = {
        "agent_max_iterations": 5,
        "agent_global_timeout": 15,
        "agent_max_llm_calls": 8,
    }
    base.update(kwargs)
    return AppConfig(**base)


def _make_state(**kwargs) -> AgentState:
    base = {
        "query": "test query",
        "iterations": 0,
        "max_iterations": 5,
    }
    base.update(kwargs)
    return AgentState(**base)


class TestIterationLimit:
    def test_within_limit(self):
        config = _make_config()
        guardrail = ProductionGuardrail(config)
        state = _make_state(iterations=3)
        result = guardrail.check(state, config)
        assert result.action != "force_refuse"

    def test_exceeds_limit_with_answer(self):
        config = _make_config()
        guardrail = ProductionGuardrail(config)
        state = _make_state(iterations=5, current_answer="Found answer")
        result = guardrail.check(state, config)
        assert result.action == "force_output"

    def test_exceeds_limit_without_answer(self):
        config = _make_config()
        guardrail = ProductionGuardrail(config)
        state = _make_state(iterations=5, current_answer=None)
        result = guardrail.check(state, config)
        assert result.action == "force_refuse"


class TestTimeout:
    def test_within_timeout(self):
        config = _make_config(agent_global_timeout=15)
        guardrail = ProductionGuardrail(config)
        state = _make_state(elapsed_seconds=5.0)
        result = guardrail.check(state, config)
        assert result.action != "fallback_to_pipeline"

    def test_exceeds_timeout(self):
        config = _make_config(agent_global_timeout=15)
        guardrail = ProductionGuardrail(config)
        state = _make_state(elapsed_seconds=20.0)
        result = guardrail.check(state, config)
        assert result.action == "fallback_to_pipeline"


class TestRepeatedActions:
    def test_detects_repeated_action(self):
        config = _make_config()
        guardrail = ProductionGuardrail(config)
        state = _make_state(
            iterations=2,
            action_history=[
                ActionRecord(action="search", action_input="query1", observation="obs1", iteration=1),
                ActionRecord(action="search", action_input="query1", observation="obs2", iteration=2),
            ],
        )
        result = guardrail.check(state, config)
        assert result.action == "inject_hint"

    def test_different_actions_allowed(self):
        config = _make_config()
        guardrail = ProductionGuardrail(config)
        state = _make_state(
            iterations=2,
            action_history=[
                ActionRecord(action="search", action_input="query1", observation="obs1", iteration=1),
                ActionRecord(action="search", action_input="query2", observation="obs2", iteration=2),
            ],
        )
        result = guardrail.check(state, config)
        assert result.action != "inject_hint"

    def test_single_action_not_flagged(self):
        config = _make_config()
        guardrail = ProductionGuardrail(config)
        state = _make_state(
            iterations=1,
            action_history=[
                ActionRecord(action="search", action_input="q", observation="o", iteration=1),
            ],
        )
        result = guardrail.check(state, config)
        assert result.action != "inject_hint"


class TestLLMCallBudget:
    def test_within_budget(self):
        config = _make_config(agent_max_llm_calls=8)
        guardrail = ProductionGuardrail(config)
        state = _make_state(
            iterations=2,
            action_history=[ActionRecord(action="a", action_input="b", observation="c", iteration=i) for i in range(1, 4)],
        )
        result = guardrail.check(state, config)
        # 3 次动作 + 2 次迭代 = 5 < 8，应该没问题
        assert result.action not in ("force_output", "force_refuse")

    def test_exceeds_budget_with_answer(self):
        config = _make_config(agent_max_llm_calls=5, agent_max_iterations=10)
        guardrail = ProductionGuardrail(config)
        # 使用不同的动作以避免重复动作检测
        state = _make_state(
            iterations=3,
            max_iterations=10,
            current_answer="answer",
            action_history=[
                ActionRecord(action="search", action_input="q1", observation="o1", iteration=1),
                ActionRecord(action="search", action_input="q2", observation="o2", iteration=2),
                ActionRecord(action="generate", action_input="q3", observation="o3", iteration=3),
            ],
        )
        result = guardrail.check(state, config)
        # 3 次动作 + 3 次迭代 = 6 > 5
        assert result.action == "force_output"


class TestEvidenceTokenLimit:
    def test_within_token_budget(self):
        config = _make_config()
        guardrail = ProductionGuardrail(config)
        small_chunks = [
            Chunk(chunk_id=f"c{i}", content="短文本", chunk_type="paragraph", source_page=1)
            for i in range(3)
        ]
        state = _make_state(collected_evidence=small_chunks)
        result = guardrail.check(state, config)
        assert result.action != "inject_hint"

    def test_exceeds_token_budget(self):
        config = _make_config()
        guardrail = ProductionGuardrail(config)
        large_content = "这是一段很长的文本。" * 200  # 约 1200 字符 → 每块约 600 token
        big_chunks = [
            Chunk(chunk_id=f"c{i}", content=large_content, chunk_type="paragraph", source_page=1)
            for i in range(8)
        ]
        state = _make_state(collected_evidence=big_chunks)
        result = guardrail.check(state, config)
        assert result.action == "inject_hint"


class TestAllClear:
    def test_normal_state_continues(self):
        config = _make_config()
        guardrail = ProductionGuardrail(config)
        state = _make_state(
            iterations=1,
            elapsed_seconds=2.0,
            action_history=[
                ActionRecord(action="search", action_input="q", observation="o", iteration=1),
            ],
        )
        result = guardrail.check(state, config)
        assert result.action == "continue"
