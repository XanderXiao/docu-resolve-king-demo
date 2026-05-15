"""生产环境护栏：为 ReAct 代理循环提供安全检查。"""

from __future__ import annotations

from src.common.config import AppConfig
from src.common.logging import get_logger
from src.common.models import AgentState, GuardrailAction, estimate_tokens

logger = get_logger("guardrail")


class ProductionGuardrail:
    """ReAct 代理循环的安全护栏。

    检查迭代次数限制、超时、重复行动、LLM 调用预算
    以及证据 token 限制。返回 GuardrailAction 指示代理
    下一步应采取的行动。
    """

    def __init__(self, config: AppConfig) -> None:
        self.config = config

    def check(self, state: AgentState, config: AppConfig) -> GuardrailAction:
        """评估护栏条件并返回相应的行动。"""

        # 检查迭代次数限制
        if state.iterations >= state.max_iterations:
            if state.current_answer:
                logger.info("护栏强制输出", iterations=state.iterations)
                return GuardrailAction(
                    action="force_output",
                    reason=f"已达到迭代次数限制（{state.max_iterations}），但已有答案",
                )
            else:
                logger.info("护栏强制拒绝", iterations=state.iterations)
                return GuardrailAction(
                    action="force_refuse",
                    reason=f"已达到迭代次数限制（{state.max_iterations}）且无答案",
                )

        # 检查全局超时
        if state.elapsed_seconds > config.agent_global_timeout:
            logger.info("护栏超时", elapsed=round(state.elapsed_seconds, 1))
            return GuardrailAction(
                action="fallback_to_pipeline",
                reason=f"已超过全局超时时间（{config.agent_global_timeout}秒）",
            )

        # 检查重复行动（最近两次相同）
        if self._has_repeated_action(state):
            logger.info("护栏检测到重复行动")
            return GuardrailAction(
                action="inject_hint",
                reason="最近两次行动相同",
                hint="已尝试过该策略，请考虑换一种方法或使用不同的搜索方式。",
            )

        # 检查 LLM 总调用次数
        total_calls = len(state.action_history) + state.iterations
        max_calls = getattr(config, "agent_max_llm_calls", 8)
        if total_calls > max_calls:
            if state.current_answer:
                logger.info("护栏 LLM 调用超限", calls=total_calls)
                return GuardrailAction(
                    action="force_output",
                    reason=f"LLM 调用预算（{max_calls}）已超出，输出当前答案",
                )
            else:
                return GuardrailAction(
                    action="force_refuse",
                    reason=f"LLM 调用预算（{max_calls}）已超出且无答案",
                )

        # 检查证据 token 预算
        evidence_tokens = self._estimate_evidence_tokens(state)
        if evidence_tokens > 4000:
            logger.info("护栏证据 token 溢出", tokens=evidence_tokens)
            return GuardrailAction(
                action="inject_hint",
                reason=f"证据 token 数（{evidence_tokens}）超过 4000 预算",
                hint="证据池过大，请精简证据并聚焦于最相关的分块。",
            )

        # 所有检查通过
        return GuardrailAction(action="continue")

    @staticmethod
    def _has_repeated_action(state: AgentState) -> bool:
        """检查最近两次行动是否相同。"""
        if len(state.action_history) < 2:
            return False

        last = state.action_history[-1]
        prev = state.action_history[-2]

        return last.action == prev.action and last.action_input == prev.action_input

    @staticmethod
    def _estimate_evidence_tokens(state: AgentState) -> int:
        """估算所有已收集证据分块的总 token 数。"""
        total = 0
        for chunk in state.collected_evidence:
            total += estimate_tokens(chunk.content)
        return total
