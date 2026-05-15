"""回溯策略：决定如何从检索或推理失败中恢复。"""

from __future__ import annotations

import json
import re
from typing import Any

from openai import OpenAI

from src.common.config import AppConfig
from src.common.logging import get_logger
from src.common.models import AgentState

logger = get_logger("backtrack")

BACKTRACK_PROMPT = """你是一个推理助手。当前检索/推理策略失败了，需要决定下一步回溯策略。

## 失败原因
{failure_reason}

## 已尝试的策略
{visited_strategies}

## 已收集的证据摘要
{evidence_summary}

## 可选回溯策略

1. switch_retrieval: 切换到不同的检索方法（如从 vector 切换到 bm25，或反之）
2. expand_query: 扩展查询词，增加同义词或相关术语
3. decompose: 将复杂问题分解为多个子问题，分别检索
4. refuse: 确实无法回答，建议拒绝回答

请根据以上信息，选择最合适的回溯策略。

以JSON格式回复:
{{
  "strategy": "switch_retrieval|expand_query|decompose|refuse",
  "reason": "选择该策略的理由",
  "action_hint": "具体建议（如 'use bm25_search with query X'）"
}}
"""


class BacktrackStrategy:
    """当代理陷入僵局时，决定回溯方式。"""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self._llm_client = OpenAI(
            api_key=config.llm_api_key or "dummy",
            base_url=config.llm_base_url,
            timeout=config.llm_timeout,
        )

    def decide(self, state: AgentState, config: AppConfig) -> dict[str, Any]:
        """调用 LLM 决定下一步回溯策略。

        返回包含 strategy、reason、action_hint 键的字典。
        在 state 元数据中最多跟踪 2 次回溯。
        """
        # 从 state 元数据中检查回溯次数
        backtrack_count = getattr(state, "_backtrack_count", 0)
        if backtrack_count >= 2:
            logger.warning("backtrack_limit_reached", count=backtrack_count)
            return {"strategy": "refuse", "reason": "已达到回溯次数上限 (2)", "action_hint": ""}

        # 从动作历史构建已访问策略列表
        visited = []
        for record in state.action_history:
            visited.append(f"{record.action}({record.action_input})")

        # 根据最后一次动作确定失败原因
        failure_reason = "未知失败"
        if state.action_history:
            last = state.action_history[-1]
            failure_reason = f"上一次动作 '{last.action}' 返回的结果不符合要求"
            if isinstance(last.observation, dict):
                if last.observation.get("error"):
                    failure_reason = f"工具错误: {last.observation['error']}"
                elif last.observation.get("status") == "refused":
                    failure_reason = f"自检拒绝: {last.observation.get('reason', '')}"

        # 构建证据摘要
        evidence_lines = []
        for i, chunk in enumerate(state.collected_evidence[:5]):
            preview = chunk.content[:100]
            evidence_lines.append(f"[{i+1}] (p{chunk.source_page}) {preview}")
        evidence_summary = "\n".join(evidence_lines) if evidence_lines else "(无证据)"

        prompt = BACKTRACK_PROMPT.format(
            failure_reason=failure_reason,
            visited_strategies="\n".join(visited) if visited else "(无)",
            evidence_summary=evidence_summary,
        )

        try:
            response = self._llm_client.chat.completions.create(
                model=config.llm_model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.2,
                max_tokens=300,
            )
            content = response.choices[0].message.content.strip()
            result = self._parse_response(content)

            # 增加回溯计数
            state._backtrack_count = backtrack_count + 1  # type: ignore[attr-defined]

            logger.info(
                "backtrack_decision",
                strategy=result.get("strategy"),
                count=state._backtrack_count,  # type: ignore[attr-defined]
            )
            return result

        except Exception as e:
            logger.error("backtrack_llm_error", error=str(e))
            return {"strategy": "refuse", "reason": f"回溯 LLM 错误: {e}", "action_hint": ""}

    @staticmethod
    def _parse_response(response: str) -> dict[str, Any]:
        """解析 LLM 返回的 JSON，附带降级处理。"""
        try:
            parsed = json.loads(response)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass

        # Markdown 代码块降级处理
        json_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", response, re.DOTALL)
        if json_match:
            try:
                return json.loads(json_match.group(1))
            except json.JSONDecodeError:
                pass

        # 按字段正则匹配的降级处理
        strategy_match = re.search(r'"strategy"\s*:\s*"([^"]*)"', response)
        reason_match = re.search(r'"reason"\s*:\s*"([^"]*)"', response)
        hint_match = re.search(r'"action_hint"\s*:\s*"([^"]*)"', response)

        return {
            "strategy": strategy_match.group(1) if strategy_match else "refuse",
            "reason": reason_match.group(1) if reason_match else "解析响应失败",
            "action_hint": hint_match.group(1) if hint_match else "",
        }
