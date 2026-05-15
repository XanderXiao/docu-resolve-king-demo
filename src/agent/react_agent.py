"""ReAct 代理：基于 思考 -> 行动 -> 观察 的核心推理循环。"""

from __future__ import annotations

import json
import re
import time
from typing import Any

from src.common.config import AppConfig
from src.common.llm_client import LLMClient
from src.common.logging import get_logger
from src.common.models import ActionRecord, AgentState, LLMCallInput

logger = get_logger("react_agent")

SYSTEM_PROMPT = """你是一个技术文档问答助手，基于中国国家标准（GB/T）文件进行回答。

## 可用工具

{tool_descriptions}

## 推理规则

1. 你必须按照以下格式进行推理：
   - Thought: 你的思考过程，分析当前状态和下一步策略
   - Action: 要调用的工具名称
   - Action Input: 工具的输入参数（JSON格式）

2. 每次只能调用一个工具。观察结果后，继续下一步推理。

3. 检索策略：
   - 默认使用 hybrid_search 进行综合检索
   - 如果 hybrid_search 结果不理想，尝试 bm25_search（精确匹配标准号、条款号）
   - 如果查询模糊抽象，尝试 hyde_search

4. 收集到足够证据后，调用 generate 生成答案，然后调用 self_check 验证答案。

5. 如果 self_check 返回 "refused"，分析原因：
   - 证据不足：重新检索，尝试不同的搜索策略
   - 数字不匹配：核对原文中的具体数值
   - 无法回答：调用 refuse 拒绝回答

6. 无法回答时，使用 action="refuse"，action_input={{"reason": "拒绝原因"}}。

## 输出格式

每次回复必须是一个JSON对象：
{{
  "thought": "你的思考过程",
  "action": "工具名称或refuse",
  "action_input": {{ "参数名": "参数值" }}
}}
"""


class ReActAgent:
    """核心 ReAct 推理循环，用于深度路径。

    Input (run method):
        query: str — 用户查询
        state: AgentState | None — 初始状态（可选）

    Output:
        AgentState — 包含答案、行动历史、迭代次数等完整状态
    """

    def __init__(self, config: AppConfig, tool_registry: Any, llm_client: LLMClient | None = None) -> None:
        self.config = config
        self.tool_registry = tool_registry
        self.total_llm_calls = 0

        self.llm = llm_client or LLMClient(config)

        self._system_prompt = SYSTEM_PROMPT.format(
            tool_descriptions=tool_registry.format_tool_descriptions()
        )

    def run(self, query: str, state: AgentState | None = None) -> AgentState:
        """执行 ReAct 推理循环并返回最终状态。

        Input:
            query: str — 用户查询
            state: AgentState | None — 初始状态

        Output:
            AgentState — 最终代理状态
        """
        if state is None:
            state = AgentState(query=query, max_iterations=self.config.agent_max_iterations)

        start = time.time()
        logger.info("react_agent_start", query=query[:80], max_iterations=state.max_iterations)

        while state.iterations < state.max_iterations:
            state.iterations += 1
            state.elapsed_seconds = time.time() - start

            if state.elapsed_seconds > self.config.agent_global_timeout:
                logger.warning("react_agent_timeout", iterations=state.iterations, elapsed=state.elapsed_seconds)
                state.forced_termination = True
                break

            evidence_summary = self._format_evidence(state)
            history_text = self._format_history(state)

            user_prompt = (
                f"用户查询: {query}\n\n"
                f"已收集证据:\n{evidence_summary}\n\n"
                f"行动历史:\n{history_text}\n\n"
                f"当前迭代: {state.iterations}/{state.max_iterations}\n"
                "请给出下一步推理（JSON格式）。"
            )

            input_data = LLMCallInput(
                operation=f"react_agent_iter_{state.iterations}",
                model=self.config.llm_model,
                messages=[
                    {"role": "system", "content": self._system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=self.config.llm_temperature,
                max_tokens=800,
                timeout=self.config.llm_timeout,
            )

            self.total_llm_calls += 1
            output = self.llm.call(input_data)

            if not output.success:
                logger.error("react_agent_llm_error", iteration=state.iterations, error=output.error)
                state.forced_termination = True
                break

            llm_content = output.content.strip()

            logger.info(
                "react_agent_step_done",
                iteration=state.iterations,
                latency_ms=output.latency_ms,
                prompt_tokens=output.prompt_tokens,
                completion_tokens=output.completion_tokens,
                total_llm_calls=self.total_llm_calls,
                response_preview=llm_content[:300],
            )

            parsed = self._parse_response(llm_content)
            thought = parsed.get("thought", "")
            action = parsed.get("action", "")
            action_input = parsed.get("action_input", {})

            if thought:
                state.thought_history.append(thought)

            logger.info(
                "react_agent_action",
                iteration=state.iterations,
                action=action,
                thought=thought[:100] if thought else "",
            )

            if action == "refuse":
                reason = action_input.get("reason", "无法回答") if isinstance(action_input, dict) else str(action_input)
                state.action_history.append(
                    ActionRecord(action="refuse", action_input=action_input, observation=reason, iteration=state.iterations)
                )
                break

            observation = self._execute_tool(action, action_input, state)
            state.action_history.append(
                ActionRecord(action=action, action_input=action_input, observation=observation, iteration=state.iterations)
            )

            if action == "generate":
                if isinstance(observation, dict) and observation.get("answer"):
                    state.current_answer = observation["answer"]

            if action == "self_check":
                if isinstance(observation, dict):
                    status = observation.get("status", "")
                    if status in ("passed", "low_confidence"):
                        break

        state.elapsed_seconds = time.time() - start
        logger.info(
            "react_agent_done",
            query=query[:80],
            iterations=state.iterations,
            total_llm_calls=self.total_llm_calls,
            elapsed_seconds=round(state.elapsed_seconds, 1),
            has_answer=bool(state.current_answer),
        )
        return state

    def _parse_response(self, response: str) -> dict:
        """解析 LLM 的 JSON 响应，使用正则表达式作为后备方案。

        Input:
            response: str — LLM 原始响应

        Output:
            dict — 包含 thought, action, action_input 的字典
        """
        try:
            parsed = json.loads(response)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass

        json_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", response, re.DOTALL)
        if json_match:
            try:
                return json.loads(json_match.group(1))
            except json.JSONDecodeError:
                pass

        thought_match = re.search(r'"thought"\s*:\s*"([^"]*)"', response)
        action_match = re.search(r'"action"\s*:\s*"([^"]*)"', response)
        input_match = re.search(r'"action_input"\s*:\s*(\{[^}]*\})', response)

        result: dict[str, Any] = {}
        result["thought"] = thought_match.group(1) if thought_match else ""
        result["action"] = action_match.group(1) if action_match else ""
        if input_match:
            try:
                result["action_input"] = json.loads(input_match.group(1))
            except json.JSONDecodeError:
                result["action_input"] = {}
        else:
            result["action_input"] = {}

        return result

    def _execute_tool(self, action: str, action_input: Any, state: AgentState) -> Any:
        """通过工具注册中心分发工具执行请求。

        Input:
            action: str — 工具名称
            action_input: Any — 工具参数
            state: AgentState — 当前代理状态

        Output:
            Any — 工具执行结果
        """
        if not isinstance(action_input, dict):
            action_input = {}

        kwargs = dict(action_input)
        return self.tool_registry.execute(action, **kwargs)

    def _format_evidence(self, state: AgentState) -> str:
        """汇总已收集的证据，用于 LLM prompt."""
        if not state.collected_evidence:
            return "（尚未收集到证据）"

        lines: list[str] = []
        for i, chunk in enumerate(state.collected_evidence[:8]):
            preview = chunk.content[:150] + "..." if len(chunk.content) > 150 else chunk.content
            lines.append(f"[证据 {i+1}]（第 {chunk.source_page} 页，{chunk.chunk_type}）{preview}")

        if len(state.collected_evidence) > 8:
            lines.append(f"…以及另外 {len(state.collected_evidence) - 8} 个分块")

        return "\n".join(lines)

    def _format_history(self, state: AgentState) -> str:
        """格式化行动历史，用于 LLM prompt。"""
        if not state.action_history:
            return "（尚未执行任何行动）"

        lines: list[str] = []
        for record in state.action_history:
            obs_preview = str(record.observation)[:100]
            lines.append(
                f"步骤 {record.iteration}: {record.action}({record.action_input}) -> {obs_preview}"
            )
        return "\n".join(lines)
