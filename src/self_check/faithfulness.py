"""事实一致性校验器，使用 LLM 验证回答是否基于来源文本。"""

from __future__ import annotations

import json
import logging
import re
import time

from src.common.config import AppConfig
from src.common.llm_client import LLMClient
from src.common.models import Chunk, FaithfulnessResult, LLMCallInput
from src.generation.prompt_templates import FAITHFULNESS_PROMPT

logger = logging.getLogger(__name__)


class FaithfulnessChecker:
    """使用 LLM 检查回答是否基于来源文本块。

    Input:
        answer: str — 待检查的答案
        source_chunks: list[Chunk] — 来源文档片段

    Output:
        FaithfulnessResult — 是否忠实、无依据陈述列表、置信度
    """

    def __init__(self, config: AppConfig, llm_client: LLMClient | None = None) -> None:
        self.config = config
        self.llm = llm_client or LLMClient(config)

    def check(self, answer: str, source_chunks: list[Chunk]) -> FaithfulnessResult:
        """检查回答是否与来源文本块保持一致。

        Input:
            answer: str — 待检查的答案
            source_chunks: list[Chunk] — 来源文档片段

        Output:
            FaithfulnessResult — 忠实度检查结果
        """
        check_start = time.time()

        if not source_chunks:
            logger.info("faithfulness_check_skipped", reason="no_source_chunks")
            return FaithfulnessResult(
                faithful=False,
                ungrounded_statements=["无来源材料可供核查"],
                confidence=0.0,
            )

        source_text = "\n\n---\n\n".join(chunk.content for chunk in source_chunks)
        prompt = FAITHFULNESS_PROMPT.format(source_text=source_text, answer=answer)

        logger.info(
            "faithfulness_check_start",
            answer_len=len(answer),
            source_len=len(source_text),
            chunk_count=len(source_chunks),
            prompt_len=len(prompt),
        )

        input_data = LLMCallInput(
            operation="faithfulness_check",
            model=self.config.llm_model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=1000,
            timeout=self.config.llm_timeout,
        )

        output = self.llm.call(input_data)

        if not output.success:
            logger.error("事实核查 LLM 调用失败: %s", output.error)
            return FaithfulnessResult(
                faithful=False,
                ungrounded_statements=["事实核查时发生错误"],
                confidence=0.0,
            )

        result = self._parse_response(output.content)
        elapsed_ms = round((time.time() - check_start) * 1000, 1)

        logger.info(
            "faithfulness_check_done",
            faithful=result.faithful,
            confidence=round(result.confidence, 3),
            ungrounded_count=len(result.ungrounded_statements),
            total_ms=elapsed_ms,
            llm_ms=output.latency_ms,
            prompt_tokens=output.prompt_tokens,
            completion_tokens=output.completion_tokens,
        )

        return result

    @staticmethod
    def _parse_response(raw_text: str) -> FaithfulnessResult:
        """将 LLM 的 JSON 响应解析为 FaithfulnessResult.

        Input:
            raw_text: str — LLM 原始响应

        Output:
            FaithfulnessResult — 解析后的事实核查结果
        """
        json_str = FaithfulnessChecker._extract_json(raw_text)

        try:
            data = json.loads(json_str)
        except json.JSONDecodeError:
            logger.warning("解析事实核查响应失败: %s", raw_text[:200])
            return FaithfulnessResult(
                faithful=False,
                ungrounded_statements=["无法解析核查结果"],
                confidence=0.0,
            )

        return FaithfulnessResult(
            faithful=bool(data.get("faithful", False)),
            ungrounded_statements=data.get("ungrounded_statements", []),
            confidence=float(data.get("confidence", 0.0)),
        )

    @staticmethod
    def _extract_json(text: str) -> str:
        """从 LLM 响应文本中提取 JSON 对象。"""
        code_block_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
        if code_block_match:
            return code_block_match.group(1)

        json_match = re.search(r"\{.*\}", text, re.DOTALL)
        if json_match:
            return json_match.group(0)

        return text
