"""答案生成：使用 LLM 结合检索到的文档片段生成回答。"""

from __future__ import annotations

import json
import logging
import re
import time

from src.common.config import AppConfig
from src.common.llm_client import LLMClient
from src.common.models import Chunk, GeneratedAnswer, LLMCallInput, LLMCallOutput, Reference
from src.generation.context_builder import ContextBuilder
from src.generation.prompt_templates import ANSWER_GENERATION_PROMPT

logger = logging.getLogger(__name__)


class AnswerGenerator:
    """根据检索到的文档上下文调用 LLM 生成答案。

    Input:
        query: str — 用户问题
        chunks: list[Chunk] — 检索到的文档片段

    Output:
        GeneratedAnswer — 答案文本、引用、充分度、置信度、思考过程
    """

    def __init__(self, config: AppConfig, llm_client: LLMClient | None = None) -> None:
        self.config = config
        self.llm = llm_client or LLMClient(config)
        self.context_builder = ContextBuilder()

    def generate(self, query: str, chunks: list[Chunk]) -> GeneratedAnswer:
        """为给定问题生成答案。

        Input:
            query: str — 用户问题
            chunks: list[Chunk] — 检索到的文档片段

        Output:
            GeneratedAnswer — 答案、引用、充分度、置信度、思考过程
        """
        gen_start = time.time()

        context = self.context_builder.build_context(chunks)
        prompt = ANSWER_GENERATION_PROMPT.format(context=context, query=query)

        logger.info(
            "answer_generate_start",
            query=query[:80],
            chunk_count=len(chunks),
            context_len=len(context),
            prompt_len=len(prompt),
        )

        input_data = LLMCallInput(
            operation="answer_generate",
            model=self.config.llm_model,
            messages=[{"role": "user", "content": prompt}],
            temperature=self.config.llm_temperature,
            max_tokens=2000,
            timeout=self.config.llm_timeout,
        )

        output = self.llm.call(input_data)

        if not output.success:
            logger.error("答案生成 LLM 调用失败: %s", output.error)
            return GeneratedAnswer(
                answer="抱歉，生成回答时发生错误，请稍后重试。",
                references=[],
                sufficiency="insufficient",
                confidence=0.0,
                thinking="",
            )

        result = self._parse_llm_response(output.content)
        elapsed_ms = round((time.time() - gen_start) * 1000, 1)

        logger.info(
            "answer_generate_done",
            sufficiency=result.sufficiency,
            confidence=round(result.confidence, 3),
            answer_len=len(result.answer),
            ref_count=len(result.references),
            total_ms=elapsed_ms,
            llm_ms=output.latency_ms,
            prompt_tokens=output.prompt_tokens,
            completion_tokens=output.completion_tokens,
        )

        return result

    def _parse_llm_response(self, raw_text: str) -> GeneratedAnswer:
        """将 LLM 的 JSON 响应解析为 GeneratedAnswer。

        Input:
            raw_text: str — LLM 原始响应文本

        Output:
            GeneratedAnswer — 解析后的答案对象
        """
        json_str = self._extract_json(raw_text)

        try:
            data = json.loads(json_str)
        except json.JSONDecodeError:
            logger.warning("无法将 LLM 响应解析为 JSON: %s", raw_text[:200])
            return GeneratedAnswer(
                answer=raw_text.strip(),
                references=[],
                sufficiency="insufficient",
                confidence=0.1,
                thinking="",
            )

        references: list[Reference] = []
        for ref_item in data.get("references", []):
            references.append(
                Reference(
                    page=ref_item.get("page", 0),
                    clause=ref_item.get("clause", ""),
                    snippet=ref_item.get("snippet", ""),
                )
            )

        return GeneratedAnswer(
            answer=data.get("answer", ""),
            references=references,
            sufficiency=data.get("sufficiency", "insufficient"),
            confidence=float(data.get("confidence", 0.0)),
            thinking=data.get("thinking", ""),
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
