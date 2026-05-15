"""快速路径流水线执行器：检索 -> 生成 -> 自检。"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from src.common.config import AppConfig
from src.common.logging import get_logger
from src.common.models import Chunk, FinalCheckResult, GeneratedAnswer, QAResponse, Reference

logger = get_logger("pipeline_runner")


class PipelineRunner:
    """执行固定的快速路径流水线：检索、生成、自检。

    Input (run method):
        query: str — 用户查询

    Output:
        QAResponse — 完整 QA 响应，含答案、引用、置信度、耗时详情
    """

    def __init__(
        self,
        config: AppConfig,
        hybrid_retriever: Any,
        answer_generator: Any,
        self_check_pipeline: Any,
    ) -> None:
        self.config = config
        self.hybrid_retriever = hybrid_retriever
        self.answer_generator = answer_generator
        self.self_check_pipeline = self_check_pipeline

    def run(self, query: str) -> QAResponse:
        """运行完整的快速路径流水线。

        Pipeline Steps:
            1. Retrieval: 混合检索相关文档片段
                Input: query (str)
                Output: chunks (list[Chunk])

            2. Generate: 基于检索结果生成答案
                Input: query (str), chunks (list[Chunk])
                Output: GeneratedAnswer (answer, references, sufficiency, confidence)

            3. Self-Check: 验证答案质量
                Input: GeneratedAnswer, chunks (list[Chunk])
                Output: FinalCheckResult (status, confidence, reason)
        """
        total_start = time.time()
        logger.info("pipeline_start", query=query[:80])

        # ── Step 1: Retrieval ─────────────────────────────────────────
        step1_start = time.time()
        logger.info(
            "pipeline_step1_retrieve_start",
            query=query[:80],
        )

        chunks = self.hybrid_retriever.retrieve(query)
        step1_ms = round((time.time() - step1_start) * 1000, 1)

        # Log step 1 output summary
        chunk_preview = [
            f"[{c.chunk_type} p{c.source_page} score={c.relevance_score:.3f}]"
            for c in chunks[:5]
        ]
        logger.info(
            "pipeline_step1_retrieve_done",
            chunk_count=len(chunks),
            ms=step1_ms,
            preview=chunk_preview,
        )

        # Fallback: when retrieval is empty or all scores below threshold,
        # inject document metadata chunks so the LLM can still answer meta questions.
        threshold = self.config.retrieval_relevance_threshold
        has_signal = chunks and any(c.relevance_score >= threshold for c in chunks)
        if not has_signal:
            meta_chunks = self._load_metadata_fallback()
            if meta_chunks:
                logger.info(
                    "pipeline_metadata_fallback",
                    query=query[:80],
                    fallback_count=len(meta_chunks),
                )
                chunks = meta_chunks

        # ── Step 2: Generate Answer ───────────────────────────────────
        step2_start = time.time()
        logger.info(
            "pipeline_step2_generate_start",
            chunk_count=len(chunks),
            total_content_len=sum(len(c.content) for c in chunks),
        )

        generated: GeneratedAnswer = self.answer_generator.generate(query, chunks)
        step2_ms = round((time.time() - step2_start) * 1000, 1)

        logger.info(
            "pipeline_step2_generate_done",
            sufficiency=generated.sufficiency,
            confidence=round(generated.confidence, 3),
            answer_len=len(generated.answer),
            ref_count=len(generated.references),
            ms=step2_ms,
        )

        # ── Step 3: Self-Check ────────────────────────────────────────
        step3_start = time.time()
        logger.info(
            "pipeline_step3_check_start",
            answer_len=len(generated.answer),
            chunk_count=len(chunks),
        )

        check_result: FinalCheckResult = self.self_check_pipeline.check(generated, chunks)
        step3_ms = round((time.time() - step3_start) * 1000, 1)

        logger.info(
            "pipeline_step3_check_done",
            status=check_result.status,
            confidence=round(check_result.confidence, 3),
            reason=check_result.reason[:200],
            ms=step3_ms,
        )

        total_ms = round((time.time() - total_start) * 1000, 1)

        # Build references from chunks
        references = self._build_references(chunks)

        # Handle refusal status
        is_refused = check_result.status == "refused"

        # Also detect LLM-generated refusal by checking answer content
        if not is_refused and generated.sufficiency == "insufficient":
            answer_lower = generated.answer.lower()
            refusal_keywords = ["无法回答", "无法直接回答", "没有找到", "未提及", "未找到",
                                "未包含", "不能回答", "不能直接回答",
                                "无法直接得出", "无法得出", "无法确定", "没有明确"]
            if any(kw in answer_lower for kw in refusal_keywords):
                is_refused = True

        refuse_reason = (
            check_result.reason if check_result.status == "refused"
            else "参考材料不足以回答此问题" if is_refused
            else ""
        )

        logger.info(
            "pipeline_done",
            query=query[:80],
            route="fast",
            is_refused=is_refused,
            answer_len=len(generated.answer) if not is_refused else 0,
            step1_retrieve_ms=step1_ms,
            step2_generate_ms=step2_ms,
            step3_check_ms=step3_ms,
            total_ms=total_ms,
        )

        return QAResponse(
            answer=generated.answer if not is_refused else "",
            references=references,
            confidence=generated.confidence if not is_refused else 0.0,
            sufficiency=generated.sufficiency,
            route="fast",
            check_status=check_result.status,
            trace={
                "retrieve_ms": step1_ms,
                "generate_ms": step2_ms,
                "check_ms": step3_ms,
                "chunk_count": len(chunks),
                "self_check_reason": check_result.reason,
            },
            latency_ms=total_ms,
            is_refused=is_refused,
            refuse_reason=refuse_reason,
        )

    @staticmethod
    def _build_references(chunks: list) -> list[Reference]:
        """将检索到的 chunk 转换为 Reference 对象。

        Input:
            chunks: list[Chunk] — 检索结果

        Output:
            list[Reference] — 最多前 5 条引用
        """
        refs: list[Reference] = []
        for chunk in chunks[:5]:
            snippet = chunk.content[:120] + "..." if len(chunk.content) > 120 else chunk.content
            refs.append(
                Reference(
                    page=chunk.source_page,
                    clause=chunk.clause_id or "",
                    snippet=snippet,
                )
            )
        return refs

    def _load_metadata_fallback(self) -> list[Chunk]:
        """从 metadata.json 加载文档元数据作为检索回退。

        Output:
            list[Chunk] — 元数据回退分块（空列表表示无回退数据）
        """
        meta_path = Path(self.config.path_index_dir) / "metadata.json"
        if not meta_path.exists():
            return []

        try:
            with open(meta_path) as f:
                meta = json.load(f)
        except (json.JSONDecodeError, OSError) as e:
            logger.warning("metadata_fallback_read_error", error=str(e))
            return []

        pdf_path = meta.get("pdf_path", "")
        title = Path(pdf_path).stem if pdf_path else "未知文档"
        total_pages = meta.get("total_pages", 0)
        is_scanned = meta.get("is_scanned", False)

        overview_parts = [f"文档标题: {title}"]
        if total_pages:
            overview_parts.append(f"页数: {total_pages}")
        if is_scanned:
            overview_parts.append("类型: 扫描版")

        preview_texts = []
        for c in meta.get("chunks", []):
            if c.get("source_page", 0) <= 2:
                preview = c.get("content_preview", "")
                if preview:
                    preview_texts.append(preview[:300])
            if len(preview_texts) >= 3:
                break

        content = "\n".join(overview_parts)
        if preview_texts:
            content += "\n\n文档内容摘要:\n" + "\n".join(preview_texts)

        return [
            Chunk(
                chunk_id="metadata_fallback",
                content=content,
                chunk_type="metadata",
                source_page=1,
                relevance_score=0.2,
            ),
        ]
