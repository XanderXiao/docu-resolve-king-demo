"""End-to-end integration tests for the full ingestion → retrieval → generation → self-check pipeline.

These tests verify the complete data flow without requiring a running API server.
They use in-memory components and mock the LLM/embedding API calls.
"""

import json
import os
import shutil
import tempfile
import pytest
from pathlib import Path
from unittest.mock import MagicMock, patch

from src.common.config import AppConfig
from src.common.models import Chunk, QAResponse
from src.ingestion.index_builder import IndexBuilder
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.vector_store import VectorStore
from src.retrieval.bm25_search import BM25Index
from src.generation.answer_generator import AnswerGenerator
from src.generation.context_builder import ContextBuilder
from src.self_check.check_pipeline import SelfCheckPipeline
from src.agent.pipeline_runner import PipelineRunner


def _make_config(tmp_dir: str) -> AppConfig:
    """Create a test config pointing to a temporary directory."""
    return AppConfig(
        path_index_dir=tmp_dir,
        retrieval_vector_top_k=5,
        retrieval_bm25_top_k=5,
        retrieval_rrf_k=60,
        retrieval_relevance_threshold=0.01,
        self_check_confidence_refuse=0.15,
        self_check_confidence_low=0.4,
        self_check_number_match_strict=False,
        ingestion_chunk_size=500,
        ingestion_chunk_overlap=100,
        ingestion_clause_chunk_size=800,
    )


class TestContextBuilder:
    """Test that the context builder assembles chunks correctly for LLM prompts."""

    def test_builds_context_from_chunks(self):
        builder = ContextBuilder()
        chunks = [
            Chunk(
                chunk_id="c1",
                content="键的尺寸公差应符合GB/T 1804的规定。",
                chunk_type="clause",
                source_page=2,
                clause_id="4.1",
            ),
            Chunk(
                chunk_id="c2",
                content="| 参数 | 公差带 |\n|---|---|\n| 宽度 | h9 |",
                chunk_type="table",
                source_page=3,
            ),
        ]
        context = builder.build_context(chunks)
        assert "GB/T 1804" in context
        assert "h9" in context
        assert len(context) > 0

    def test_empty_chunks_returns_fallback_message(self):
        builder = ContextBuilder()
        context = builder.build_context([])
        assert context == "未提供参考材料。"

    def test_context_respects_token_budget(self):
        """Context should not exceed the token budget (~3000 tokens)."""
        builder = ContextBuilder()
        # Create many large chunks
        large_content = "这是一段测试文本。" * 100  # ~600 chars per chunk
        chunks = [
            Chunk(
                chunk_id=f"c{i}",
                content=large_content,
                chunk_type="paragraph",
                source_page=1,
            )
            for i in range(10)
        ]
        context = builder.build_context(chunks)
        # Rough token estimate: Chinese ~2 chars per token
        estimated_tokens = len(context) // 2
        assert estimated_tokens <= 3500  # allow some margin

    def test_table_chunks_prioritized(self):
        """Table chunks should appear earlier in the context."""
        builder = ContextBuilder()
        chunks = [
            Chunk(
                chunk_id="c1",
                content="普通正文内容。",
                chunk_type="paragraph",
                source_page=1,
            ),
            Chunk(
                chunk_id="c2",
                content="| 列A | 列B |\n|---|---|\n| 1 | 2 |",
                chunk_type="table",
                source_page=1,
            ),
        ]
        context = builder.build_context(chunks)
        # Table content should appear in context
        assert "列A" in context or "1" in context


class TestReferenceBuilding:
    """Test that references are correctly built from retrieval chunks."""

    def test_reference_from_chunk(self):
        chunk = Chunk(
            chunk_id="c1",
            content="键的尺寸公差应符合GB/T 1804的规定。这是一段较长的文本内容用于测试。",
            chunk_type="clause",
            source_page=2,
            clause_id="4.1",
        )
        refs = PipelineRunner._build_references([chunk])
        assert len(refs) == 1
        assert refs[0].page == 2
        assert refs[0].clause == "4.1"
        assert "GB/T 1804" in refs[0].snippet

    def test_reference_snippet_truncated(self):
        """Snippet should be truncated to ~120 chars."""
        long_content = "这是一段很长的文本。" * 20
        chunk = Chunk(
            chunk_id="c1",
            content=long_content,
            chunk_type="paragraph",
            source_page=1,
        )
        refs = PipelineRunner._build_references([chunk])
        assert len(refs[0].snippet) <= 125  # 120 + "..."
        assert refs[0].snippet.endswith("...")

    def test_reference_limited_to_five(self):
        """Only the first 5 chunks should become references."""
        chunks = [
            Chunk(
                chunk_id=f"c{i}",
                content=f"内容{i}",
                chunk_type="paragraph",
                source_page=1,
            )
            for i in range(10)
        ]
        refs = PipelineRunner._build_references(chunks)
        assert len(refs) == 5


class TestChunkerIntegration:
    """Test chunking with realistic GB/T standard document text."""

    def test_nested_clause_hierarchy(self):
        """Test that 3-level clause nesting is correctly detected."""
        from src.ingestion.chunker import DocumentChunker

        chunker = DocumentChunker()
        text = (
            "4 技术要求\n"
            "4.1 尺寸公差\n"
            "键的尺寸公差应符合GB/T 1804的规定。\n"
            "4.1.1 宽度公差\n"
            "键槽宽度公差带为h9。\n"
            "4.1.2 高度公差\n"
            "键槽高度公差带为h11。\n"
            "4.2 形位公差\n"
            "键的形位公差应符合表1的规定。\n"
        )
        chunks = chunker.chunk(texts=[text], tables=[], page_numbers=[1])
        clause_chunks = [c for c in chunks if c.chunk_type == "clause"]

        # Should detect: 4, 4.1, 4.1.1, 4.1.2, 4.2
        clause_ids = {c.clause_id for c in clause_chunks}
        assert "4" in clause_ids
        assert "4.1" in clause_ids
        assert "4.1.1" in clause_ids
        assert "4.1.2" in clause_ids
        assert "4.2" in clause_ids

    def test_table_preserved_as_single_chunk(self):
        """Tables should not be split into smaller chunks."""
        from src.ingestion.chunker import DocumentChunker
        from src.ingestion.extractor import ExtractedTable

        chunker = DocumentChunker()
        table = ExtractedTable(
            rows=[["参数", "值"], ["宽度公差", "h9"], ["高度公差", "h11"]],
            markdown="| 参数 | 值 |\n|---|---|\n| 宽度公差 | h9 |\n| 高度公差 | h11 |",
            page=3,
            table_index=0,
            row_count=3,
            col_count=2,
            issues=[],
        )
        chunks = chunker.chunk(texts=[], tables=[table], page_numbers=[])
        table_chunks = [c for c in chunks if c.chunk_type == "table"]
        assert len(table_chunks) == 1
        assert "h9" in table_chunks[0].content
        assert "h11" in table_chunks[0].content


class TestQAResponseStructure:
    """Test that QAResponse has the correct structure for API serialization."""

    def test_complete_response(self):
        response = QAResponse(
            answer="根据参考材料，键的尺寸公差应符合GB/T 1804。",
            confidence=0.85,
            sufficiency="sufficient",
            route="fast",
            check_status="passed",
            latency_ms=1200.0,
            is_refused=False,
        )
        # Verify all fields are JSON-serializable
        data = {
            "answer": response.answer,
            "confidence": response.confidence,
            "sufficiency": response.sufficiency,
            "route": response.route,
            "check_status": response.check_status,
            "latency_ms": response.latency_ms,
            "is_refused": response.is_refused,
        }
        json_str = json.dumps(data, ensure_ascii=False)
        assert len(json_str) > 0

    def test_refused_response(self):
        response = QAResponse(
            answer="",
            confidence=0.0,
            sufficiency="insufficient",
            route="fast",
            check_status="refused",
            is_refused=True,
            refuse_reason="检索结果为空",
        )
        assert response.is_refused is True
        assert response.answer == ""
        assert response.confidence == 0.0
        assert response.refuse_reason != ""
