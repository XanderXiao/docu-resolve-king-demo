"""多粒度文档分块测试。"""

import pytest

from src.common.models import Chunk
from src.ingestion.chunker import DocumentChunker
from src.ingestion.extractor import ExtractedTable


class TestClauseSplitting:
    """测试 _split_by_clauses 静态方法。"""

    def test_simple_clauses(self):
        text = "4.1 技术要求\n材料应满足标准要求。\n4.2 尺寸公差\n尺寸公差应符合GB/T 1804。"
        parts = DocumentChunker._split_by_clauses(text)
        assert len(parts) == 2
        assert parts[0][0] == "4.1"
        assert parts[1][0] == "4.2"
        assert "技术要求" in parts[0][1]
        assert "尺寸公差" in parts[1][1]

    def test_nested_clauses(self):
        text = "4.1 总则\n4.1.1 基本要求\n应符合规定。\n4.1.2 具体参数\n参数见表1。"
        parts = DocumentChunker._split_by_clauses(text)
        assert len(parts) == 3
        assert parts[0][0] == "4.1"
        assert parts[1][0] == "4.1.1"
        assert parts[2][0] == "4.1.2"

    def test_no_clause_structure(self):
        text = "这是一段普通文本，没有条款编号。"
        parts = DocumentChunker._split_by_clauses(text)
        assert parts == []

    def test_empty_text(self):
        parts = DocumentChunker._split_by_clauses("")
        assert parts == []

    def test_single_clause(self):
        text = "5 检验规则\n检验分为出厂检验和型式检验。"
        parts = DocumentChunker._split_by_clauses(text)
        assert len(parts) == 1
        assert parts[0][0] == "5"


class TestTextPageChunking:
    """测试 _chunk_text_page 方法。"""

    def test_clause_page_produces_clause_chunks(self):
        chunker = DocumentChunker()
        text = "4.1 技术要求\n材料强度应≥400MPa。\n4.2 检验规则\n按批次检验。"
        chunks = chunker._chunk_text_page(text, page=2)
        assert len(chunks) == 2
        assert all(c.chunk_type == "clause" for c in chunks)
        assert chunks[0].clause_id == "4.1"
        assert chunks[1].clause_id == "4.2"

    def test_paragraph_page_produces_paragraph_chunks(self):
        chunker = DocumentChunker(chunk_size=100, chunk_overlap=20)
        # 没有条款编号 → 段落模式
        text = "普通段落一内容。\n\n普通段落二内容。\n\n普通段落三。"
        chunks = chunker._chunk_text_page(text, page=1)
        assert len(chunks) >= 1
        assert all(c.chunk_type == "paragraph" for c in chunks)

    def test_long_clause_splits_with_overlap(self):
        chunker = DocumentChunker(clause_chunk_size=50, chunk_overlap=10)
        long_text = "4.1 " + "这是一段很长的内容。" * 20
        chunks = chunker._chunk_text_page(long_text, page=3)
        assert len(chunks) >= 2
        assert all(c.chunk_type == "clause" for c in chunks)
        assert all(c.clause_id == "4.1" for c in chunks)
        # 检查重叠元数据
        assert chunks[1].metadata.get("part") == 2


class TestTableChunking:
    """测试表格分块。"""

    def test_table_as_whole_chunk(self):
        chunker = DocumentChunker()
        table = ExtractedTable(
            rows=[["列A", "列B"], ["1", "2"]],
            markdown="| 列A | 列B |\n|---|---|\n| 1 | 2 |",
            page=3,
            table_index=0,
            row_count=2,
            col_count=2,
            issues=[],
        )
        chunks = chunker.chunk(texts=[], tables=[table], page_numbers=[])
        assert len(chunks) == 1
        assert chunks[0].chunk_type == "table"
        assert chunks[0].source_page == 3
        assert "| 列A |" in chunks[0].content


class TestParentChild:
    """测试父子关系构建。"""

    def test_subclause_links_to_parent(self):
        chunker = DocumentChunker()
        text = "4.1 总则\n基本要求。\n4.1.1 细则一\n具体要求A。\n4.1.2 细则二\n具体要求B。"
        # chunk() 会构建父子关系；_chunk_text_page() 不会
        chunks = chunker.chunk(texts=[text], tables=[], page_numbers=[2])
        clause_chunks = [c for c in chunks if c.chunk_type == "clause"]

        parent = next(c for c in clause_chunks if c.clause_id == "4.1")
        child1 = next(c for c in clause_chunks if c.clause_id == "4.1.1")
        child2 = next(c for c in clause_chunks if c.clause_id == "4.1.2")

        assert child1.parent_id == parent.chunk_id
        assert child2.parent_id == parent.chunk_id
        assert child1.chunk_id in parent.children_ids
        assert child2.chunk_id in parent.children_ids

    def test_top_level_has_no_parent(self):
        chunker = DocumentChunker()
        text = "5 检验规则\n出厂检验项目。"
        chunks = chunker._chunk_text_page(text, page=1)
        assert chunks[0].parent_id is None


class TestFullChunk:
    """chunk() 方法的集成测试。"""

    def test_combined_text_and_tables(self):
        chunker = DocumentChunker()
        texts = [
            "4.1 技术要求\n材料应符合标准。\n4.2 尺寸\n见表1。",
            "5 检验规则\n按批次执行。",
        ]
        tables = [
            ExtractedTable(
                rows=[["参数", "值"]],
                markdown="| 参数 | 值 |",
                page=1,
                table_index=0,
                row_count=1,
                col_count=2,
                issues=[],
            ),
        ]
        chunks = chunker.chunk(texts, tables, page_numbers=[1, 2])

        types = [c.chunk_type for c in chunks]
        assert "clause" in types
        assert "table" in types

        # 页码分配
        page1_chunks = [c for c in chunks if c.source_page == 1]
        page2_chunks = [c for c in chunks if c.source_page == 2]
        assert len(page1_chunks) >= 2  # 至少 2 个条款 + 1 个表格
        assert len(page2_chunks) >= 1
