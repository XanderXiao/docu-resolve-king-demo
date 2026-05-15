"""多粒度文档分块，支持父子关系映射。"""

from __future__ import annotations

import hashlib
import logging
import re
from pathlib import Path
from typing import Optional

from src.common.models import Chunk
from src.ingestion.extractor import ExtractedTable

logger = logging.getLogger(__name__)

# 条款模式：匹配行首的 "4.1"、"4.1.2"、"3" 等编号
CLAUSE_PATTERN = re.compile(r"^\s*(\d+(?:\.\d+)*)\s+", re.MULTILINE)

# 分块大小限制
DEFAULT_CHUNK_SIZE = 500
DEFAULT_CHUNK_OVERLAP = 100
DEFAULT_CLAUSE_CHUNK_SIZE = 800


class DocumentChunker:
    """将提取的文档内容拆分为多个分块。

    策略：
    - 条款分块：按条款编号拆分，最大 800 字符
    - 段落分块：滑动窗口，500 字符，重叠 100 字符
    - 表格分块：整个表格作为单个分块（不拆分）
    - 父子映射：子条款关联到父条款
    """

    def __init__(self, chunk_size: int = DEFAULT_CHUNK_SIZE,
                 chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
                 clause_chunk_size: int = DEFAULT_CLAUSE_CHUNK_SIZE):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.clause_chunk_size = clause_chunk_size

    def chunk(self, texts: list[str], tables: list[ExtractedTable],
              page_numbers: list[int] | None = None) -> list[Chunk]:
        """对所有文本和表格进行分块。

        texts: 每页的文本内容列表。
        tables: 提取的表格列表。
        page_numbers: 每个文本条目对应的页码。

        返回包含父子关系的分块列表。
        """
        if page_numbers is None:
            page_numbers = list(range(1, len(texts) + 1))

        chunks: list[Chunk] = []
        clause_chunks: list[Chunk] = []

        # 对文本页进行分块
        for i, text in enumerate(texts):
            page = page_numbers[i] if i < len(page_numbers) else i + 1
            page_chunks = self._chunk_text_page(text, page)
            chunks.extend(page_chunks)
            clause_chunks.extend(c for c in page_chunks if c.chunk_type == "clause")

        # 表格作为完整分块
        for tbl in tables:
            chunk_id = self._make_id(tbl.page, "table", tbl.table_index)
            chunks.append(Chunk(
                chunk_id=chunk_id,
                content=tbl.markdown,
                chunk_type="table",
                source_page=tbl.page,
                metadata={
                    "table_index": tbl.table_index,
                    "row_count": tbl.row_count,
                    "col_count": tbl.col_count,
                    "issues": tbl.issues,
                },
            ))

        # 构建条款的父子关系
        self._build_parent_child(clause_chunks)

        return chunks

    def _chunk_text_page(self, text: str, page: int) -> list[Chunk]:
        """将单页文本拆分为条款分块和段落分块。"""
        chunks: list[Chunk] = []

        # 检测条款边界
        clause_parts = self._split_by_clauses(text)

        if clause_parts:
            # 存在条款结构
            for clause_id, clause_text in clause_parts:
                level = clause_id.count(".") + 1
                if len(clause_text) <= self.clause_chunk_size:
                    chunk_id = self._make_id(page, "clause", len(chunks))
                    chunks.append(Chunk(
                        chunk_id=chunk_id,
                        content=clause_text.strip(),
                        chunk_type="clause",
                        source_page=page,
                        clause_id=clause_id,
                        clause_level=level,
                    ))
                else:
                    # 长条款：拆分为带重叠的子分块
                    sub_chunks = self._split_with_overlap(clause_text, self.clause_chunk_size)
                    for idx, sub_text in enumerate(sub_chunks):
                        chunk_id = self._make_id(page, "clause", len(chunks))
                        chunks.append(Chunk(
                            chunk_id=chunk_id,
                            content=sub_text.strip(),
                            chunk_type="clause",
                            source_page=page,
                            clause_id=clause_id,
                            clause_level=level,
                            metadata={"part": idx + 1},
                        ))
        else:
            # 无条款结构：使用带重叠的段落分块
            paragraphs = text.split("\n\n")
            buffer = ""
            for para in paragraphs:
                para = para.strip()
                if not para:
                    continue
                if len(buffer) + len(para) < self.chunk_size:
                    buffer += para + "\n\n"
                else:
                    if buffer.strip():
                        chunk_id = self._make_id(page, "paragraph", len(chunks))
                        chunks.append(Chunk(
                            chunk_id=chunk_id,
                            content=buffer.strip(),
                            chunk_type="paragraph",
                            source_page=page,
                        ))
                    buffer = para + "\n\n"
            if buffer.strip():
                chunk_id = self._make_id(page, "paragraph", len(chunks))
                chunks.append(Chunk(
                    chunk_id=chunk_id,
                    content=buffer.strip(),
                    chunk_type="paragraph",
                    source_page=page,
                ))

        return chunks

    @staticmethod
    def _split_by_clauses(text: str) -> list[tuple[str, str]]:
        """按条款编号标题拆分文本。

        返回 (clause_id, clause_text) 元组列表。
        """
        matches = list(CLAUSE_PATTERN.finditer(text))
        if not matches:
            return []

        parts: list[tuple[str, str]] = []
        for i, match in enumerate(matches):
            clause_id = match.group(1)
            start = match.start()
            end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
            clause_text = text[start:end].strip()
            parts.append((clause_id, clause_text))

        return parts

    def _split_with_overlap(self, text: str, chunk_size: int) -> list[str]:
        """将文本拆分为带重叠的分块。"""
        if len(text) <= chunk_size:
            return [text]

        chunks = []
        start = 0
        while start < len(text):
            end = start + chunk_size
            chunk = text[start:end]
            chunks.append(chunk)
            start = end - self.chunk_overlap
            if start >= len(text):
                break

        return chunks

    def _build_parent_child(self, clause_chunks: list[Chunk]) -> None:
        """构建条款分块之间的父子关系。

        条款 "4.1.2" 是 "4.1" 的子节点（如果两者均存在）。
        """
        # 构建映射：clause_id → chunk
        clause_map: dict[str, Chunk] = {}
        for c in clause_chunks:
            if c.clause_id and c.clause_id not in clause_map:
                clause_map[c.clause_id] = c

        for chunk in clause_chunks:
            if not chunk.clause_id:
                continue
            # 查找父节点："4.1.2" → 父节点为 "4.1"
            parts = chunk.clause_id.rsplit(".", 1)
            if len(parts) == 2:
                parent_id = parts[0]
                parent = clause_map.get(parent_id)
                if parent:
                    chunk.parent_id = parent.chunk_id
                    if chunk.chunk_id not in parent.children_ids:
                        parent.children_ids.append(chunk.chunk_id)

    @staticmethod
    def _make_id(page: int, ctype: str, index: int) -> str:
        return f"chunk_p{page}_{ctype}_{index}"
