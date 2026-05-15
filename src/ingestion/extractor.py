"""从 PDF 文档中提取文本和表格。"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from src.common.models import PDFTypeInfo

logger = logging.getLogger(__name__)

try:
    import fitz
    HAS_FITZ = True
except ImportError:
    HAS_FITZ = False

try:
    import pdfplumber
    HAS_PDFPLUMBER = True
except ImportError:
    HAS_PDFPLUMBER = False


@dataclass
class ExtractedText:
    """从 PDF 页面中提取的文本片段。"""
    content: str
    page: int
    text_type: str = "body"  # body（正文）、header（页眉）、footer（页脚）


@dataclass
class ExtractedTable:
    """从 PDF 页面中提取的表格。"""
    rows: list[list[str]]
    page: int
    table_index: int = 0
    row_count: int = 0
    col_count: int = 0
    markdown: str = ""
    issues: list[str] = field(default_factory=list)


class ContentExtractor:
    """从 PDF 页面中提取文本和表格。

    主要方案：使用 PyMuPDF 提取文本，使用 pdfplumber 提取表格。
    """

    def extract(self, pdf_path: str | Path, pdf_info: PDFTypeInfo) -> tuple[list[ExtractedText], list[ExtractedTable]]:
        """从 PDF 中提取所有文本和表格。"""
        pdf_path = Path(pdf_path)
        texts: list[ExtractedText] = []
        tables: list[ExtractedTable] = []

        if not pdf_info.is_scanned:
            # 可搜索 PDF：提取文本层
            texts = self._extract_text(pdf_path)
            tables = self._extract_tables(pdf_path)
        else:
            logger.warning("检测到扫描型 PDF，跳过文本提取。请使用 OCR 获取内容。")

        return texts, tables

    def _extract_text(self, pdf_path: Path) -> list[ExtractedText]:
        if not HAS_FITZ:
            logger.error("PyMuPDF 不可用，无法提取文本")
            return []

        texts: list[ExtractedText] = []
        try:
            doc = fitz.open(str(pdf_path))
            for page_num in range(doc.page_count):
                page = doc[page_num]
                text = page.get_text().strip()
                if text:
                    texts.append(ExtractedText(
                        content=text,
                        page=page_num + 1,
                        text_type="body",
                    ))
            doc.close()
        except Exception as e:
            logger.error("文本提取失败：%s", e)

        return texts

    def _extract_tables(self, pdf_path: Path) -> list[ExtractedTable]:
        if not HAS_PDFPLUMBER:
            logger.warning("pdfplumber 不可用，跳过表格提取")
            return []

        tables: list[ExtractedTable] = []
        try:
            with pdfplumber.open(str(pdf_path)) as doc:
                table_index = 0
                for page_num, page in enumerate(doc.pages):
                    raw_tables = page.extract_tables()
                    for tbl in raw_tables:
                        if not tbl:
                            continue
                        rows = [[str(cell or "") for cell in row] for row in tbl]
                        md = self._to_markdown(rows)
                        col_count = max(len(r) for r in rows) if rows else 0
                        issues = self._validate_table(rows, col_count)
                        tables.append(ExtractedTable(
                            rows=rows,
                            page=page_num + 1,
                            table_index=table_index,
                            row_count=len(rows),
                            col_count=col_count,
                            markdown=md,
                            issues=issues,
                        ))
                        table_index += 1
        except Exception as e:
            logger.error("表格提取失败：%s", e)

        return tables

    @staticmethod
    def _to_markdown(rows: list[list[str]]) -> str:
        """将表格行转换为 Markdown 格式。"""
        if not rows:
            return ""
        col_count = max(len(r) for r in rows)
        # 补齐行长度使其一致
        padded = [r + [""] * (col_count - len(r)) for r in rows]
        # 表头行
        header = "| " + " | ".join(padded[0]) + " |"
        separator = "| " + " | ".join(["---"] * col_count) + " |"
        body_rows = ["| " + " | ".join(r) + " |" for r in padded[1:]]
        return "\n".join([header, separator] + body_rows)

    @staticmethod
    def _validate_table(rows: list[list[str]], expected_cols: int) -> list[str]:
        """校验表格质量。"""
        issues: list[str] = []
        for i, row in enumerate(rows):
            if len(row) != expected_cols:
                issues.append(f"第 {i} 行：期望 {expected_cols} 列，实际 {len(row)} 列")

        total_cells = sum(len(r) for r in rows)
        empty_cells = sum(1 for r in rows for c in r if not c.strip())
        if total_cells > 0:
            empty_ratio = empty_cells / total_cells
            if empty_ratio > 0.3:
                issues.append(f"空单元格比例 {empty_ratio:.0%} 超过 30%")

        return issues
