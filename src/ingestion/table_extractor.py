"""表格提取与质量校验。"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

try:
    import pdfplumber
    HAS_PDFPLUMBER = True
except ImportError:
    HAS_PDFPLUMBER = False


@dataclass
class TableValidation:
    valid: bool
    issues: list[str] = field(default_factory=list)
    row_count: int = 0
    col_count: int = 0
    empty_ratio: float = 0.0


class TableExtractor:
    """从 PDF 中提取表格并进行质量校验。

    主要方式：使用 pdfplumber 进行表格检测与提取。
    """

    def extract_tables(self, pdf_path: str | Path) -> list[dict]:
        """从 PDF 中提取所有表格，返回包含 markdown 的表格字典列表。"""
        pdf_path = Path(pdf_path)
        if not HAS_PDFPLUMBER:
            logger.error("pdfplumber 不可用")
            return []

        results = []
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
                        validation = self._validate(rows)
                        results.append({
                            "page": page_num + 1,
                            "table_index": table_index,
                            "rows": rows,
                            "markdown": md,
                            "validation": validation,
                        })
                        table_index += 1
        except Exception as e:
            logger.error("表格提取失败: %s", e)

        return results

    @staticmethod
    def _to_markdown(rows: list[list[str]]) -> str:
        if not rows:
            return ""
        col_count = max(len(r) for r in rows)
        padded = [r + [""] * (col_count - len(r)) for r in rows]
        header = "| " + " | ".join(padded[0]) + " |"
        separator = "| " + " | ".join(["---"] * col_count) + " |"
        body = ["| " + " | ".join(r) + " |" for r in padded[1:]]
        return "\n".join([header, separator] + body)

    @staticmethod
    def _validate(rows: list[list[str]]) -> TableValidation:
        if not rows:
            return TableValidation(valid=False, issues=["空表格"])

        col_count = max(len(r) for r in rows)
        issues: list[str] = []

        for i, row in enumerate(rows):
            if len(row) != col_count:
                issues.append(f"第 {i} 行：期望 {col_count} 列，实际 {len(row)} 列")

        total = sum(len(r) for r in rows)
        empty = sum(1 for r in rows for c in r if not c.strip())
        empty_ratio = empty / total if total > 0 else 0.0
        if empty_ratio > 0.3:
            issues.append(f"空白比例 {empty_ratio:.0%} > 30%")

        return TableValidation(
            valid=len(issues) == 0,
            issues=issues,
            row_count=len(rows),
            col_count=col_count,
            empty_ratio=empty_ratio,
        )
