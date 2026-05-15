"""OCR engine based on SiliconFlow vision model API.

Renders PDF pages as images and sends them to a vision language model
(e.g. PaddleOCR-VL) via SiliconFlow API for text recognition.
Also parses markdown tables from OCR output into ExtractedTable objects.
"""

from __future__ import annotations

import base64
import logging
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Optional

from src.common.config import AppConfig
from src.ingestion.extractor import ExtractedTable

logger = logging.getLogger(__name__)

try:
    from openai import OpenAI
    HAS_OPENAI = True
except ImportError:
    HAS_OPENAI = False

try:
    import fitz
    HAS_FITZ = True
except ImportError:
    HAS_FITZ = False


# Pattern: line contains at least two pipe characters (loose table row detection)
_PIPE_TABLE_LINE = re.compile(r"\|.*\|")
# Separator row pattern: |---|---| or | --- | --- | etc.
_SEP_ROW = re.compile(r"^\|[\s\-:]+\|[\s\-:|\s]*$")
# PaddleOCR position token pattern: <|LOC_123|>
_LOC_TOKEN = re.compile(r"<\|LOC_\d+\|>")


class OCREngine:
    """OCR engine based on SiliconFlow vision API.

    Renders each PDF page as an image and sends it to a vision language model
    via SiliconFlow (OpenAI-compatible) API for recognition.
    """

    MAX_WORKERS = 4  # concurrent OCR requests

    def __init__(self, config: AppConfig):
        self.config = config
        self._client: Optional[OpenAI] = None
        self._vision_model = config.ocr_vision_model or "PaddlePaddle/PaddleOCR-VL-1.5"
        self._max_retries = config.ocr_max_retries or 3
        self._timeout = config.ocr_timeout or 30

    def _ensure_client(self) -> OpenAI:
        if self._client is None:
            if not HAS_OPENAI:
                raise RuntimeError("openai package not installed")
            api_key = self.config.ocr_api_key or self.config.llm_api_key
            if not api_key:
                raise RuntimeError(
                    "SILICONFLOW_API_KEY not set. "
                    "Export: export SILICONFLOW_API_KEY=sk-xxx"
                )
            self._client = OpenAI(
                api_key=api_key,
                base_url=self.config.ocr_base_url or self.config.llm_base_url,
                timeout=self._timeout,
                max_retries=2,
            )
        return self._client

    def _call_vision_api(self, data_url: str, page_num: int) -> str:
        """Call vision API with exponential backoff retry for 5xx errors."""
        last_exc = None
        for attempt in range(self._max_retries + 1):
            try:
                client = self._ensure_client()
                response = client.chat.completions.create(
                    model=self._vision_model,
                    messages=[
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "text",
                                    "text": (
                                        "请识别图片中的所有文字和表格。\n"
                                        "1. 文字按原文顺序逐行输出。\n"
                                        "2. 表格用 Markdown 格式输出（|列1|列2|列3|）。\n"
                                        "3. 不要添加任何解释或说明。"
                                    ),
                                },
                                {
                                    "type": "image_url",
                                    "image_url": {"url": data_url},
                                },
                            ],
                        }
                    ],
                    max_tokens=4096,
                    temperature=0.1,
                )
                return response.choices[0].message.content or ""

            except Exception as e:
                last_exc = e
                err_str = str(e)
                is_retryable = (
                    "500" in err_str
                    or "502" in err_str
                    or "503" in err_str
                    or "504" in err_str
                    or "50507" in err_str
                    or "timeout" in err_str.lower()
                    or "rate" in err_str.lower()
                )
                if is_retryable and attempt < self._max_retries:
                    wait = min(2 ** attempt, 10)
                    logger.warning(
                        "ocr_retry",
                        page=page_num + 1,
                        attempt=attempt + 1,
                        error=err_str[:200],
                        retry_after_s=wait,
                    )
                    time.sleep(wait)
                    continue
                break

        raise last_exc

    def recognize_pdf_page(self, pdf_path: str | Path, page_num: int) -> tuple[str, float]:
        """OCR a single PDF page: render as image and call vision API.

        Returns (recognized_text, confidence).
        """
        if not HAS_FITZ:
            return "", 0.0

        pdf_path = Path(pdf_path)
        doc = fitz.open(str(pdf_path))
        if page_num < 0 or page_num >= doc.page_count:
            doc.close()
            return "", 0.0

        page = doc[page_num]
        mat = fitz.Matrix(2.0, 2.0)
        pix = page.get_pixmap(matrix=mat)
        img_bytes = pix.tobytes("png")
        doc.close()

        img_b64 = base64.b64encode(img_bytes).decode()
        data_url = f"data:image/png;base64,{img_b64}"

        try:
            text = self._call_vision_api(data_url, page_num)
            text = _post_process_ocr(text)
            confidence = 0.85 if len(text) > 50 else 0.6
            preview = text[:120].replace("\n", " ") if text else "(empty)"
            logger.info(
                "ocr_page_detail",
                page=page_num + 1,
                chars=len(text),
                lines=text.count("\n") + 1 if text else 0,
                confidence=round(confidence, 2),
                preview=preview,
            )
            return text.strip(), confidence
        except Exception as e:
            logger.error("Page %d vision OCR failed: %s", page_num + 1, e)
            return "", 0.0

    def recognize_pdf(self, pdf_path: str | Path) -> list[tuple[str, float]]:
        """Concurrent OCR for all PDF pages.

        Uses a thread pool for concurrent API calls.
        Returns a list of (text, confidence) per page in page order.
        """
        if not HAS_FITZ:
            logger.error("PyMuPDF not available, cannot render pages")
            return []

        pdf_path = Path(pdf_path)
        doc = fitz.open(str(pdf_path))
        page_count = doc.page_count
        doc.close()

        results: list[tuple[str, float]] = [("", 0.0)] * page_count
        workers = min(self.MAX_WORKERS, page_count)

        logger.info("ocr_concurrent_start", pages=page_count, workers=workers)

        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(self.recognize_pdf_page, pdf_path, i): i
                for i in range(page_count)
            }
            for future in as_completed(futures):
                page_idx = futures[future]
                text, conf = future.result()
                results[page_idx] = (text, conf)
                logger.info(
                    "ocr_page_done",
                    page=page_idx + 1,
                    total=page_count,
                    chars=len(text),
                    confidence=round(conf, 2),
                )

        logger.info("ocr_concurrent_done", pages=page_count)
        return results

    @staticmethod
    def parse_tables_from_ocr(ocr_text: str, page: int, start_index: int = 0) -> list[ExtractedTable]:
        """Extract markdown tables from OCR text output.

        Parses contiguous blocks of pipe-delimited lines into ExtractedTable objects.
        Tolerant of missing leading/trailing pipes and inconsistent formatting.
        Also detects tables without pipes by looking for aligned whitespace columns.
        """
        if not ocr_text:
            return []

        tables: list[ExtractedTable] = []
        table_index = start_index

        # Strategy 1: pipe-delimited tables
        if "|" in ocr_text:
            tables.extend(_parse_pipe_tables(ocr_text, page, table_index))
            table_index += len(tables)

        # Strategy 2: whitespace-aligned tables (no pipes)
        non_pipe_tables = _parse_aligned_tables(ocr_text, page, table_index)
        tables.extend(non_pipe_tables)

        return tables


def _post_process_ocr(text: str) -> str:
    """Clean and deduplicate OCR output.

    - Remove PaddleOCR position tokens (e.g. <|LOC_90|>)
    - Deduplicate repeated content blocks
    """
    if not text:
        return ""

    # Step 1: Remove <|LOC_xxx|> position tokens
    text = _LOC_TOKEN.sub("", text)

    # Step 2: Clean up extra whitespace from LOC token removal
    # Remove runs of 3+ spaces (likely column separators) but preserve 1-2 spaces
    text = re.sub(r"   +", "  ", text)

    # Step 3: Deduplicate repeated blocks
    # PaddleOCR-VL sometimes repeats the entire page content.
    # Split into paragraphs and deduplicate.
    paragraphs = text.split("\n\n")
    seen = set()
    deduped = []
    for p in paragraphs:
        key = p.strip()
        if key and key not in seen:
            seen.add(key)
            deduped.append(p)

    return "\n\n".join(deduped).strip()


def _is_pipe_line(line: str) -> bool:
    """Check if a line looks like a table row (contains at least 2 pipes)."""
    return bool(_PIPE_TABLE_LINE.search(line))


def _is_separator_row(line: str) -> bool:
    """Check if a line is a markdown table separator (|---|---|)."""
    return bool(_SEP_ROW.match(line.strip()))


def _parse_pipe_tables(ocr_text: str, page: int, start_index: int) -> list[ExtractedTable]:
    """Parse pipe-delimited table blocks from OCR text."""
    lines = ocr_text.split("\n")
    tables: list[ExtractedTable] = []
    current_table_lines: list[str] = []
    table_index = start_index

    def _flush():
        nonlocal table_index
        if len(current_table_lines) < 2:
            current_table_lines.clear()
            return
        rows = _extract_cells(current_table_lines)
        if len(rows) >= 2 and _looks_like_table(rows):
            col_count = max(len(r) for r in rows) if rows else 0
            md = "\n".join(current_table_lines)
            tables.append(ExtractedTable(
                rows=rows,
                page=page,
                table_index=table_index,
                row_count=len(rows),
                col_count=col_count,
                markdown=md,
            ))
            table_index += 1
        current_table_lines.clear()

    for line in lines:
        stripped = line.strip()
        if _is_pipe_line(stripped):
            current_table_lines.append(stripped)
        else:
            _flush()

    _flush()
    return tables


def _extract_cells(md_lines: list[str]) -> list[list[str]]:
    """Extract cell values from pipe-delimited table lines, skipping separators."""
    rows: list[list[str]] = []
    for line in md_lines:
        if _is_separator_row(line):
            continue
        # Split by pipe, strip whitespace
        cells = [c.strip() for c in line.strip("| ").split("|")]
        if any(c for c in cells):
            rows.append(cells)
    return rows


def _looks_like_table(rows: list[list[str]]) -> bool:
    """Heuristic: at least 2 rows with consistent column count and meaningful content."""
    if len(rows) < 2:
        return False
    col_counts = [len(r) for r in rows]
    # Columns should be somewhat consistent (within 1 col difference)
    if max(col_counts) - min(col_counts) > 1:
        return False
    # At least 2 columns
    if max(col_counts) < 2:
        return False
    # Not all cells are empty
    non_empty = sum(1 for r in rows for c in r if c.strip())
    total = sum(len(r) for r in rows)
    return total > 0 and (non_empty / total) > 0.3


def _parse_aligned_tables(ocr_text: str, page: int, start_index: int) -> list[ExtractedTable]:
    """Detect whitespace-aligned tables (columns separated by 2+ spaces).

    Strategy: find contiguous blocks of lines where each line has 2+ columns
    separated by 2+ whitespace sequences. The block must have at least 2 rows.
    """
    lines = ocr_text.split("\n")
    tables: list[ExtractedTable] = []
    table_index = start_index
    current_block: list[str] = []

    def _flush():
        nonlocal table_index
        if len(current_block) < 2:
            current_block.clear()
            return
        rows = _split_aligned_columns(current_block)
        if len(rows) >= 2 and _looks_like_table(rows):
            col_count = max(len(r) for r in rows) if rows else 0
            md = "\n".join([" | ".join(r) for r in rows])
            tables.append(ExtractedTable(
                rows=rows,
                page=page,
                table_index=table_index,
                row_count=len(rows),
                col_count=col_count,
                markdown=md,
            ))
            table_index += 1
        current_block.clear()

    for line in lines:
        stripped = line.strip()
        if not stripped or _is_pipe_line(stripped):
            _flush()
            continue
        # A table row candidate has 2+ consecutive spaces between non-whitespace characters
        if re.search(r"\S  +\S", stripped):
            current_block.append(stripped)
        else:
            _flush()

    _flush()
    return tables


def _split_aligned_columns(block_lines: list[str]) -> list[list[str]]:
    """Split whitespace-aligned text into columns.

    Splits by 2+ whitespace sequences to detect column separators.
    """
    rows: list[list[str]] = []
    for line in block_lines:
        cells = [c.strip() for c in re.split(r"  +", line)]
        cells = [c for c in cells if c]
        if cells:
            rows.append(cells)
    return rows
