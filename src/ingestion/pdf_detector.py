"""PDF 类型检测：区分可搜索 PDF 和扫描版 PDF。"""

from __future__ import annotations

import logging
from pathlib import Path

from src.common.models import PDFTypeInfo

logger = logging.getLogger(__name__)

# 尝试使用主库
try:
    import fitz  # PyMuPDF
    HAS_FITZ = True
except ImportError:
    HAS_FITZ = False

# 尝试使用备用库
try:
    import pdfplumber
    HAS_PDFPLUMBER = True
except ImportError:
    HAS_PDFPLUMBER = False


class PDFTypeDetector:
    """检测 PDF 是可搜索文本还是扫描版。

    主要方式：PyMuPDF 文本密度检测。
    备用方式：pdfplumber 文本提取。
    """

    SCANNED_THRESHOLD = 50  # 平均每页字符数低于此值判定为扫描版

    def detect(self, pdf_path: str | Path) -> PDFTypeInfo:
        pdf_path = Path(pdf_path)
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF not found: {pdf_path}")

        # 主要路径：PyMuPDF
        if HAS_FITZ:
            return self._detect_with_fitz(pdf_path)

        # 备用路径：pdfplumber
        if HAS_PDFPLUMBER:
            return self._detect_with_pdfplumber(pdf_path)

        # 最终降级处理
        logger.error("没有可用的 PDF 库（需要 PyMuPDF 或 pdfplumber）")
        return PDFTypeInfo(is_scanned=None, confidence=0.0)

    def _detect_with_fitz(self, pdf_path: Path) -> PDFTypeInfo:
        try:
            doc = fitz.open(str(pdf_path))
            page_count = doc.page_count
            if page_count == 0:
                doc.close()
                return PDFTypeInfo(is_scanned=None, total_pages=0, confidence=0.0)

            total_chars = 0
            for page in doc:
                text = page.get_text().strip()
                total_chars += len(text)
            doc.close()

            avg_chars = total_chars / page_count
            is_scanned = avg_chars < self.SCANNED_THRESHOLD

            # 置信度：明显情况给予高置信度
            if avg_chars < 20 or avg_chars > 200:
                confidence = 0.9
            else:
                confidence = 0.6  # 边界情况

            return PDFTypeInfo(
                is_scanned=is_scanned,
                total_pages=page_count,
                avg_chars_per_page=avg_chars,
                confidence=confidence,
            )
        except Exception as e:
            logger.warning("PyMuPDF 检测失败: %s，尝试使用 pdfplumber", e)
            if HAS_PDFPLUMBER:
                return self._detect_with_pdfplumber(pdf_path)
            return PDFTypeInfo(is_scanned=None, confidence=0.0)

    def _detect_with_pdfplumber(self, pdf_path: Path) -> PDFTypeInfo:
        try:
            with pdfplumber.open(str(pdf_path)) as doc:
                page_count = len(doc.pages)
                if page_count == 0:
                    return PDFTypeInfo(is_scanned=None, total_pages=0, confidence=0.0)

                total_chars = 0
                for page in doc.pages:
                    text = page.extract_text() or ""
                    total_chars += len(text.strip())

            avg_chars = total_chars / page_count
            is_scanned = avg_chars < self.SCANNED_THRESHOLD

            return PDFTypeInfo(
                is_scanned=is_scanned,
                total_pages=page_count,
                avg_chars_per_page=avg_chars,
                confidence=0.7,
            )
        except Exception as e:
            logger.error("pdfplumber 检测同样失败: %s", e)
            return PDFTypeInfo(is_scanned=None, confidence=0.0)
