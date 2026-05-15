"""Benchmark the full ingestion pipeline with detailed timing."""

from __future__ import annotations

import os
import time
import json
from pathlib import Path
from dotenv import load_dotenv

# Must load env before importing app modules
load_dotenv()

from src.common.config import load_config
from src.common.logging import setup_logging, get_logger

PDF_PATH = "/home/xiao/下载/GBT 1568-2008 键 技术条件.pdf"


def run_benchmark():
    config = load_config()
    setup_logging(config)
    logger = get_logger("benchmark")

    logger.info("benchmark_start", pdf_path=PDF_PATH)

    # Import components
    from src.ingestion.index_builder import IndexBuilder
    builder = IndexBuilder(config)

    pdf_path = str(Path(PDF_PATH).resolve())

    # Phase 1: PDF type detection
    logger.info("=== PHASE 1: PDF Type Detection ===")
    t0 = time.time()
    pdf_info = builder.detector.detect(pdf_path)
    phase1_ms = round((time.time() - t0) * 1000, 1)
    logger.info(
        "phase1_detect",
        ms=phase1_ms,
        is_scanned=pdf_info.is_scanned,
        pages=pdf_info.total_pages,
        avg_chars=round(pdf_info.avg_chars_per_page),
        confidence=round(pdf_info.confidence, 2),
    )

    texts = []
    tables = []

    # Phase 2: Content extraction (OCR or text layer)
    logger.info("=== PHASE 2: Content Extraction ===")
    t0 = time.time()
    if pdf_info.is_scanned:
        logger.info("phase2_ocr_start", pages=pdf_info.total_pages)
        ocr_results = builder.ocr_engine.recognize_pdf(pdf_path)
        for i, (text, conf) in enumerate(ocr_results):
            if text:
                from src.ingestion.extractor import ExtractedText
                texts.append(ExtractedText(content=text, page=i + 1, text_type="body"))
            logger.info(
                "phase2_ocr_page",
                page=i + 1,
                total=pdf_info.total_pages,
                chars=len(text),
                confidence=round(conf, 2),
            )
    else:
        texts, tables = builder.extractor.extract(pdf_path, pdf_info)
    phase2_ms = round((time.time() - t0) * 1000, 1)
    logger.info("phase2_extract_done", ms=phase2_ms, text_blocks=len(texts), tables=len(tables))

    # Phase 3: OCR correction
    logger.info("=== PHASE 3: OCR Correction ===")
    t0 = time.time()
    corrections = 0
    if texts:
        text_contents = [t.content for t in texts]
        corrected = builder.corrector.correct_batch(text_contents)
        for i, (corrected_text, corr_list) in enumerate(corrected):
            if corr_list:
                corrections += 1
                texts[i].content = corrected_text
    phase3_ms = round((time.time() - t0) * 1000, 1)
    logger.info("phase3_correction", ms=phase3_ms, corrections=corrections)

    # Phase 4: Chunking
    logger.info("=== PHASE 4: Document Chunking ===")
    t0 = time.time()
    page_numbers = [t.page for t in texts]
    text_contents = [t.content for t in texts]
    chunks = builder.chunker.chunk(text_contents, tables, page_numbers)
    phase4_ms = round((time.time() - t0) * 1000, 1)
    chunk_types = {ct: sum(1 for c in chunks if c.chunk_type == ct) for ct in ("clause", "paragraph", "table", "metadata")}
    logger.info("phase4_chunking", ms=phase4_ms, chunks=len(chunks), chunk_types=chunk_types)

    # Phase 5: Vector index (embedding API calls)
    logger.info("=== PHASE 5: Vector Index (Embedding) ===")
    t0 = time.time()
    builder._build_vector_index(chunks)
    phase5_ms = round((time.time() - t0) * 1000, 1)
    logger.info("phase5_vector_index", ms=phase5_ms, chunks=len(chunks))

    # Phase 6: BM25 index (local, fast)
    logger.info("=== PHASE 6: BM25 Index ===")
    t0 = time.time()
    builder._build_bm25_index(chunks)
    phase6_ms = round((time.time() - t0) * 1000, 1)
    logger.info("phase6_bm25_index", ms=phase6_ms, chunks=len(chunks))

    # Phase 7: Save metadata
    t0 = time.time()
    builder._save_metadata(chunks, pdf_path, pdf_info)
    phase7_ms = round((time.time() - t0) * 1000, 1)
    logger.info("phase7_metadata", ms=phase7_ms)

    total_ms = phase1_ms + phase2_ms + phase3_ms + phase4_ms + phase5_ms + phase6_ms + phase7_ms

    # Summary
    logger.info("=" * 60)
    logger.info("BENCHMARK SUMMARY")
    logger.info("=" * 60)
    summary = {
        "pdf": PDF_PATH,
        "pages": pdf_info.total_pages,
        "is_scanned": pdf_info.is_scanned,
        "text_blocks": len(texts),
        "tables": len(tables),
        "chunks": len(chunks),
        "chunk_types": chunk_types,
        "timing_ms": {
            "1_detect": phase1_ms,
            "2_extract_ocr": phase2_ms,
            "3_correction": phase3_ms,
            "4_chunking": phase4_ms,
            "5_vector_index": phase5_ms,
            "6_bm25_index": phase6_ms,
            "7_metadata": phase7_ms,
            "total": round(total_ms, 1),
        },
        "timing_s": {
            k: round(v / 1000, 2) for k, v in {
                "1_detect": phase1_ms,
                "2_extract_ocr": phase2_ms,
                "3_correction": phase3_ms,
                "4_chunking": phase4_ms,
                "5_vector_index": phase5_ms,
                "6_bm25_index": phase6_ms,
                "7_metadata": phase7_ms,
                "total": total_ms,
            }.items()
        },
    }
    logger.info(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


if __name__ == "__main__":
    run_benchmark()
