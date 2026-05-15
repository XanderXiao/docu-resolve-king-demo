"""索引构建器：编排完整的文档导入流水线。"""

from __future__ import annotations

import json
import logging
import pickle
import time
from pathlib import Path
from typing import Optional

from src.common.config import AppConfig
from src.common.models import Chunk
from src.common.timing import OperationTimer
from src.ingestion.chunker import DocumentChunker
from src.ingestion.extractor import ContentExtractor, ExtractedTable
from src.ingestion.pdf_detector import PDFTypeDetector
from src.ingestion.ocr import OCREngine
from src.ingestion.ocr_corrector import OCRCorrector

logger = logging.getLogger(__name__)


class _ChromaEmbeddingFunction:
    """Chroma-compatible embedding function using OpenAI API.

    Must produce the same dimension as VectorStore's _EmbeddingFunction.
    """

    def __init__(self, client, model: str):
        self._client = client
        self._model = model

    def __call__(self, input: list[str]) -> list[list[float]]:
        response = self._client.embeddings.create(
            model=self._model,
            input=input,
        )
        sorted_data = sorted(response.data, key=lambda x: x.index)
        return [item.embedding for item in sorted_data]

    def embed_query(self, input: list[str]) -> list[list[float]]:
        return self.__call__(input)

    def name(self) -> str:
        return f"openai_{self._model}"


try:
    import chromadb
    HAS_CHROMA = True
except ImportError:
    HAS_CHROMA = False

try:
    from openai import OpenAI as _OpenAIClient
    HAS_OPENAI = True
except ImportError:
    HAS_OPENAI = False

try:
    from rank_bm25 import BM25Okapi
    import jieba
    HAS_BM25 = True
except ImportError:
    HAS_BM25 = False


class IndexBuilder:
    """编排文档导入流程：检测 → 提取 → 分块 → 向量化 → 存储。

    生成两种索引：
    1. Chroma 集合，用于向量搜索
    2. BM25 索引（pickle 格式），用于关键词搜索
    """

    COLLECTION_NAME = "doc_qa"

    def __init__(self, config: AppConfig):
        self.config = config
        self.detector = PDFTypeDetector()
        self.extractor = ContentExtractor()
        self.ocr_engine = OCREngine(config)
        self.chunker = DocumentChunker(
            chunk_size=config.ingestion_chunk_size,
            chunk_overlap=config.ingestion_chunk_overlap,
            clause_chunk_size=config.ingestion_clause_chunk_size,
        )
        self.corrector = OCRCorrector()
        self.chroma_client: Optional[object] = None
        self.collection: Optional[object] = None
        self.bm25_index: Optional[object] = None
        self.bm25_corpus: list[str] = []
        self.all_chunks: list[Chunk] = []

    def _get_embedding_function(self):
        """创建与 VectorStore 一致的嵌入函数，确保维度匹配。"""
        if not HAS_OPENAI:
            return None
        client = _OpenAIClient(
            base_url=self.config.embedding_base_url,
            api_key=self.config.embedding_api_key,
        )
        return _ChromaEmbeddingFunction(client, self.config.embedding_model)

    def build(self, pdf_path: str) -> dict:
        """为单个 PDF 文档构建索引。

        返回已索引文档的统计信息。
        """
        pdf_path = str(Path(pdf_path).resolve())
        timer = OperationTimer("ingest_build", pdf_path=pdf_path)
        logger.info("ingest_start", pdf_path=pdf_path)

        # Step 1: detect PDF type
        t0 = time.time()
        pdf_info = self.detector.detect(pdf_path)
        detect_ms = round((time.time() - t0) * 1000, 1)
        logger.info(
            "ingest_detect",
            is_scanned=pdf_info.is_scanned,
            pages=pdf_info.total_pages,
            avg_chars=round(pdf_info.avg_chars_per_page),
            confidence=round(pdf_info.confidence, 2),
            ms=detect_ms,
        )

        texts: list = []
        tables: list = []

        # Step 2: extract content based on PDF type
        t0 = time.time()
        if pdf_info.is_scanned:
            logger.info("ingest_ocr_start", pdf_path=pdf_path)
            ocr_results = self.ocr_engine.recognize_pdf(pdf_path)
            table_index = 0
            for i, (text, conf) in enumerate(ocr_results):
                if text:
                    from src.ingestion.extractor import ExtractedText
                    texts.append(ExtractedText(
                        content=text,
                        page=i + 1,
                        text_type="body",
                    ))
                    # Parse markdown tables from OCR output
                    page_tables = self.ocr_engine.parse_tables_from_ocr(text, page=i + 1, start_index=table_index)
                    tables.extend(page_tables)
                    table_index += len(page_tables)
                    logger.info(
                        "ingest_ocr_page",
                        page=i + 1,
                        chars=len(text),
                        tables=len(page_tables),
                        confidence=round(conf, 2),
                    )
                else:
                    logger.warning(
                        "ingest_ocr_page_empty",
                        page=i + 1,
                        confidence=round(conf, 2),
                    )
            extract_ms = round((time.time() - t0) * 1000, 1)
            logger.info("ingest_ocr_done", text_blocks=len(texts), tables=len(tables), ms=extract_ms)
        else:
            texts, tables = self.extractor.extract(pdf_path, pdf_info)
            extract_ms = round((time.time() - t0) * 1000, 1)
            logger.info("ingest_extract_done", text_blocks=len(texts), tables=len(tables), ms=extract_ms)

        # Step 3: apply OCR correction (dictionary-based)
        t0 = time.time()
        correction_count = 0
        if texts:
            text_contents = [t.content for t in texts]
            corrected = self.corrector.correct_batch(text_contents)
            for i, (corrected_text, corrections) in enumerate(corrected):
                if corrections:
                    correction_count += 1
                    texts[i].content = corrected_text
        correct_ms = round((time.time() - t0) * 1000, 1)
        logger.info("ingest_correct_done", corrections=correction_count, ms=correct_ms)

        # Step 4: chunking
        t0 = time.time()
        page_numbers = [t.page for t in texts]
        text_contents = [t.content for t in texts]
        chunks = self.chunker.chunk(text_contents, tables, page_numbers)
        chunk_ms = round((time.time() - t0) * 1000, 1)
        chunk_types = {ct: sum(1 for c in chunks if c.chunk_type == ct) for ct in ("clause", "paragraph", "table", "metadata")}
        logger.info("ingest_chunk_done", chunks=len(chunks), chunk_types=chunk_types, ms=chunk_ms)

        # Detailed chunk info for debugging
        for idx, c in enumerate(chunks[:20]):
            preview = c.content[:80].replace("\n", " ")
            logger.info(
                "ingest_chunk_detail",
                index=idx + 1,
                chunk_id=c.chunk_id,
                chunk_type=c.chunk_type,
                page=c.source_page,
                chars=len(c.content),
                preview=preview,
            )
        if len(chunks) > 20:
            logger.info("ingest_chunk_detail_truncated", total=len(chunks), shown=20)

        # Step 5: build vector index (Chroma)
        vector_ms = 0.0
        if HAS_CHROMA:
            t0 = time.time()
            self._build_vector_index(chunks)
            vector_ms = round((time.time() - t0) * 1000, 1)
            logger.info("ingest_vector_done", chunks=len(chunks), ms=vector_ms)

        # Step 6: build BM25 index
        bm25_ms = 0.0
        if HAS_BM25:
            t0 = time.time()
            self._build_bm25_index(chunks)
            bm25_ms = round((time.time() - t0) * 1000, 1)
            logger.info("ingest_bm25_done", chunks=len(chunks), ms=bm25_ms)

        self.all_chunks = chunks

        # Step 7: save metadata
        self._save_metadata(chunks, pdf_path, pdf_info)

        stats = {
            "pdf_path": pdf_path,
            "pages": pdf_info.total_pages,
            "is_scanned": pdf_info.is_scanned,
            "text_blocks": len(texts),
            "tables": len(tables),
            "chunks": len(chunks),
            "chunk_types": chunk_types,
            "timing_ms": {
                "detect": detect_ms,
                "extract": extract_ms,
                "correct": correct_ms,
                "chunk": chunk_ms,
                "vector_index": vector_ms,
                "bm25_index": bm25_ms,
            },
        }

        total_ms = timer.done(**stats)
        stats["timing_ms"]["total"] = total_ms

        return stats

    def _build_vector_index(self, chunks: list[Chunk]) -> None:
        """根据分块构建 Chroma 向量索引。"""
        index_dir = Path(self.config.path_index_dir)
        index_dir.mkdir(parents=True, exist_ok=True)

        client = chromadb.PersistentClient(path=str(index_dir))

        # 删除已存在的集合
        try:
            client.delete_collection(self.COLLECTION_NAME)
        except Exception:
            pass

        # 使用与 VectorStore 一致的嵌入函数，确保维度匹配
        embed_fn = self._get_embedding_function()
        collection = client.create_collection(
            self.COLLECTION_NAME,
            embedding_function=embed_fn,
        )

        if not chunks:
            logger.warning("无分块数据，跳过向量索引写入")
            self.chroma_client = client
            self.collection = collection
            return

        ids = [c.chunk_id for c in chunks]
        documents = [c.content for c in chunks]
        metadatas = [
            {
                "chunk_type": c.chunk_type,
                "source_page": c.source_page,
                "clause_id": c.clause_id or "",
                "clause_level": c.clause_level or 0,
                "parent_id": c.parent_id or "",
            }
            for c in chunks
        ]

        collection.add(ids=ids, documents=documents, metadatas=metadatas)
        self.chroma_client = client
        self.collection = collection
        logger.info("向量索引已构建：%d 个文档", len(chunks))

    def _build_bm25_index(self, chunks: list[Chunk]) -> None:
        """根据分块构建并保存 BM25 索引。"""
        if not chunks:
            logger.warning("无分块数据，跳过 BM25 索引构建")
            return

        index_dir = Path(self.config.path_index_dir)
        index_dir.mkdir(parents=True, exist_ok=True)

        # 使用 jieba 分词
        corpus = []
        for c in chunks:
            tokens = list(jieba.cut(c.content))
            corpus.append(tokens)

        bm25 = BM25Okapi(corpus)
        self.bm25_index = bm25
        self.bm25_corpus = [c.content for c in chunks]

        # 保存索引
        bm25_path = index_dir / "bm25_index.pkl"
        with open(bm25_path, "wb") as f:
            pickle.dump({"bm25": bm25, "corpus": self.bm25_corpus, "chunk_ids": [c.chunk_id for c in chunks]}, f)

        logger.info("BM25 索引已构建：%d 个文档", len(chunks))

    def _save_metadata(self, chunks: list[Chunk], pdf_path: str, pdf_info) -> None:
        """保存分块元数据以供后续参考。"""
        index_dir = Path(self.config.path_index_dir)
        index_dir.mkdir(parents=True, exist_ok=True)

        meta = {
            "pdf_path": pdf_path,
            "total_pages": pdf_info.total_pages,
            "is_scanned": pdf_info.is_scanned,
            "chunks": [
                {
                    "chunk_id": c.chunk_id,
                    "chunk_type": c.chunk_type,
                    "source_page": c.source_page,
                    "clause_id": c.clause_id,
                    "clause_level": c.clause_level,
                    "parent_id": c.parent_id,
                    "content_preview": c.content[:200],
                }
                for c in chunks
            ],
        }
        meta_path = index_dir / "metadata.json"
        with open(meta_path, "w") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)

    def load_index(self) -> bool:
        """从磁盘加载已有索引。如果索引存在则返回 True。"""
        index_dir = Path(self.config.path_index_dir)
        meta_path = index_dir / "metadata.json"
        bm25_path = index_dir / "bm25_index.pkl"

        if not meta_path.exists():
            return False

        # 加载 Chroma
        if HAS_CHROMA:
            client = chromadb.PersistentClient(path=str(index_dir))
            try:
                self.collection = client.get_collection(self.COLLECTION_NAME)
                self.chroma_client = client
            except Exception:
                logger.warning("未找到 Chroma 集合")
                return False

        # 加载 BM25
        if HAS_BM25 and bm25_path.exists():
            with open(bm25_path, "rb") as f:
                data = pickle.load(f)
            self.bm25_index = data["bm25"]
            self.bm25_corpus = data["corpus"]

        # 加载分块元数据
        with open(meta_path) as f:
            meta = json.load(f)

        # 重建 Chunk 对象
        self.all_chunks = []
        for cm in meta["chunks"]:
            self.all_chunks.append(Chunk(
                chunk_id=cm["chunk_id"],
                content=cm.get("content_preview", ""),
                chunk_type=cm["chunk_type"],
                source_page=cm["source_page"],
                clause_id=cm.get("clause_id"),
                clause_level=cm.get("clause_level"),
                parent_id=cm.get("parent_id") or None,
            ))

        logger.info("索引已加载：%d 个分块", len(self.all_chunks))
        return True
