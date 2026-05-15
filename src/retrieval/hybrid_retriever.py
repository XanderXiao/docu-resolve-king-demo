from __future__ import annotations

import logging
import time
from typing import Optional

from src.common.config import AppConfig
from src.common.models import Chunk, ScoredChunk

from .bm25_search import BM25Index
from .vector_store import VectorStore

logger = logging.getLogger(__name__)


class HybridRetriever:
    """结合稠密向量搜索和 BM25 关键词搜索，使用 RRF 融合算法。"""

    def __init__(
        self,
        vector_store: VectorStore,
        bm25_index: BM25Index,
        config: AppConfig,
    ) -> None:
        self._vector = vector_store
        self._bm25 = bm25_index
        self._config = config

    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        chunk_map: Optional[dict] = None,
    ) -> list[Chunk]:
        """同时搜索向量和 BM25，使用 RRF 融合，返回 top_k 个 Chunk 对象。"""
        k = top_k or self._config.retrieval_vector_top_k

        # Search both sources with timing
        t0 = time.time()
        vector_results = self._vector.search(
            query, top_k=self._config.retrieval_vector_top_k
        )
        vector_ms = round((time.time() - t0) * 1000, 1)

        t0 = time.time()
        bm25_results = self._bm25.search(
            query, top_k=self._config.retrieval_bm25_top_k
        )
        bm25_ms = round((time.time() - t0) * 1000, 1)

        # Fuse and rank
        fused = self._rrf_fusion(vector_results, bm25_results)
        top_fused = fused[:k]
        chunks = self._build_chunks(top_fused, chunk_map or {})

        top_score = round(chunks[0].relevance_score, 4) if chunks else 0.0
        logger.info(
            "retrieve_done",
            query=query[:80],
            chunk_count=len(chunks),
            vector_hits=len(vector_results),
            bm25_hits=len(bm25_results),
            top_score=top_score,
            vector_ms=vector_ms,
            bm25_ms=bm25_ms,
        )

        return chunks

    def retrieve_with_filters(
        self,
        query: str,
        filters: dict,
        top_k: Optional[int] = None,
        chunk_map: Optional[dict] = None,
    ) -> list[Chunk]:
        """与 retrieve 相同，但对向量搜索应用元数据过滤。"""
        k = top_k or self._config.retrieval_vector_top_k

        vector_results = self._vector.search_with_filter(
            query, filters, top_k=self._config.retrieval_vector_top_k
        )
        bm25_results = self._bm25.search(
            query, top_k=self._config.retrieval_bm25_top_k
        )

        fused = self._rrf_fusion(vector_results, bm25_results)
        top_fused = fused[:k]

        return self._build_chunks(top_fused, chunk_map or {})

    # ── 私有辅助方法 ──────────────────────────────────────────────────

    def _rrf_fusion(
        self,
        vector_results: list[ScoredChunk],
        bm25_results: list[ScoredChunk],
    ) -> list[ScoredChunk]:
        """倒数排名融合：score = sum(1 / (k + rank + 1))，按来源累加。

        每个来源独立贡献分数；两个来源的结果按 chunk_id 合并，
        累加 RRF 分数。保留来自向量搜索的 metadata 和 content。
        """
        rrf_k = self._config.retrieval_rrf_k
        scores: dict[str, float] = {}
        source_map: dict[str, str] = {}
        meta_map: dict[str, dict] = {}
        content_map: dict[str, str] = {}

        # 处理向量结果（rank = 位置索引）
        for rank, item in enumerate(vector_results):
            scores[item.chunk_id] = scores.get(item.chunk_id, 0.0) + 1.0 / (
                rrf_k + rank + 1
            )
            source_map[item.chunk_id] = "rrf"
            # Preserve metadata and content from vector search
            if item.metadata:
                meta_map[item.chunk_id] = item.metadata
            if item.content:
                content_map[item.chunk_id] = item.content

        # 处理 BM25 结果
        for rank, item in enumerate(bm25_results):
            scores[item.chunk_id] = scores.get(item.chunk_id, 0.0) + 1.0 / (
                rrf_k + rank + 1
            )
            source_map[item.chunk_id] = "rrf"

        # 按融合分数降序排序，保留 metadata 和 content
        fused = [
            ScoredChunk(
                chunk_id=cid,
                score=score,
                source=source_map[cid],
                metadata=meta_map.get(cid, {}),
                content=content_map.get(cid, ""),
            )
            for cid, score in sorted(scores.items(), key=lambda x: x[1], reverse=True)
        ]

        return fused

    def _build_chunks(
        self, scored: list[ScoredChunk], chunk_map: dict
    ) -> list[Chunk]:
        """将 ScoredChunk 列表转换为 Chunk 列表。

        优先级：
        1. 如果提供了 chunk_map，使用预加载的完整 Chunk 数据。
        2. 如果 ScoredChunk 携带了 metadata（来自向量搜索），从 metadata 回填。
        3. 否则从 BM25 语料库加载内容作为降级方案。
        """
        chunks: list[Chunk] = []

        for item in scored:
            if item.chunk_id in chunk_map:
                # Use pre-loaded chunk data from chunk_map
                src: Chunk = chunk_map[item.chunk_id]
                chunk = Chunk(
                    chunk_id=src.chunk_id,
                    content=src.content,
                    chunk_type=src.chunk_type,
                    source_page=src.source_page,
                    parent_id=src.parent_id,
                    children_ids=src.children_ids,
                    metadata=src.metadata,
                    clause_id=src.clause_id,
                    clause_level=src.clause_level,
                    relevance_score=item.score,
                )
            elif item.metadata:
                # Vector search result with metadata — extract fields
                meta = item.metadata
                chunk = Chunk(
                    chunk_id=item.chunk_id,
                    content=item.content or self._bm25.get_content(item.chunk_id),
                    chunk_type=meta.get("chunk_type", "paragraph"),
                    source_page=meta.get("source_page", 0),
                    parent_id=meta.get("parent_id") or None,
                    clause_id=meta.get("clause_id") or None,
                    clause_level=meta.get("clause_level") or None,
                    relevance_score=item.score,
                    metadata=meta,
                )
            else:
                # Fallback: load content from BM25 corpus
                content = self._bm25.get_content(item.chunk_id)
                chunk = Chunk(
                    chunk_id=item.chunk_id,
                    content=content,
                    chunk_type="paragraph",
                    source_page=0,
                    relevance_score=item.score,
                )

            chunks.append(chunk)

        return chunks
