"""基于 RRF 融合的混合检索测试。"""

import pytest

from src.common.config import AppConfig
from src.common.models import Chunk, ScoredChunk
from src.retrieval.hybrid_retriever import HybridRetriever


class TestRRFFusion:
    """测试倒数排名融合（RRF）评分。"""

    def _make_config(self, **kwargs) -> AppConfig:
        base = {
            "retrieval_vector_top_k": 10,
            "retrieval_bm25_top_k": 10,
            "retrieval_rrf_k": 60,
            "retrieval_relevance_threshold": 0.3,
        }
        base.update(kwargs)
        return AppConfig(**base)

    def _make_hybrid(self, config=None):
        """使用模拟依赖创建 HybridRetriever。"""
        if config is None:
            config = self._make_config()
        # 创建模拟的 vector_store 和 bm25_index
        vector_store = type("MockVectorStore", (), {
            "search": lambda self, *a, **k: [],
            "search_with_filter": lambda self, *a, **k: [],
        })()
        bm25_index = type("MockBM25", (), {
            "search": lambda self, *a, **k: [],
            "get_content": lambda self, cid: "",
        })()
        return HybridRetriever(vector_store, bm25_index, config)

    def test_single_source_rrf_score(self):
        hybrid = self._make_hybrid()
        config = self._make_config()
        vector_results = [ScoredChunk(chunk_id="c1", score=0.9, source="vector")]
        bm25_results = []
        fused = hybrid._rrf_fusion(vector_results, bm25_results)
        assert len(fused) == 1
        assert fused[0].chunk_id == "c1"
        # RRF 评分：排名 0，k=60：1/(60+0+1) = 1/61
        expected = 1.0 / (60 + 0 + 1)
        assert abs(fused[0].score - expected) < 1e-6

    def test_dual_source_accumulates_score(self):
        hybrid = self._make_hybrid()
        # 同一分块同时出现在两个结果中
        vector_results = [ScoredChunk(chunk_id="c1", score=0.9, source="vector")]
        bm25_results = [ScoredChunk(chunk_id="c1", score=5.0, source="bm25")]
        fused = hybrid._rrf_fusion(vector_results, bm25_results)
        assert len(fused) == 1
        # 均在排名 0：1/61 + 1/61
        expected = 2.0 / 61
        assert abs(fused[0].score - expected) < 1e-6

    def test_rank_order_affects_score(self):
        hybrid = self._make_hybrid()
        # c1 在 vector 排名 0，在 bm25 排名 1
        # c2 在 vector 排名 1，在 bm25 排名 0
        vector_results = [
            ScoredChunk(chunk_id="c1", score=0.9, source="vector"),
            ScoredChunk(chunk_id="c2", score=0.8, source="vector"),
        ]
        bm25_results = [
            ScoredChunk(chunk_id="c2", score=5.0, source="bm25"),
            ScoredChunk(chunk_id="c1", score=4.0, source="bm25"),
        ]
        fused = hybrid._rrf_fusion(vector_results, bm25_results)
        assert len(fused) == 2
        # c1: 1/61 + 1/62, c2: 1/62 + 1/61 → 分数相等
        assert abs(fused[0].score - fused[1].score) < 1e-6

    def test_results_sorted_by_fused_score(self):
        hybrid = self._make_hybrid()
        vector_results = [
            ScoredChunk(chunk_id="c1", score=0.9, source="vector"),
            ScoredChunk(chunk_id="c2", score=0.7, source="vector"),
        ]
        bm25_results = [
            ScoredChunk(chunk_id="c1", score=5.0, source="bm25"),
        ]
        fused = hybrid._rrf_fusion(vector_results, bm25_results)
        assert fused[0].chunk_id == "c1"  # 同时出现在两个结果中 → 分数更高
        assert fused[1].chunk_id == "c2"

    def test_empty_results(self):
        hybrid = self._make_hybrid()
        fused = hybrid._rrf_fusion([], [])
        assert fused == []

    def test_only_vector_results(self):
        hybrid = self._make_hybrid()
        vector_results = [ScoredChunk(chunk_id="c1", score=0.9, source="vector")]
        fused = hybrid._rrf_fusion(vector_results, [])
        assert len(fused) == 1

    def test_only_bm25_results(self):
        hybrid = self._make_hybrid()
        bm25_results = [ScoredChunk(chunk_id="c1", score=5.0, source="bm25")]
        fused = hybrid._rrf_fusion([], bm25_results)
        assert len(fused) == 1
