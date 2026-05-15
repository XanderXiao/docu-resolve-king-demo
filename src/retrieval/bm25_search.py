from __future__ import annotations

import logging
import pickle
from pathlib import Path
from typing import Any

import jieba

from src.common.config import AppConfig
from src.common.models import ScoredChunk

logger = logging.getLogger(__name__)

# 尝试导入 rank_bm25，若不可用则优雅降级
try:
    from rank_bm25 import BM25Okapi
except ImportError:
    BM25Okapi = None  # type: ignore[misc, assignment]


class BM25Index:
    """基于预构建索引的 BM25 关键词搜索。"""

    def __init__(self, config: AppConfig) -> None:
        self._config = config
        index_path = Path(config.path_index_dir) / "bm25_index.pkl"

        if not index_path.exists():
            self._bm25 = None
            self._corpus = []
            self._chunk_ids = []
            self._id_to_idx = {}
            return

        with open(index_path, "rb") as f:
            data: dict[str, Any] = pickle.load(f)

        self._bm25: Any = data["bm25"]
        self._corpus: list[str] = data["corpus"]
        self._chunk_ids: list[str] = data["chunk_ids"]

        # 构建反向查找：chunk_id -> 索引
        self._id_to_idx: dict[str, int] = {
            cid: idx for idx, cid in enumerate(self._chunk_ids)
        }

    @property
    def is_ready(self) -> bool:
        return self._bm25 is not None

    def search(self, query: str, top_k: int = 10) -> list[ScoredChunk]:
        """使用结巴分词处理查询，计算 BM25 分数，返回 top_k 个结果。"""
        if self._bm25 is None:
            return []

        tokens = list(jieba.cut(query))
        scores = self._bm25.get_scores(tokens)

        # 构建 (chunk_id, score) 对，仅保留正分数
        scored: list[tuple[str, float]] = []
        for i, s in enumerate(scores):
            if s > 0:
                scored.append((self._chunk_ids[i], float(s)))

        # 按分数降序排序
        scored.sort(key=lambda x: x[1], reverse=True)

        return [
            ScoredChunk(chunk_id=cid, score=score, source="bm25")
            for cid, score in scored[:top_k]
        ]

    def get_content(self, chunk_id: str) -> str:
        """根据 chunk_id 返回对应的语料文本。"""
        idx = self._id_to_idx.get(chunk_id)
        if idx is None:
            return ""
        return self._corpus[idx]

    def corpus_size(self) -> int:
        """返回语料库中的文档总数。"""
        return len(self._corpus)
