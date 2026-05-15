from __future__ import annotations

import logging
from typing import Any, Optional

import chromadb
from openai import OpenAI

from src.common.config import AppConfig
from src.common.models import ScoredChunk

logger = logging.getLogger(__name__)


class _EmbeddingFunction:
    """使用 OpenAI 兼容 API 的自定义嵌入函数，用于 Chroma。

    封装 openai.OpenAI 客户端，直接调用 /embeddings 端点，
    避免与 SiliconFlow 的 langchain 兼容性问题。
    """

    def __init__(self, client: OpenAI, model: str) -> None:
        self._client = client
        self._model = model

    def __call__(self, input: list[str]) -> list[list[float]]:
        response = self._client.embeddings.create(
            model=self._model,
            input=input,
        )
        # 按索引排序以确保与输入顺序一致
        sorted_data = sorted(response.data, key=lambda x: x.index)
        return [item.embedding for item in sorted_data]

    def embed_query(self, input: list[str]) -> list[list[float]]:
        return self.__call__(input)

    def name(self) -> str:
        return f"openai_{self._model}"


class VectorStore:
    """基于 Chroma 的稠密向量存储，使用 BAAI/bge-m3 嵌入模型。"""

    def __init__(self, config: AppConfig) -> None:
        self._config = config

        # 初始化 OpenAI 客户端用于嵌入
        self._emb_client = OpenAI(
            base_url=config.embedding_base_url,
            api_key=config.embedding_api_key,
        )
        self._embed_fn = _EmbeddingFunction(
            client=self._emb_client,
            model=config.embedding_model,
        )

        # 加载 Chroma 持久化客户端和集合（索引不存在时为 None）
        self._chroma_client = chromadb.PersistentClient(path=config.path_index_dir)
        try:
            self._collection = self._chroma_client.get_collection(
                name="doc_qa",
                embedding_function=self._embed_fn,
            )
        except Exception:
            self._collection = None

    @property
    def is_ready(self) -> bool:
        return self._collection is not None

    def search(self, query: str, top_k: int = 10) -> list[ScoredChunk]:
        """执行稠密向量搜索并返回带分数的文本块。

        Chroma 返回 L2 距离，我们将其转换为相似度 (1 - distance)。
        """
        if self._collection is None:
            return []

        results = self._collection.query(
            query_texts=[query],
            n_results=min(top_k, self.collection_count()),
            include=["distances", "metadatas", "documents"],
        )

        return self._convert_results(results)

    def search_with_filter(
        self, query: str, filters: dict, top_k: int = 10
    ) -> list[ScoredChunk]:
        """执行带元数据过滤的稠密向量搜索。"""
        where_clause = self._build_where_filter(filters)
        count = self.collection_count()
        n_results = min(top_k, count) if count > 0 else 1

        results = self._collection.query(
            query_texts=[query],
            n_results=n_results,
            where=where_clause,
            include=["distances", "metadatas", "documents"],
        )

        return self._convert_results(results)

    def collection_count(self) -> int:
        """返回集合中的文档总数。"""
        if self._collection is None:
            return 0
        return self._collection.count()

    # ── 私有辅助方法 ──────────────────────────────────────────────────

    def _build_where_filter(self, filters: dict) -> dict:
        """将扁平字典转换为 Chroma where 子句。

        支持精确匹配和 $in 操作符：
        - {"chunk_type": "clause"} → {"chunk_type": "clause"}
        - {"source_page": [1, 2]} → {"source_page": {"$in": [1, 2]}}
        """
        where: dict[str, Any] = {}
        for key, value in filters.items():
            if isinstance(value, (list, tuple)):
                where[key] = {"$in": list(value)}
            else:
                where[key] = value
        return where

    @staticmethod
    def _convert_results(results: dict) -> list[ScoredChunk]:
        """将 Chroma 查询结果转换为 ScoredChunk 列表。

        Chroma L2 距离将转换为相似度分数 (1 - distance)。
        同时提取 metadata（source_page, chunk_type, clause_id 等）和 document 内容。
        """
        scored: list[ScoredChunk] = []
        ids = results.get("ids", [[]])[0]
        distances = results.get("distances", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        documents = results.get("documents", [[]])[0]

        for i, chunk_id in enumerate(ids):
            similarity = max(0.0, 1.0 - distances[i]) if i < len(distances) else 0.0
            meta = metadatas[i] if i < len(metadatas) else {}
            content = documents[i] if i < len(documents) else ""

            scored.append(
                ScoredChunk(
                    chunk_id=chunk_id,
                    score=similarity,
                    source="vector",
                    metadata=dict(meta),
                    content=content,
                )
            )

        return scored
