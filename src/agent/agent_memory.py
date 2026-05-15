"""代理内存：证据池管理与策略跟踪。"""

from __future__ import annotations

from src.common.logging import get_logger
from src.common.models import Chunk, estimate_tokens

logger = get_logger("agent_memory")


class AgentMemory:
    """管理代理的证据池、token 预算与策略去重。"""

    def __init__(self, max_evidence_tokens: int = 4000) -> None:
        self.max_evidence_tokens = max_evidence_tokens
        self._evidence_pool: dict[str, Chunk] = {}  # chunk_id -> Chunk，已去重
        self._visited_strategies: list[str] = []

    def add_evidence(self, chunks: list[Chunk]) -> int:
        """将 chunk 添加到证据池，按 chunk_id 去重。

        超出 token 预算时进行裁剪，优先移除 relevance_score 最低的 chunk。
        返回新增的 chunk 数量。
        """
        new_count = 0
        for chunk in chunks:
            if chunk.chunk_id not in self._evidence_pool:
                self._evidence_pool[chunk.chunk_id] = chunk
                new_count += 1

        # 超出预算时裁剪
        self._trim_evidence()

        logger.info("evidence_added", new_count=new_count, total_pool_size=len(self._evidence_pool))
        return new_count

    def get_evidence(self) -> list[Chunk]:
        """返回证据池中的所有 chunk，按 relevance_score 降序排列。"""
        return sorted(self._evidence_pool.values(), key=lambda c: c.relevance_score, reverse=True)

    def get_evidence_summary(self) -> str:
        """格式化证据预览，用于注入 LLM 上下文。"""
        if not self._evidence_pool:
            return "(未收集到证据)"

        chunks = sorted(self._evidence_pool.values(), key=lambda c: c.relevance_score, reverse=True)
        lines: list[str] = []
        for i, chunk in enumerate(chunks[:10]):
            preview = chunk.content[:120] + "..." if len(chunk.content) > 120 else chunk.content
            clause = f" clause={chunk.clause_id}" if chunk.clause_id else ""
            lines.append(f"[{i+1}] (p{chunk.source_page}{clause}) {preview}")

        total_tokens = self._estimate_total_tokens()
        lines.append(f"\n--- Total: {len(self._evidence_pool)} chunks, ~{total_tokens} tokens ---")
        return "\n".join(lines)

    def record_strategy(self, action: str, action_input: dict) -> None:
        """记录策略，避免重复执行。"""
        strategy = f"{action}({action_input})"
        if strategy not in self._visited_strategies:
            self._visited_strategies.append(strategy)

    def get_visited_strategies(self) -> list[str]:
        """返回所有已访问的策略字符串。"""
        return list(self._visited_strategies)

    def is_strategy_visited(self, action: str, action_input: dict) -> bool:
        """检查某个策略是否已尝试过。"""
        strategy = f"{action}({action_input})"
        return strategy in self._visited_strategies

    def clear(self) -> None:
        """重置所有证据和策略跟踪。"""
        self._evidence_pool.clear()
        self._visited_strategies.clear()

    def _trim_evidence(self) -> None:
        """超出 token 预算时移除相关性最低的 chunk。"""
        while self._estimate_total_tokens() > self.max_evidence_tokens and len(self._evidence_pool) > 1:
            # 找到 relevance_score 最低的 chunk
            lowest = min(self._evidence_pool.values(), key=lambda c: c.relevance_score)
            del self._evidence_pool[lowest.chunk_id]
            logger.debug("evidence_evicted", chunk_id=lowest.chunk_id, score=lowest.relevance_score)

    def _estimate_total_tokens(self) -> int:
        """估算证据池的总 token 数。"""
        total = 0
        for chunk in self._evidence_pool.values():
            total += estimate_tokens(chunk.content)
        return total
