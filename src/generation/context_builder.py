"""上下文构建器：将检索到的文档片段组装为 LLM 提示词。"""

from __future__ import annotations

from src.common.models import Chunk, estimate_tokens


class ContextBuilder:
    """对检索到的片段进行排序、裁剪和格式化，以适配 token 预算。"""

    def __init__(self, max_tokens: int = 3000) -> None:
        self.max_tokens = max_tokens

    def build_context(self, chunks: list[Chunk]) -> str:
        """从文档片段构建格式化的上下文字符串，遵守 token 预算限制。

        排序策略：
        1. 表格优先（数值数据优先级最高）。
        2. 然后按 relevance_score 降序排列。

        依次追加片段，直到累计 token 数超出预算为止。
        """
        if not chunks:
            return "未提供参考材料。"

        # 排序：表格优先，然后按相关度得分降序
        sorted_chunks = sorted(
            chunks,
            key=lambda c: (
                0 if c.chunk_type == "table" else 1,
                -c.relevance_score,
            ),
        )

        parts: list[str] = []
        cumulative_tokens = 0

        for chunk in sorted_chunks:
            formatted = self.format_chunk_with_citation(chunk)
            chunk_tokens = estimate_tokens(formatted)

            if cumulative_tokens + chunk_tokens > self.max_tokens:
                # 跳过当前片段及后续所有片段
                break

            parts.append(formatted)
            cumulative_tokens += chunk_tokens

        if not parts:
            # 即使第一个片段也超出预算；保留截断版本
            first = sorted_chunks[0]
            formatted = self.format_chunk_with_citation(first)
            # 截断以适配预算（中文字符数约等于 token 数 × 2）
            max_chars = self.max_tokens * 2
            formatted = formatted[:max_chars] + "\n...（内容过长，已截断）"
            parts.append(formatted)

        return "\n\n---\n\n".join(parts)

    def format_chunk_with_citation(self, chunk: Chunk) -> str:
        """为片段添加引用头部，格式如 [第X页, Y条]。"""
        header_parts: list[str] = [f"第{chunk.source_page}页"]
        if chunk.clause_id:
            header_parts.append(f"{chunk.clause_id}条")

        header = ", ".join(header_parts)
        return f"[{header}]\n{chunk.content}"
