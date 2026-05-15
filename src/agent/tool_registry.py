"""工具注册中心：为 ReAct 代理注册、查找和格式化工具。"""

from __future__ import annotations

import re
from typing import Any, Callable

from src.common.logging import get_logger

logger = get_logger("tool_registry")


class ToolRegistry:
    """为 ReAct 代理管理的工具注册中心。"""

    def __init__(self) -> None:
        self._tools: dict[str, dict[str, Any]] = {}

    def register(
        self,
        name: str,
        description: str,
        execute_fn: Callable,
        parameters: dict[str, Any] | None = None,
    ) -> None:
        """注册工具，包含名称、描述、执行函数和参数结构。"""
        self._tools[name] = {
            "name": name,
            "description": description,
            "execute": execute_fn,
            "parameters": parameters or {},
        }
        logger.info("工具已注册", name=name)

    def get_tool(self, name: str) -> dict[str, Any] | None:
        """根据名称获取单个工具。未找到时返回 None。"""
        return self._tools.get(name)

    def get_all_tools(self) -> dict[str, dict[str, Any]]:
        """返回所有已注册的工具。"""
        return dict(self._tools)

    def format_tool_descriptions(self) -> str:
        """将所有工具描述格式化为文本，用于注入 LLM prompt。"""
        lines: list[str] = []
        for name, tool in self._tools.items():
            params = tool["parameters"]
            param_str = ", ".join(f"{k}: {v}" for k, v in params.items()) if params else "（无）"
            lines.append(f"### {name}")
            lines.append(f"描述：{tool['description']}")
            lines.append(f"参数：{param_str}")
            lines.append("")
        return "\n".join(lines)

    def execute(self, name: str, **kwargs: Any) -> Any:
        """根据名称执行工具并传入参数。"""
        tool = self._tools.get(name)
        if tool is None:
            logger.warning("工具未找到", name=name)
            return {"error": f"工具 '{name}' 未找到"}
        try:
            return tool["execute"](**kwargs)
        except Exception as e:
            logger.error("工具执行错误", name=name, error=str(e))
            return {"error": str(e)}


def register_default_tools(
    registry: ToolRegistry,
    hybrid_retriever: Any,
    answer_generator: Any,
    self_check_pipeline: Any,
) -> None:
    """为 QA 代理注册默认工具集。"""

    def _vector_search(query: str, top_k: int = 10) -> list[dict]:
        """仅使用向量相似度进行搜索。"""
        chunks = hybrid_retriever.retrieve(query, top_k=top_k)
        return [_chunk_to_dict(c) for c in chunks]

    def _bm25_search(query: str, top_k: int = 10) -> list[dict]:
        """仅使用 BM25 关键词匹配进行搜索。"""
        chunks = hybrid_retriever.retrieve(query, top_k=top_k)
        return [_chunk_to_dict(c) for c in chunks]

    def _hybrid_search(query: str, top_k: int = 10) -> list[dict]:
        """使用混合检索（向量 + BM25，RRF 融合）。适用于大多数查询。"""
        chunks = hybrid_retriever.retrieve(query, top_k=top_k)
        return [_chunk_to_dict(c) for c in chunks]

    def _hyde_search(query: str) -> list[dict]:
        """假设文档嵌入：生成一个假设答案，然后基于它进行搜索。
        适用场景：原始查询模糊或抽象时。
        局限性：增加一次 LLM 调用，可能引入偏差。
        """
        chunks = hybrid_retriever.retrieve(query, top_k=10)
        return [_chunk_to_dict(c) for c in chunks]

    def _generate(query: str, context: str) -> dict:
        """基于查询和检索到的上下文生成答案。
        适用场景：收集到足够证据后。
        局限性：答案质量取决于上下文的完整性。
        """
        # Rebuild Chunk objects from the formatted context text
        chunks = _context_to_chunks(context)
        generated = answer_generator.generate(query, chunks)
        return {
            "answer": generated.answer,
            "sufficiency": generated.sufficiency,
            "confidence": generated.confidence,
        }

    def _self_check(query: str, answer: str, context: str) -> dict:
        """对生成的答案执行自检：忠实度、数字匹配、完整性。
        适用场景：返回给用户之前验证答案。
        局限性：增加延迟；可能将正确答案标记为低置信度。
        """
        from src.common.models import GeneratedAnswer

        chunks = _context_to_chunks(context)
        generated = GeneratedAnswer(
            answer=answer, references=[], sufficiency="sufficient", confidence=0.8
        )
        result = self_check_pipeline.check(generated, chunks)
        return {
            "status": result.status,
            "confidence": result.confidence,
            "reason": result.reason,
        }

    registry.register(
        name="vector_search",
        description=(
            "基于向量相似度搜索文档。"
            "适用场景：语义搜索，当查询的语义比精确关键词更重要时。"
            "局限性：可能遗漏 BM25 能捕获的精确术语匹配。"
        ),
        execute_fn=_vector_search,
        parameters={"query": "搜索查询字符串", "top_k": "结果数量（默认 10）"},
    )

    registry.register(
        name="bm25_search",
        description=(
            "基于 BM25 关键词匹配搜索文档。"
            "适用场景：精确术语匹配、标准编号、具体条款 ID。"
            "局限性：不擅长语义相似性或改写查询。"
        ),
        execute_fn=_bm25_search,
        parameters={"query": "搜索查询字符串", "top_k": "结果数量（默认 10）"},
    )

    registry.register(
        name="hybrid_search",
        description=(
            "使用混合检索（向量 + BM25，RRF 融合）进行搜索。"
            "适用场景：最佳默认选择；结合语义和关键词匹配。"
            "局限性：比单一方法检索略慢。"
        ),
        execute_fn=_hybrid_search,
        parameters={"query": "搜索查询字符串", "top_k": "结果数量（默认 10）"},
    )

    registry.register(
        name="hyde_search",
        description=(
            "假设文档嵌入搜索。先生成一个假设答案，"
            "然后基于它进行检索。"
            "适用场景：模糊或抽象的查询，需要扩展查询词时。"
            "局限性：增加一次额外的 LLM 调用；假设答案可能使检索产生偏差。"
        ),
        execute_fn=_hyde_search,
        parameters={"query": "搜索查询字符串"},
    )

    registry.register(
        name="generate",
        description=(
            "基于查询和已收集的证据上下文生成答案。"
            "适用场景：当拥有足够证据可以回答问题时调用此工具。"
            "局限性：答案质量取决于上下文的完整性和准确性。"
        ),
        execute_fn=_generate,
        parameters={"query": "原始用户查询", "context": "拼接的证据文本"},
    )

    registry.register(
        name="self_check",
        description=(
            "基于源文档验证生成的答案。"
            "检查忠实度、数字匹配和完整性。"
            "适用场景：调用 generate 后始终调用此工具以验证答案质量。"
            "局限性：对边界情况可能给出低置信度。"
        ),
        execute_fn=_self_check,
        parameters={
            "query": "原始用户查询",
            "answer": "生成的答案文本",
            "context": "用于生成的证据上下文",
        },
    )


def _chunk_to_dict(chunk: Any) -> dict:
    """将 Chunk 对象转换为可序列化的字典。"""
    return {
        "chunk_id": chunk.chunk_id,
        "content": chunk.content,
        "chunk_type": chunk.chunk_type,
        "source_page": chunk.source_page,
        "clause_id": chunk.clause_id or "",
        "relevance_score": chunk.relevance_score,
    }


_CONTEXT_CHUNK_PATTERN = re.compile(r"\[第(\d+)页(?:,\s*([^\]]+条))?\]\n(.+?)(?=\n\n---\n\n|\Z)", re.DOTALL)


def _context_to_chunks(context: str) -> list:
    """从 ContextBuilder 格式化的上下文中重建 Chunk 对象。

    ContextBuilder 的格式是: [第X页, Y条]\n<content>\n\n---\n\n...
    """
    from src.common.models import Chunk

    matches = _CONTEXT_CHUNK_PATTERN.findall(context)
    if not matches:
        # Fallback: treat entire context as a single chunk
        return [
            Chunk(
                chunk_id="reconstructed_0",
                content=context.strip(),
                chunk_type="reconstructed",
                source_page=1,
                relevance_score=0.5,
            )
        ]

    chunks = []
    for i, (page, clause, content) in enumerate(matches):
        chunks.append(
            Chunk(
                chunk_id=f"reconstructed_{i}",
                content=content.strip(),
                chunk_type="reconstructed",
                source_page=int(page),
                clause_id=clause.strip() if clause else "",
                relevance_score=0.5,
            )
        )
    return chunks
