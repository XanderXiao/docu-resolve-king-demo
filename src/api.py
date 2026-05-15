"""FastAPI REST API，文档问答代理的后端接口。"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, HTTPException

from src.common.config import AppConfig, load_config
from src.common.logging import get_logger, setup_logging
from src.common.models import QAResponse, Reference

app = FastAPI(title="Doc QA Agent", version="0.1.0")

logger = get_logger("api")

# 懒加载初始化的组件
_components: dict[str, Any] = {}
_config: AppConfig | None = None


def _get_config() -> AppConfig:
    global _config
    if _config is None:
        _config = load_config()
        setup_logging(_config)
    return _config


def _get_components() -> dict[str, Any]:
    """在首次请求时懒加载初始化所有流水线组件。"""
    global _components
    if _components:
        return _components

    config = _get_config()
    logger.info("正在初始化流水线组件")

    # Shared LLM client for all components
    from src.common.llm_client import LLMClient

    llm_client = LLMClient(config)

    # 导入
    from src.ingestion.index_builder import IndexBuilder

    index_builder = IndexBuilder(config)
    index_builder.load_index()

    # 检索
    from src.retrieval.hybrid_retriever import HybridRetriever
    from src.retrieval.vector_store import VectorStore
    from src.retrieval.bm25_search import BM25Index

    vector_store = VectorStore(config)
    bm25_index = BM25Index(config)
    hybrid_retriever = HybridRetriever(vector_store, bm25_index, config)

    # 生成
    from src.generation.answer_generator import AnswerGenerator

    answer_generator = AnswerGenerator(config, llm_client=llm_client)

    # 自检
    from src.self_check.check_pipeline import SelfCheckPipeline

    self_check_pipeline = SelfCheckPipeline(config, llm_client=llm_client)

    # 快速路径
    from src.agent.pipeline_runner import PipelineRunner

    pipeline_runner = PipelineRunner(
        config=config,
        hybrid_retriever=hybrid_retriever,
        answer_generator=answer_generator,
        self_check_pipeline=self_check_pipeline,
    )

    # 深度路径
    from src.agent.react_agent import ReActAgent
    from src.agent.tool_registry import ToolRegistry, register_default_tools

    tool_registry = ToolRegistry()
    register_default_tools(tool_registry, hybrid_retriever, answer_generator, self_check_pipeline)
    react_agent = ReActAgent(config, tool_registry, llm_client=llm_client)

    # 路由器
    from src.agent.query_router import QueryRouter

    query_router = QueryRouter(config, llm_client=llm_client)

    _components = {
        "index_builder": index_builder,
        "vector_store": vector_store,
        "bm25_index": bm25_index,
        "hybrid_retriever": hybrid_retriever,
        "answer_generator": answer_generator,
        "self_check_pipeline": self_check_pipeline,
        "pipeline_runner": pipeline_runner,
        "tool_registry": tool_registry,
        "react_agent": react_agent,
        "query_router": query_router,
        "llm_client": llm_client,
    }

    logger.info("所有组件初始化完成")
    return _components


# ── 接口端点 ──────────────────────────────────────────────────────────────


@app.post("/api/query")
def api_query(
    question: str,
    pdf_path: Optional[str] = None,
    force_deep: bool = False,
) -> dict:
    """通过代理流水线处理一个问答查询。

    Input:
        question: str — 用户问题
        pdf_path: Optional[str] — PDF 路径（当前未使用）
        force_deep: bool — 是否强制使用深度路径

    Output:
        dict — QA 响应字典，含答案、引用、置信度、耗时详情
    """
    config = _get_config()
    metadata_path = Path(config.path_index_dir) / "metadata.json"
    if not metadata_path.exists():
        return {
            "answer": "",
            "references": [],
            "confidence": 0.0,
            "sufficiency": "insufficient",
            "route": "none",
            "check_status": "skipped",
            "trace": {"error": "索引不存在，请先上传 PDF 文档"},
            "latency_ms": 0,
            "is_refused": True,
            "refuse_reason": "索引不存在，请先上传 PDF 文档",
        }

    total_start = time.time()
    logger.info("query_start", question=question[:120], force_deep=force_deep, pdf_path=pdf_path)

    init_start = time.time()
    components = _get_components()
    init_ms = round((time.time() - init_start) * 1000, 1)

    query_router = components["query_router"]
    pipeline_runner = components["pipeline_runner"]
    react_agent = components["react_agent"]

    # ── Route decision ────────────────────────────────────────────────
    route_start = time.time()

    if force_deep:
        route = "deep"
        route_reason = "用户请求强制使用深度路径"
        route_ms = round((time.time() - route_start) * 1000, 1)
    else:
        decision = query_router.route(question)
        route = decision.path
        route_reason = decision.reason
        route_ms = round((time.time() - route_start) * 1000, 1)

    logger.info(
        "query_routed",
        question=question[:80],
        route=route,
        reason=route_reason,
        route_ms=route_ms,
    )

    # ── Execute pipeline ─────────────────────────────────────────────
    exec_start = time.time()

    if route == "fast":
        response: QAResponse = pipeline_runner.run(question)
    else:
        # Deep path: ReAct agent
        from src.common.models import AgentState

        state = AgentState(query=question, max_iterations=_get_config().agent_max_iterations)
        final_state = react_agent.run(question, state)

        response = QAResponse(
            answer=final_state.current_answer or "",
            references=[],
            confidence=0.0,
            sufficiency="sufficient" if final_state.current_answer else "insufficient",
            route="deep",
            check_status=final_state.check_result.status if final_state.check_result else "unknown",
            trace={
                "iterations": final_state.iterations,
                "thoughts": final_state.thought_history,
                "actions": [
                    {
                        "action": a.action,
                        "input": a.action_input,
                        "observation_preview": str(a.observation)[:200],
                    }
                    for a in final_state.action_history
                ],
            },
            latency_ms=0,
            is_refused=not bool(final_state.current_answer),
            refuse_reason="代理无法生成答案" if not final_state.current_answer else "",
        )

    exec_ms = round((time.time() - exec_start) * 1000, 1)
    total_ms = round((time.time() - total_start) * 1000, 1)

    response.latency_ms = total_ms
    response.trace["route_reason"] = route_reason
    response.trace["init_ms"] = init_ms
    response.trace["route_ms"] = route_ms
    response.trace["exec_ms"] = exec_ms

    logger.info(
        "query_done",
        question=question[:80],
        route=route,
        init_ms=init_ms,
        route_ms=route_ms,
        exec_ms=exec_ms,
        total_ms=total_ms,
        is_refused=response.is_refused,
        confidence=response.confidence,
        check_status=response.check_status,
        ref_count=len(response.references),
    )

    return _qa_response_to_dict(response)


@app.post("/api/ingest")
def api_ingest(pdf_path: str) -> dict:
    """导入 PDF 并构建搜索索引。"""
    components = _get_components()
    index_builder = components["index_builder"]

    if not Path(pdf_path).exists():
        raise HTTPException(status_code=404, detail=f"PDF 文件不存在: {pdf_path}")

    logger.info("ingest_start", pdf_path=pdf_path)
    stats = index_builder.build(pdf_path)

    if stats.get("chunks", 0) == 0:
        logger.warning("ingest_no_chunks", pdf_path=pdf_path, is_scanned=stats.get("is_scanned"),
                       text_blocks=stats.get("text_blocks"), tables=stats.get("tables"))

    # Reset components to reload new index.
    _components.clear()
    logger.info("ingest_done", **stats)

    return {"status": "ok", "stats": stats, "warning": "OCR 未识别到任何内容" if stats.get("chunks", 0) == 0 else None}


@app.get("/api/health")
def api_health() -> dict:
    """健康检查，附带索引状态。"""
    config = _get_config()
    metadata_path = Path(config.path_index_dir) / "metadata.json"

    chunk_count = 0
    if metadata_path.exists():
        import json

        with open(metadata_path) as f:
            meta = json.load(f)
        chunk_count = len(meta.get("chunks", []))

    return {"status": "ok", "index_chunks": chunk_count}


@app.get("/api/index_status")
def api_index_status() -> dict:
    """查询当前索引状态。"""
    config = _get_config()
    index_dir = Path(config.path_index_dir)
    metadata_path = index_dir / "metadata.json"

    if not metadata_path.exists():
        return {"has_index": False, "pdf_path": None, "pages": 0, "chunks": 0}

    import json

    with open(metadata_path) as f:
        meta = json.load(f)

    return {
        "has_index": True,
        "pdf_path": meta.get("pdf_path", ""),
        "pages": meta.get("total_pages", 0),
        "is_scanned": meta.get("is_scanned", False),
        "chunks": len(meta.get("chunks", [])),
    }


@app.post("/api/clear_index")
def api_clear_index() -> dict:
    """清除当前索引。"""
    config = _get_config()
    index_dir = Path(config.path_index_dir)

    for pattern in ("metadata.json", "bm25_index.pkl"):
        p = index_dir / pattern
        if p.exists():
            p.unlink()

    # 清除 Chroma 集合
    try:
        import chromadb

        client = chromadb.PersistentClient(path=str(index_dir))
        client.delete_collection("doc_qa")
    except Exception:
        pass

    # 重置组件，下次查询时重新加载
    _components.clear()

    return {"status": "ok", "message": "索引已清除"}


# ── 辅助函数 ────────────────────────────────────────────────────────────────


def _qa_response_to_dict(response: QAResponse) -> dict:
    """将 QAResponse 数据类转换为可 JSON 序列化的字典。"""
    return {
        "answer": response.answer,
        "references": [
            {"page": r.page, "clause": r.clause, "snippet": r.snippet} for r in response.references
        ],
        "confidence": response.confidence,
        "sufficiency": response.sufficiency,
        "route": response.route,
        "check_status": response.check_status,
        "trace": response.trace,
        "latency_ms": response.latency_ms,
        "is_refused": response.is_refused,
        "refuse_reason": response.refuse_reason,
    }
