from __future__ import annotations

import os
import re
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Literal, Optional


# ── 文本块 ──────────────────────────────────────────────────────────────────

@dataclass
class Chunk:
    """一段带有元数据的提取文档内容。"""
    chunk_id: str
    content: str
    chunk_type: Literal["clause", "paragraph", "table", "metadata"]
    source_page: int
    parent_id: Optional[str] = None
    children_ids: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    clause_id: Optional[str] = None
    clause_level: Optional[int] = None
    relevance_score: float = 0.0


# ── PDF 检测 ──────────────────────────────────────────────────────────────

@dataclass
class PDFTypeInfo:
    is_scanned: Optional[bool]
    total_pages: int = 0
    avg_chars_per_page: float = 0.0
    confidence: float = 0.0


# ── 评分 / 检索 ───────────────────────────────────────────────────────────

@dataclass
class ScoredChunk:
    chunk_id: str
    score: float
    source: Literal["vector", "bm25", "rrf"] = "rrf"
    metadata: dict[str, Any] = field(default_factory=dict)
    content: str = ""


# ── 生成 ─────────────────────────────────────────────────────────────────

@dataclass
class Reference:
    page: int
    clause: str = ""
    snippet: str = ""


@dataclass
class GeneratedAnswer:
    answer: str
    references: list[Reference] = field(default_factory=list)
    sufficiency: Literal["sufficient", "partial", "insufficient"] = "insufficient"
    confidence: float = 0.0
    thinking: str = ""


# ── 自检 ─────────────────────────────────────────────────────────────────

@dataclass
class CheckResult:
    should_refuse: bool = False
    issues: list[str] = field(default_factory=list)
    confidence: float = 1.0
    top_retrieval_score: float = 0.0


@dataclass
class FaithfulnessResult:
    faithful: bool
    ungrounded_statements: list[str] = field(default_factory=list)
    confidence: float = 0.0


@dataclass
class FinalCheckResult:
    status: Literal["passed", "low_confidence", "refused"]
    confidence: float = 0.0
    reason: str = ""
    rule_check: Optional[CheckResult] = None
    faithfulness_check: Optional[FaithfulnessResult] = None


# ── 路由 ─────────────────────────────────────────────────────────────────

@dataclass
class RouteDecision:
    path: Literal["fast", "deep"]
    confidence: float = 0.0
    reason: str = ""


# ── Agent 状态 ───────────────────────────────────────────────────────────

@dataclass
class ActionRecord:
    action: str
    action_input: Any
    observation: Any
    iteration: int


@dataclass
class AgentState:
    query: str
    iterations: int = 0
    max_iterations: int = 5
    collected_evidence: list[Chunk] = field(default_factory=list)
    thought_history: list[str] = field(default_factory=list)
    action_history: list[ActionRecord] = field(default_factory=list)
    current_answer: Optional[str] = None
    check_result: Optional[FinalCheckResult] = None
    forced_termination: bool = False
    elapsed_seconds: float = 0.0
    start_time: float = field(default_factory=time.time)


# ── 护栏 ──────────────────────────────────────────────────────────────────

@dataclass
class GuardrailAction:
    action: Literal["continue", "force_output", "force_refuse", "fallback_to_pipeline", "inject_hint"] = "continue"
    reason: str = ""
    hint: str = ""


# ── QA 响应 ──────────────────────────────────────────────────────────────

@dataclass
class QAResponse:
    answer: str
    references: list[Reference] = field(default_factory=list)
    confidence: float = 0.0
    sufficiency: str = "insufficient"
    route: Literal["fast", "deep"] = "fast"
    check_status: str = "unknown"
    trace: dict[str, Any] = field(default_factory=dict)
    latency_ms: float = 0.0
    is_refused: bool = False
    refuse_reason: str = ""


# ── LLM 调用入参/出参 ──────────────────────────────────────────────

@dataclass
class LLMCallInput:
    """Unified LLM call input parameters."""
    operation: str  # caller identifier, e.g. "answer_generate", "faithfulness_check"
    model: str
    messages: list[dict[str, str]]
    temperature: float = 0.3
    max_tokens: int = 2000
    timeout: int = 60
    max_retries: int = 1


@dataclass
class LLMCallOutput:
    """Unified LLM call output with timing and usage."""
    content: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    latency_ms: float = 0.0
    success: bool = True
    error: str = ""


# ── 辅助函数 ─────────────────────────────────────────────────────────────

def generate_chunk_id(page: int, ctype: str, index: int) -> str:
    return f"chunk_p{page}_{ctype}_{index}"


def generate_trace_id() -> str:
    return f"q-{time.strftime('%Y%m%d')}-{uuid.uuid4().hex[:8]}"


def estimate_tokens(text: str) -> int:
    """中文文本的粗略 token 估算。"""
    return max(1, len(text) // 2)
