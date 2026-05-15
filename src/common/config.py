from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class AppConfig:
    """从 YAML 和环境变量加载的不可变应用配置。"""

    # 大语言模型
    llm_model: str = "Qwen/Qwen3.5-4B"
    llm_base_url: str = "https://api.siliconflow.cn/v1"
    llm_temperature: float = 0.3
    llm_max_retries: int = 1
    llm_timeout: int = 60
    llm_api_key: str = ""

    # 嵌入模型
    embedding_model: str = "BAAI/bge-m3"
    embedding_base_url: str = "https://api.siliconflow.cn/v1"
    embedding_dimension: int = 1024
    embedding_api_key: str = ""

    # 重排序模型
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    reranker_base_url: str = "https://api.siliconflow.cn/v1"
    reranker_api_key: str = ""

    # OCR（视觉模型）
    ocr_vision_model: str = "Qwen/Qwen3-VL-8B-Instruct"
    ocr_base_url: str = "https://api.siliconflow.cn/v1"
    ocr_api_key: str = ""
    ocr_max_retries: int = 3
    ocr_timeout: int = 120

    # 检索
    retrieval_vector_top_k: int = 10
    retrieval_bm25_top_k: int = 10
    retrieval_rrf_k: int = 60
    retrieval_relevance_threshold: float = 0.01

    # 自检
    self_check_confidence_refuse: float = 0.3
    self_check_confidence_low: float = 0.7
    self_check_number_match_strict: bool = True

    # 智能体
    agent_max_iterations: int = 5
    agent_global_timeout: int = 15
    agent_max_llm_calls: int = 8
    agent_default_path: str = "fast"
    agent_rule_only: bool = True

    # 文档导入
    ingestion_scanned_threshold: int = 50
    ingestion_ocr_engine: str = "siliconflow"
    ingestion_chunk_size: int = 500
    ingestion_chunk_overlap: int = 100
    ingestion_clause_chunk_size: int = 800

    # 日志
    logging_level: str = "INFO"
    logging_format: str = "json"
    logging_trace_dir: str = "./traces"

    # 路径
    path_index_dir: str = "./data/index"
    path_sample_dir: str = "./data/samples"


def _deep_merge(base: dict, override: dict) -> dict:
    """将 override 递归合并到 base 中。"""
    result = base.copy()
    for key, val in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(val, dict):
            result[key] = _deep_merge(result[key], val)
        else:
            result[key] = val
    return result


def _flatten_dict(d: dict, prefix: str = "") -> dict[str, Any]:
    """展平嵌套字典：{llm: {model: x}} → {'llm_model': x}"""
    items: dict[str, Any] = {}
    for k, v in d.items():
        new_key = f"{prefix}_{k}" if prefix else k
        if isinstance(v, dict):
            items.update(_flatten_dict(v, new_key))
        else:
            items[new_key] = v
    return items


def _load_env_overrides() -> dict:
    """读取模型相关的环境变量，转换为嵌套字典结构。

    支持共享 API 密钥 / 基础 URL 以及各组件独立覆盖。
    各组件的配置优先级高于共享配置。
    """
    shared_api_key = os.getenv("API_KEY") or os.getenv("SILICONFLOW_API_KEY", "")
    shared_base_url = os.getenv("BASE_URL", "https://api.siliconflow.cn/v1")

    result: dict[str, Any] = {}

    # ── 大语言模型 ─────────────────────────────────────────────────────
    llm_model = os.getenv("LLM_MODEL")
    llm_api_key = os.getenv("LLM_API_KEY") or shared_api_key
    llm_base_url = os.getenv("LLM_BASE_URL") or shared_base_url
    if llm_model:
        result.setdefault("llm", {})["model"] = llm_model
    if llm_api_key:
        result.setdefault("llm", {})["api_key"] = llm_api_key
    result.setdefault("llm", {})["base_url"] = llm_base_url

    # ── 嵌入模型 ─────────────────────────────────────────────────────
    emb_model = os.getenv("EMBEDDING_MODEL")
    emb_api_key = os.getenv("EMBEDDING_API_KEY") or shared_api_key
    emb_base_url = os.getenv("EMBEDDING_BASE_URL") or shared_base_url
    if emb_model:
        result.setdefault("embedding", {})["model"] = emb_model
    if emb_api_key:
        result.setdefault("embedding", {})["api_key"] = emb_api_key
    result.setdefault("embedding", {})["base_url"] = emb_base_url

    # ── 重排序模型 ───────────────────────────────────────────────────
    reranker_model = os.getenv("RERANKER_MODEL")
    reranker_api_key = os.getenv("RERANKER_API_KEY") or shared_api_key
    reranker_base_url = os.getenv("RERANKER_BASE_URL") or shared_base_url
    if reranker_model:
        result.setdefault("reranker", {})["model"] = reranker_model
    if reranker_api_key:
        result.setdefault("reranker", {})["api_key"] = reranker_api_key
    result.setdefault("reranker", {})["base_url"] = reranker_base_url

    # ── OCR 识别 ─────────────────────────────────────────────────────
    ocr_model = os.getenv("OCR_MODEL")
    ocr_api_key = os.getenv("OCR_API_KEY") or shared_api_key
    ocr_base_url = os.getenv("OCR_BASE_URL") or shared_base_url
    ocr_max_retries = os.getenv("OCR_MAX_RETRIES")
    ocr_timeout = os.getenv("OCR_TIMEOUT")
    if ocr_model:
        result.setdefault("ocr", {})["vision_model"] = ocr_model
    if ocr_api_key:
        result.setdefault("ocr", {})["api_key"] = ocr_api_key
    result.setdefault("ocr", {})["base_url"] = ocr_base_url
    if ocr_max_retries:
        result.setdefault("ocr", {})["max_retries"] = int(ocr_max_retries)
    if ocr_timeout:
        result.setdefault("ocr", {})["timeout"] = int(ocr_timeout)

    return result


def load_config(config_path: str = "config.yaml") -> AppConfig:
    """从 YAML 文件加载配置，并合并环境变量。

    优先级：环境变量 > 配置文件 > 默认值。
    """
    # 加载默认值
    defaults: dict[str, Any] = {}

    # 从 YAML 文件加载
    cfg_file: dict[str, Any] = {}
    path = Path(config_path)
    if path.exists():
        with open(path) as f:
            cfg_file = yaml.safe_load(f) or {}

    # 加载环境变量覆盖
    env_overrides = _load_env_overrides()

    # 合并：默认值 < yaml < 环境变量
    merged = _deep_merge(defaults, cfg_file)
    merged = _deep_merge(merged, env_overrides)

    # 展平字典并构建 dataclass 参数
    flat = _flatten_dict(merged)
    kwargs: dict[str, Any] = {}
    for fobj in AppConfig.__dataclass_fields__.values():
        key = fobj.name
        if key in flat:
            val = flat[key]
            # YAML 中布尔值的类型转换
            if fobj.type is bool and isinstance(val, str):
                val = val.lower() in ("true", "yes", "1")
            kwargs[key] = val

    return AppConfig(**kwargs)
