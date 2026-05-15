from __future__ import annotations

import logging
import sys

import structlog

from src.common.config import AppConfig


def setup_logging(config: AppConfig) -> None:
    """配置 structlog，使用 JSON 输出并注入 trace_id。"""
    log_level = getattr(logging, config.logging_level.upper(), logging.INFO)

    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.StackInfoRenderer(),
            structlog.dev.set_exc_info,
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.processors.JSONRenderer() if config.logging_format == "json"
            else structlog.dev.ConsoleRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(log_level),
        context_class=dict,
        logger_factory=structlog.PrintLoggerFactory(),
        cache_logger_on_first_use=True,
    )

    # 抑制噪声较大的第三方日志
    logging.getLogger("chromadb").setLevel(logging.WARNING)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)


def get_logger(name: str = "") -> structlog.BoundLogger:
    """获取 structlog 日志实例。"""
    return structlog.get_logger(name)
