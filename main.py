"""Application entry point: preflight, FastAPI + Gradio launch."""

from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

import uvicorn
from dotenv import load_dotenv

from src.common.config import AppConfig, load_config
from src.common.logging import get_logger, setup_logging

FASTAPI_PORT = 8000
GRADIO_PORT = 7860


def preflight_checks(config: AppConfig) -> None:
    """Validate environment and connectivity before startup."""
    logger = get_logger("preflight")

    # Check API key
    if not config.llm_api_key:
        logger.error("API_KEY (or LLM_API_KEY) is not set")
        sys.exit(1)
    logger.info("API key found")

    # Ensure index directory exists
    index_dir = Path(config.path_index_dir)
    index_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Index directory ready: %s", index_dir)


def launch_fastapi(config: AppConfig) -> None:
    """Start FastAPI server in the current thread (meant for a background thread)."""
    from src.api import app

    uvicorn.run(
        app,
        host="0.0.0.0",
        port=FASTAPI_PORT,
        log_level="warning",
    )


def launch_gradio(config: AppConfig) -> None:
    """Start Gradio UI in the main thread."""
    from src.ui import launch_ui

    launch_ui(config, api_url=f"http://127.0.0.1:{FASTAPI_PORT}", port=GRADIO_PORT)


def main() -> None:
    """Application bootstrap sequence."""
    load_dotenv()
    config = load_config()
    setup_logging(config)

    logger = get_logger("main")
    logger.info("Starting Doc QA Agent")

    # Preflight
    preflight_checks(config)

    # Launch FastAPI in a background thread
    api_thread = threading.Thread(target=launch_fastapi, args=(config,), daemon=True)
    api_thread.start()

    # Wait briefly for FastAPI to initialize
    time.sleep(2)

    # Print startup info
    logger.info("=" * 60)
    logger.info("Doc QA Agent is running")
    logger.info("FastAPI: http://0.0.0.0:%d", FASTAPI_PORT)
    logger.info("Swagger: http://0.0.0.0:%d/docs", FASTAPI_PORT)
    logger.info("Gradio:  http://0.0.0.0:%d", GRADIO_PORT)
    logger.info("=" * 60)
    print(f"\n  FastAPI: http://0.0.0.0:{FASTAPI_PORT}")
    print(f"  Swagger: http://0.0.0.0:{FASTAPI_PORT}/docs")
    print(f"  Gradio:  http://0.0.0.0:{GRADIO_PORT}\n")

    # Launch Gradio in the main thread (blocking)
    launch_gradio(config)


if __name__ == "__main__":
    main()
