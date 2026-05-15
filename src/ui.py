"""文档问答代理的 Gradio Web 界面。"""

from __future__ import annotations

import json
from pathlib import Path

import gradio as gr
import requests

from src.common.config import AppConfig

EXAMPLE_QUESTIONS = [
    "这份文档的主要内容是什么？",
    "文档中有哪些关键技术指标？",
    "文档的适用范围是什么？",
    "文档中提到了哪些标准或规范？",
]

EXAMPLE_QUESTIONS_GBT = [
    "键的尺寸公差应符合哪个标准的规定？",
    "键槽宽度公差带是什么？",
    "GBT 1568-2008 对键有哪些技术要求？",
    "这个标准的编号和发布年份是什么？",
    "键的热处理硬度是多少？",
    "公差要求有哪些？",
]


def _query_api(question: str, force_deep: bool, api_url: str) -> dict:
    """向 FastAPI 后端发送查询并返回响应结果。"""
    resp = requests.post(
        f"{api_url}/api/query",
        params={"question": question, "force_deep": force_deep},
        timeout=240,
    )
    resp.raise_for_status()
    return resp.json()


def _ingest_pdf(pdf_path: str, api_url: str) -> str:
    """通过 API 导入 PDF 并返回状态消息。"""
    resp = requests.post(
        f"{api_url}/api/ingest",
        params={"pdf_path": pdf_path},
        timeout=600,
    )
    resp.raise_for_status()
    data = resp.json()
    stats = data.get("stats", {})
    return (
        f"导入完成。\n"
        f"- 页数: {stats.get('pages', 'N/A')}\n"
        f"- 分块数: {stats.get('chunks', 'N/A')}\n"
        f"- 表格数: {stats.get('tables', 'N/A')}\n"
        f"- 是否扫描件: {stats.get('is_scanned', 'N/A')}\n"
        f"- 分块类型: {stats.get('chunk_types', {})}"
    )


def _get_index_status(api_url: str) -> dict:
    """获取当前索引状态。"""
    try:
        resp = requests.get(f"{api_url}/api/index_status", timeout=5)
        resp.raise_for_status()
        return resp.json()
    except requests.RequestException:
        return {"has_index": False, "pdf_path": None, "pages": 0, "chunks": 0}


def _clear_index(api_url: str) -> str:
    """清除当前索引。"""
    try:
        resp = requests.post(f"{api_url}/api/clear_index", timeout=5)
        resp.raise_for_status()
        return "索引已清除。"
    except requests.RequestException as e:
        return f"清除错误: {e}"


def _format_index_status(status: dict) -> str:
    if not status.get("has_index"):
        return "**当前状态:** 未加载文档\n\n请先上传 PDF 文件以开始问答。"
    pdf_name = Path(status.get("pdf_path", "")).name
    return (
        f"**当前文档:** {pdf_name}\n\n"
        f"- 页数: {status.get('pages', 'N/A')}\n"
        f"- 分块数: {status.get('chunks', 'N/A')}\n"
        f"- 类型: {'扫描件' if status.get('is_scanned') else '可搜索 PDF'}"
    )


def _handle_query(question: str, force_deep: bool, api_url: str) -> tuple[str, str, str]:
    """处理查询并返回 (答案, 引用, 追踪) 以供界面显示。"""
    if not question.strip():
        return "请输入问题。", "", ""

    # Check if index exists
    status = _get_index_status(api_url)
    if not status.get("has_index"):
        return "请先上传 PDF 文档后再进行问答。", "", ""

    try:
        result = _query_api(question, force_deep, api_url)
    except requests.RequestException as e:
        return f"错误: {e}", "", ""

    # 答案
    if result.get("is_refused"):
        answer_text = f"拒绝回答: {result.get('refuse_reason', '未提供原因')}"
    else:
        answer_text = result.get("answer", "未生成答案。")

    # 元数据信息行
    meta_line = (
        f"置信度: {result.get('confidence', 0):.2f} | "
        f"充分性: {result.get('sufficiency', 'N/A')} | "
        f"路径: {result.get('route', 'N/A')} | "
        f"检查: {result.get('check_status', 'N/A')} | "
        f"延迟: {result.get('latency_ms', 0):.0f}ms"
    )
    answer_display = f"{answer_text}\n\n---\n{meta_line}"

    # 引用
    refs = result.get("references", [])
    if refs:
        citation_lines = []
        for i, ref in enumerate(refs, 1):
            citation_lines.append(
                f"[{i}] 第 {ref['page']} 页"
                f"{', 条款 ' + ref.get('clause', '') if ref.get('clause') else ''}"
                f": {ref.get('snippet', '')[:100]}"
            )
        citations = "\n".join(citation_lines)
    else:
        citations = "无可用引用。"

    # 追踪
    trace = result.get("trace", {})
    trace_text = json.dumps(trace, ensure_ascii=False, indent=2) if trace else "无追踪数据。"

    return answer_display, citations, trace_text


def _handle_pdf_upload(pdf_file, api_url: str) -> tuple[str, str]:
    """处理上传的 PDF 文件并返回 (解析信息, 索引状态)。"""
    if pdf_file is None:
        return "未上传文件。", _format_index_status({"has_index": False})

    pdf_path = str(Path(pdf_file).resolve())
    try:
        ingest_msg = _ingest_pdf(pdf_path, api_url)
        status = _get_index_status(api_url)
        return ingest_msg, _format_index_status(status)
    except requests.RequestException as e:
        return f"导入错误: {e}", _format_index_status({"has_index": False})


def _handle_clear_index(api_url: str) -> tuple[str, str]:
    """清除索引并返回更新后的状态。"""
    msg = _clear_index(api_url)
    status = _get_index_status(api_url)
    return msg, _format_index_status(status)


def _on_load(api_url: str) -> str:
    """页面加载时检查索引状态。"""
    status = _get_index_status(api_url)
    return _format_index_status(status)


def launch_ui(config: AppConfig, api_url: str = "http://127.0.0.1:8000", port: int = 7860) -> None:
    """构建并启动 Gradio 界面。"""
    with gr.Blocks(title="文档问答代理", theme=gr.themes.Soft()) as demo:
        gr.Markdown("# 文档问答代理\n上传 PDF 文档后进行提问。")

        with gr.Row():
            # 左侧栏：PDF 上传与信息
            with gr.Column(scale=1):
                gr.Markdown("### 文档管理")
                pdf_upload = gr.File(label="上传 PDF", file_types=[".pdf"], type="filepath")
                ingest_info = gr.Textbox(
                    label="导入信息",
                    lines=6,
                    interactive=False,
                    placeholder="上传 PDF 后查看导入信息...",
                )
                index_status = gr.Markdown(_format_index_status({"has_index": False}))
                clear_index_btn = gr.Button("清除索引", variant="stop", size="sm")

            # 右侧栏：问答
            with gr.Column(scale=2):
                gr.Markdown("### 提问")
                question_input = gr.Textbox(
                    label="问题",
                    placeholder="输入关于文档的问题...",
                    lines=2,
                )
                force_deep = gr.Checkbox(label="强制使用深度路径", value=False)

                with gr.Row():
                    submit_btn = gr.Button("提交", variant="primary")
                    clear_btn = gr.Button("清除")

                # 示例问题按钮
                gr.Markdown("### 示例问题")
                example_btns = []
                for q in EXAMPLE_QUESTIONS:
                    btn = gr.Button(q, size="sm")
                    example_btns.append(btn)

                # 答案显示
                answer_output = gr.Textbox(label="答案", lines=8, interactive=False)
                citation_output = gr.Textbox(label="引用", lines=5, interactive=False)

        # 可折叠的追踪面板
        with gr.Accordion("代理推理追踪", open=False):
            trace_output = gr.Textbox(label="追踪", lines=10, interactive=False)

        # 绑定事件
        submit_btn.click(
            fn=lambda q, fd: _handle_query(q, fd, api_url),
            inputs=[question_input, force_deep],
            outputs=[answer_output, citation_output, trace_output],
        )

        for btn in example_btns:
            btn.click(
                fn=lambda q=btn.value: q,
                inputs=[],
                outputs=[question_input],
            )

        clear_btn.click(
            fn=lambda: ("", "", ""),
            inputs=[],
            outputs=[answer_output, citation_output, trace_output],
        )

        pdf_upload.change(
            fn=lambda f: _handle_pdf_upload(f, api_url),
            inputs=[pdf_upload],
            outputs=[ingest_info, index_status],
        )

        clear_index_btn.click(
            fn=lambda: _handle_clear_index(api_url),
            inputs=[],
            outputs=[ingest_info, index_status],
        )

        # 页面加载时检查索引状态
        demo.load(
            fn=lambda: _on_load(api_url),
            inputs=[],
            outputs=[index_status],
        )

    demo.launch(server_name="0.0.0.0", server_port=port, share=False)
