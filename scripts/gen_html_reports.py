"""Generate HTML reports for demo screenshots."""
import json
from pathlib import Path

OUTDIR = Path(__file__).parent.parent / "demo_screenshots"


def gen_eval_report():
    """Load eval results and generate an HTML report."""
    results_file = Path(__file__).parent.parent / "results" / "eval_20260515.json"
    if not results_file.exists():
        print("No eval results found")
        return
    data = json.loads(results_file.read_text())
    metrics = data.get("metrics", {})
    results = data.get("results", [])

    rows = []
    for r in results:
        hit = "✅" if r.get("page_hit") else "❌"
        ref = "✅" if r.get("refuse_correct") else "❌"
        answer = r.get("answer_preview", "")[:80]
        rows.append(
            f"<tr><td>{r['id']}</td><td>{r['type']}</td><td>{r['question'][:40]}</td>"
            f"<td>{hit}</td><td>{ref}</td><td>{r.get('route','?')}</td>"
            f"<td>{r.get('latency_ms',0):.0f}ms</td><td>{answer}</td></tr>"
        )

    html = f"""
    <html><head><meta charset="utf-8"><title>评估报告</title>
    <style>
      body {{ font-family: monospace; margin: 20px; background: #1e1e1e; color: #d4d4d4; }}
      h1 {{ color: #569cd6; }} h2 {{ color: #4ec9b0; }}
      table {{ border-collapse: collapse; width: 100%; }}
      th, td {{ border: 1px solid #555; padding: 6px 10px; text-align: left; }}
      th {{ background: #2d2d2d; color: #569cd6; }}
      .pass {{ color: #6a9955; }} .fail {{ color: #f44747; }}
      .metric {{ color: #ce9178; font-weight: bold; }}
    </style></head><body>
    <h1>评估报告 — {data.get('timestamp','N/A')}</h1>
    <h2>汇总指标</h2>
    <p>
      问题总数: <span class="metric">{metrics.get('total_questions',0)}</span> &nbsp;
      页码命中率: <span class="metric">{metrics.get('page_hit_rate',0):.1%}</span> &nbsp;
      拒绝准确率: <span class="metric">{metrics.get('refuse_accuracy',0):.1%}</span> &nbsp;
      平均延迟: <span class="metric">{metrics.get('avg_latency_ms',0):.0f}ms</span>
    </p>
    <h2>逐题详情</h2>
    <table>
    <tr><th>ID</th><th>类型</th><th>问题</th><th>页码命中</th><th>拒绝正确</th><th>路由</th><th>延迟</th><th>回答预览</th></tr>
    {"".join(rows)}
    </table>
    </body></html>
    """
    (OUTDIR / "eval_report.html").write_text(html, encoding="utf-8")
    print(f"Saved: eval_report.html")


def gen_test_report():
    """Generate a test summary HTML from the known test results."""
    tests = [
        ("test_chunker.py", 12, "条款分块、父子关系、表格处理"),
        ("test_pdf_detector.py", 10, "PDF 类型检测、阈值边界"),
        ("test_rule_checker.py", 14, "5 项规则校验、置信度"),
        ("test_query_router.py", 11, "路由模式匹配、优先级"),
        ("test_guardrail.py", 14, "迭代限制、超时、预算"),
        ("test_hybrid_retriever.py", 7, "RRF 融合评分"),
        ("test_self_check_pipeline.py", 8, "规则+事实核查流水线"),
        ("test_e2e_pipeline.py", 8, "上下文构建、引用、序列化"),
    ]
    total = sum(t[1] for t in tests)
    rows = []
    for name, count, desc in tests:
        rows.append(
            f"<tr><td>{name}</td><td class='pass'>{count} passed</td><td>{desc}</td></tr>"
        )

    html = f"""
    <html><head><meta charset="utf-8"><title>测试报告</title>
    <style>
      body {{ font-family: monospace; margin: 20px; background: #1e1e1e; color: #d4d4d4; }}
      h1 {{ color: #569cd6; }} h2 {{ color: #4ec9b0; }}
      table {{ border-collapse: collapse; width: 100%; }}
      th, td {{ border: 1px solid #555; padding: 6px 10px; text-align: left; }}
      th {{ background: #2d2d2d; color: #569cd6; }}
      .pass {{ color: #6a9955; }} .fail {{ color: #f44747; }}
    </style></head><body>
    <h1>单元测试报告</h1>
    <p>总计: <span style="color:#6a9955;font-weight:bold">{total} passed</span>, 0 failed, 1 warning</p>
    <h2>按模块统计</h2>
    <table>
    <tr><th>测试文件</th><th>结果</th><th>覆盖范围</th></tr>
    {"".join(rows)}
    </table>
    </body></html>
    """
    (OUTDIR / "test_report.html").write_text(html, encoding="utf-8")
    print(f"Saved: test_report.html")


def gen_ingestion_report():
    """Generate an ingestion result HTML."""
    meta_file = Path(__file__).parent.parent / "data" / "index" / "metadata.json"
    if not meta_file.exists():
        print("No ingestion metadata found")
        return
    meta = json.loads(meta_file.read_text())
    chunks = meta.get("chunks", [])

    # Show chunk type distribution
    type_counts = {}
    for c in chunks:
        t = c.get("chunk_type", "unknown")
        type_counts[t] = type_counts.get(t, 0) + 1

    type_lines = []
    for t, count in sorted(type_counts.items()):
        type_lines.append(f"<li>{t}: {count}</li>")

    # Show first 8 chunk previews
    preview_rows = []
    for c in chunks[:8]:
        preview = c.get("content_preview", "")[:120].replace("\n", "<br>")
        preview_rows.append(
            f"<tr><td>{c.get('chunk_id','')}</td><td>{c.get('chunk_type','')}</td>"
            f"<td>第{c.get('source_page','?')}页</td>"
            f"<td>{c.get('clause_id','')}</td><td>{preview}</td></tr>"
        )

    html = f"""
    <html><head><meta charset="utf-8"><title>PDF 解析结果</title>
    <style>
      body {{ font-family: monospace; margin: 20px; background: #1e1e1e; color: #d4d4d4; }}
      h1 {{ color: #569cd6; }} h2 {{ color: #4ec9b0; }}
      table {{ border-collapse: collapse; width: 100%; }}
      th, td {{ border: 1px solid #555; padding: 6px 10px; text-align: left; }}
      th {{ background: #2d2d2d; color: #569cd6; }}
      .metric {{ color: #ce9178; font-weight: bold; }}
      ul {{ list-style: none; padding: 0; }}
      li {{ padding: 2px 0; }}
    </style></head><body>
    <h1>PDF 解析结果</h1>
    <p>
      文档: <span class="metric">{Path(meta.get('pdf_path','')).name}</span><br>
      页数: <span class="metric">{meta.get('total_pages',0)}</span> &nbsp;
      分块数: <span class="metric">{len(chunks)}</span> &nbsp;
      类型: <span class="metric">{'扫描件' if meta.get('is_scanned') else '可搜索 PDF'}</span>
    </p>
    <h2>分块类型分布</h2>
    <ul>{"".join(type_lines)}</ul>
    <h2>分块预览（前 8 条）</h2>
    <table>
    <tr><th>ID</th><th>类型</th><th>页码</th><th>条款</th><th>内容预览</th></tr>
    {"".join(preview_rows)}
    </table>
    </body></html>
    """
    (OUTDIR / "ingestion_report.html").write_text(html, encoding="utf-8")
    print(f"Saved: ingestion_report.html")


if __name__ == "__main__":
    OUTDIR.mkdir(parents=True, exist_ok=True)
    gen_eval_report()
    gen_test_report()
    gen_ingestion_report()
