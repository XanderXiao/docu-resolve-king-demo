"""Demo script: run 5+ Q&A queries and capture results for video/screenshots."""

import json
import requests
import time

API = "http://127.0.0.1:8000"

QUERIES = [
    {
        "id": 1,
        "question": "键的尺寸公差应符合哪个标准的规定？",
        "category": "text_exact",
        "note": "文本精确查询",
    },
    {
        "id": 2,
        "question": "键槽宽度公差带是什么？",
        "category": "table_query",
        "note": "表格查询（必须含表格数据）",
    },
    {
        "id": 3,
        "question": "GBT 1568-2008 对键有哪些技术要求？",
        "category": "comprehensive",
        "note": "综合跨页查询",
    },
    {
        "id": 4,
        "question": "键的热处理硬度是多少？",
        "category": "unanswerable",
        "note": "不可回答问题（应拒答）",
    },
    {
        "id": 5,
        "question": "这个标准的编号和发布年份是什么？",
        "category": "metadata",
        "note": "元数据查询",
    },
    {
        "id": 6,
        "question": "公差要求有哪些？",
        "category": "fuzzy",
        "note": "模糊查询",
    },
]


def query_api(question: str) -> dict:
    resp = requests.post(f"{API}/api/query", params={"question": question}, timeout=240)
    return resp.json()


def print_result(q: dict, result: dict):
    print(f"\n{'='*70}")
    print(f"[Q{q['id']}] {q['note']} — {q['category']}")
    print(f"问题: {q['question']}")
    print(f"路由: {result.get('route', '?')} | 自检: {result.get('check_status', '?')}")
    print(f"置信度: {result.get('confidence', 0):.2f} | 耗时: {result.get('latency_ms', 0):.0f}ms")
    print(f"拒答: {result.get('is_refused', False)}")

    if result.get("is_refused"):
        print(f"拒绝原因: {result.get('refuse_reason', '')}")
    else:
        answer = result.get("answer", "")
        print(f"\n回答:\n{answer[:500]}")

    refs = result.get("references", [])
    if refs:
        print(f"\n引用 ({len(refs)} 条):")
        for r in refs[:3]:
            snippet = r.get("snippet", "")[:100]
            print(f"  第{r.get('page', '?')}页, {r.get('clause', '')}条: {snippet}")

    if result.get("trace", {}).get("self_check_reason"):
        print(f"自检详情: {result['trace']['self_check_reason'][:200]}")


if __name__ == "__main__":
    print(f"{'#'*70}")
    print(f"# Doc QA Agent Demo — {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"# API: {API}")
    print(f"# Index chunks: {requests.get(f'{API}/api/health').json().get('index_chunks')}")
    print(f"{'#'*70}")

    results = []
    for q in QUERIES:
        print(f"\n[{q['id']}/{len(QUERIES)}] 正在查询: {q['question'][:40]}...", flush=True)
        result = query_api(q["question"])
        results.append({"query": q, "result": result})
        print_result(q, result)
        time.sleep(1)

    # Summary
    print(f"\n\n{'='*70}")
    print("汇总统计")
    print(f"{'='*70}")
    total = len(results)
    refused = sum(1 for r in results if r["result"].get("is_refused"))
    fast = sum(1 for r in results if r["result"].get("route") == "fast")
    avg_ms = sum(r["result"].get("latency_ms", 0) for r in results) / total
    print(f"总查询数: {total}")
    print(f"拒答数: {refused}")
    print(f"快速路径: {fast} / {total}")
    print(f"平均延迟: {avg_ms:.0f}ms")

    # Save results
    with open("demo_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\n结果已保存至 demo_results.json")
