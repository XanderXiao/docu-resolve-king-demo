"""文档问答智能体的评估脚本。"""

from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import requests

EVAL_DATASET_PATH = Path(__file__).parent.parent / "tests" / "eval_dataset.json"
RESULTS_DIR = Path(__file__).parent.parent / "results"
API_BASE_URL = "http://127.0.0.1:8000"


def load_dataset() -> list[dict]:
    """从 JSON 文件加载评估数据集。"""
    with open(EVAL_DATASET_PATH, encoding="utf-8") as f:
        return json.load(f)


def run_query(question: str, force_deep: bool = False) -> dict:
    """将查询发送到 API 并返回响应。"""
    resp = requests.post(
        f"{API_BASE_URL}/api/query",
        params={"question": question, "force_deep": force_deep},
        timeout=240,
    )
    resp.raise_for_status()
    return resp.json()


def check_page_hit(references: list[dict], expected_pages: list[int]) -> bool:
    """检查是否有引用页码匹配预期页码。"""
    if not expected_pages:
        return True  # 不可回答的问题不需要页码命中
    ref_pages = [r.get("page", 0) for r in references if r.get("page")]
    return any(p in expected_pages for p in ref_pages)


def check_refuse_correctness(result: dict, expected_pages: list[int]) -> bool:
    """检查拒绝行为是否符合预期。

    预期页码为空的问题应当被拒绝回答。
    有预期页码的问题不应当被拒绝回答。
    """
    is_refused = result.get("is_refused", False)
    should_refuse = len(expected_pages) == 0
    return is_refused == should_refuse


def evaluate_single(item: dict, force_deep: bool = False) -> dict:
    """评估单个问题并返回指标。"""
    question = item["question"]
    expected_pages = item.get("expected_page", [])

    start = time.time()
    try:
        result = run_query(question, force_deep=force_deep)
    except Exception as e:
        return {
            "id": item["id"],
            "question": question,
            "error": str(e),
            "latency_ms": round((time.time() - start) * 1000, 1),
            "page_hit": False,
            "refuse_correct": False,
        }

    latency_ms = round((time.time() - start) * 1000, 1)
    references = result.get("references", [])

    page_hit = check_page_hit(references, expected_pages)
    refuse_correct = check_refuse_correctness(result, expected_pages)

    return {
        "id": item["id"],
        "question": question,
        "type": item.get("type", "unknown"),
        "expected_page": expected_pages,
        "latency_ms": latency_ms,
        "page_hit": page_hit,
        "refuse_correct": refuse_correct,
        "is_refused": result.get("is_refused", False),
        "confidence": result.get("confidence", 0),
        "route": result.get("route", "unknown"),
        "check_status": result.get("check_status", "unknown"),
        "answer_preview": result.get("answer", "")[:200],
    }


def compute_metrics(results: list[dict]) -> dict:
    """计算聚合评估指标。"""
    total = len(results)
    if total == 0:
        return {}

    page_hits = sum(1 for r in results if r.get("page_hit", False))
    refuse_correct = sum(1 for r in results if r.get("refuse_correct", False))
    avg_latency = sum(r.get("latency_ms", 0) for r in results) / total

    # 拒绝准确率：在应当拒绝的问题中，有多少被正确拒绝
    should_refuse = [r for r in results if not r.get("expected_page")]
    should_not_refuse = [r for r in results if r.get("expected_page")]

    refuse_accuracy_count = sum(1 for r in should_refuse if r.get("refuse_correct", False))
    non_refuse_accuracy_count = sum(1 for r in should_not_refuse if r.get("refuse_correct", False))

    return {
        "total_questions": total,
        "page_hit_rate": round(page_hits / total, 3) if total else 0,
        "refuse_accuracy": round(
            (refuse_accuracy_count + non_refuse_accuracy_count) / total, 3
        ) if total else 0,
        "avg_latency_ms": round(avg_latency, 1),
        "page_hits": page_hits,
        "refuse_correct_count": refuse_correct,
        "should_refuse_count": len(should_refuse),
        "should_not_refuse_count": len(should_not_refuse),
    }


def run_evaluation(mode: str = "fast", baseline_path: str | None = None, regression: bool = False) -> None:
    """运行完整的评估套件并输出结果。"""
    dataset = load_dataset()
    force_deep = mode == "dual"

    print(f"正在评估 {len(dataset)} 个问题（mode={mode}）...")
    print("-" * 60)

    results: list[dict] = []
    for item in dataset:
        print(f"  [{item['id']}] {item['question'][:50]}...", end=" ", flush=True)
        result = evaluate_single(item, force_deep=force_deep)
        results.append(result)

        status = "通过" if result.get("page_hit") and result.get("refuse_correct") else "未通过"
        print(f"{status} ({result['latency_ms']:.0f}ms, route={result.get('route', '?')})")

    metrics = compute_metrics(results)

    # 打印报告
    print("\n" + "=" * 60)
    print("评估报告")
    print("=" * 60)
    print(f"问题总数:            {metrics['total_questions']}")
    print(f"页码命中率:          {metrics['page_hit_rate']:.1%}")
    print(f"拒绝准确率:          {metrics['refuse_accuracy']:.1%}")
    print(f"平均延迟:            {metrics['avg_latency_ms']:.0f}ms")
    print(f"页码命中数:          {metrics['page_hits']}/{metrics['total_questions']}")
    print(f"拒绝正确数:          {metrics['refuse_correct_count']}/{metrics['total_questions']}")
    print("=" * 60)

    # 逐题详情
    print("\n逐题详情:")
    for r in results:
        page_hit_mark = "命中" if r.get("page_hit") else "未命中"
        refuse_mark = "正确" if r.get("refuse_correct") else "错误"
        print(
            f"  {r['id']:4s} | {r['type']:14s} | {page_hit_mark:4s} | {refuse_mark:5s} | "
            f"{r['latency_ms']:7.0f}ms | {r.get('route', '?'):4s} | "
            f"{r.get('check_status', '?'):14s} | "
            f"{r.get('answer_preview', '')[:60]}"
        )

    # 回归对比
    if baseline_path and Path(baseline_path).exists():
        print(f"\n回归对比（基于 {baseline_path}）:")
        with open(baseline_path, encoding="utf-8") as f:
            baseline = json.load(f)
        baseline_metrics = baseline.get("metrics", {})

        for key in ["page_hit_rate", "refuse_accuracy", "avg_latency_ms"]:
            old = baseline_metrics.get(key, 0)
            new = metrics.get(key, 0)
            if key == "avg_latency_ms":
                diff = new - old
                symbol = "更慢" if diff > 0 else "更快"
            else:
                diff = new - old
                symbol = "+" if diff >= 0 else ""
            print(f"  {key:20s}: {old:.3f} -> {new:.3f} ({symbol}{diff:.3f})")

    # 保存结果
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d")
    output_path = RESULTS_DIR / f"eval_{timestamp}.json"

    output = {
        "timestamp": datetime.now().isoformat(),
        "mode": mode,
        "metrics": metrics,
        "results": results,
    }
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    print(f"\n结果已保存至 {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="评估文档问答智能体")
    parser.add_argument(
        "--mode",
        choices=["fast", "dual"],
        default="fast",
        help="评估模式：fast（单次推理）或 dual（强制走深度路径）",
    )
    parser.add_argument(
        "--baseline",
        type=str,
        default=None,
        help="用于回归对比的历史评估结果 JSON 文件路径",
    )
    parser.add_argument(
        "--regression",
        action="store_true",
        default=False,
        help="启用回归对比（需配合 --baseline 使用）",
    )
    args = parser.parse_args()

    run_evaluation(mode=args.mode, baseline_path=args.baseline, regression=args.regression)


if __name__ == "__main__":
    main()
