"""Report generation (report.json + summary.md) and baseline comparison."""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import statistics
import subprocess
from typing import Any

from app.science_agent.config import PROJECT_ROOT
from .models import SuiteResult


def _git_fingerprint() -> dict[str, Any]:
    def _run(args: list[str]) -> str:
        try:
            res = subprocess.run(["git", *args], cwd=str(PROJECT_ROOT), capture_output=True, text=True, timeout=5)
            return res.stdout.strip() if res.returncode == 0 else ""
        except Exception:
            return ""

    return {
        "commit": _run(["rev-parse", "--short", "HEAD"]),
        "branch": _run(["rev-parse", "--abbrev-ref", "HEAD"]),
        "dirty": bool(_run(["status", "--porcelain"])),
    }


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((p / 100.0) * (len(ordered) - 1)))))
    return round(ordered[idx], 2)


def build_report(profile: str, suites: list[SuiteResult], total_elapsed_ms: float) -> dict[str, Any]:
    all_tasks = [t for s in suites for t in s.tasks]
    total_tasks = len(all_tasks)
    passed_tasks = sum(1 for t in all_tasks if t.passed)
    all_checks = [c for t in all_tasks for c in t.checks]
    passed_checks = sum(1 for c in all_checks if c.passed)
    failure_layers = Counter(t.first_failure_layer for t in all_tasks if not t.passed and t.first_failure_layer)
    latencies = [t.elapsed_ms for t in all_tasks]

    mars_suite = next((s for s in suites if s.suite == "mars_retrieval"), None)
    return {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "profile": profile,
        "git": _git_fingerprint(),
        "summary": {
            "suites_total": len(suites),
            "suites_passed": sum(1 for s in suites if s.passed == s.total and s.total > 0),
            "tasks_total": total_tasks,
            "tasks_passed": passed_tasks,
            "task_pass_rate": round(passed_tasks / total_tasks, 4) if total_tasks else 0.0,
            "checks_total": len(all_checks),
            "checks_passed": passed_checks,
            "check_pass_rate": round(passed_checks / len(all_checks), 4) if all_checks else 0.0,
            "total_elapsed_ms": round(total_elapsed_ms, 2),
            "task_latency_p50_ms": round(statistics.median(latencies), 2) if latencies else 0.0,
            "task_latency_p95_ms": _percentile(latencies, 95),
            "failure_layers": dict(failure_layers),
            "mars_target_paper_recall": (mars_suite.extra.get("target_paper_recall") if mars_suite else None),
            "gate_passed": total_tasks > 0 and passed_tasks == total_tasks,
        },
        "suites": [s.to_dict() for s in suites],
    }


def render_markdown(report: dict[str, Any]) -> str:
    s = report["summary"]
    lines = [
        "# Science Agent 本地端到端 Harness 评测报告",
        "",
        f"- **Profile**: `{report['profile']}` | **时间 (UTC)**: `{report['created_at']}`",
        f"- **门禁状态**: `{'PASS' if s['gate_passed'] else 'FAIL'}` | **总任务**: **{s['tasks_passed']}/{s['tasks_total']} ({s['task_pass_rate'] * 100:.2f}%)** | **总断言**: **{s['checks_passed']}/{s['checks_total']} ({s['check_pass_rate'] * 100:.2f}%)**",
        f"- **总耗时**: `{s['total_elapsed_ms'] / 1000:.2f} s` | **单任务 P50 / P95**: `{s['task_latency_p50_ms']:.1f} ms` / `{s['task_latency_p95_ms']:.1f} ms`",
    ]
    if s.get("mars_target_paper_recall") is not None:
        lines.append(f"- **MARS-MM 13 领域目标论文召回率**: **{s['mars_target_paper_recall'] * 100:.2f}%**")
    if s.get("failure_layers"):
        layers_str = ", ".join(f"`{k}`={v}" for k, v in sorted(s["failure_layers"].items()))
        lines.append(f"- **失败层级分布**: {layers_str}")

    lines.extend([
        "",
        "## 一、分套件总览",
        "",
        "| 套件 | 通过/总数 | 通过率 | 耗时 (s) | 说明 |",
        "| :--- | :---: | :---: | :---: | :--- |",
    ])
    for suite in report["suites"]:
        lines.append(
            f"| `{suite['suite']}` | {suite['passed']}/{suite['total']} | {suite['pass_rate'] * 100:.1f}% | "
            f"{suite['elapsed_ms'] / 1000:.2f} | {suite['description']} |"
        )

    mars = next((x for x in report["suites"] if x["suite"] == "mars_retrieval"), None)
    if mars and mars.get("extra", {}).get("by_domain_recall"):
        lines.extend([
            "",
            "## 二、MARS-MM 13 领域检索召回明细",
            "",
            "| 领域 (`domain_id`) | 命中/样本 | 目标论文召回率 |",
            "| :--- | :---: | :---: |",
        ])
        for dom, info in mars["extra"]["by_domain_recall"].items():
            lines.append(f"| `{dom}` | {info['hits']}/{info['total']} | {info['recall'] * 100:.1f}% |")

    failed_tasks = [t for suite in report["suites"] for t in suite["tasks"] if not t["passed"]]
    lines.extend(["", "## 三、失败根因定位", ""])
    if not failed_tasks:
        lines.append("全部任务与断言均通过，无失败项。")
    else:
        for t in failed_tasks:
            lines.append(f"- **`{t['task_id']}`**（`{t['suite']}` / `{t['first_failure_layer']}`）：{t['first_failure_detail']}")

    lines.extend([
        "",
        "---",
        "> 注：本地 Harness 针对真实 MySQL 310 篇语料 + BGE-M3 1024 维向量 + 9 节点 LangGraph Agent + FastAPI 接口执行；多模态 VLM 账本测试使用契约桩与故障注入，不消耗外部收费 API。",
    ])
    return "\n".join(lines) + "\n"


def save_report(report: dict[str, Any], output_dir: Path) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "report.json"
    md_path = output_dir / "summary.md"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(render_markdown(report), encoding="utf-8")
    return json_path, md_path


def compare_reports(before_path: Path, after_path: Path) -> dict[str, Any]:
    before = json.loads(before_path.read_text(encoding="utf-8"))
    after = json.loads(after_path.read_text(encoding="utf-8"))
    b_map = {t["task_id"]: t["passed"] for s in before["suites"] for t in s["tasks"]}
    a_map = {t["task_id"]: t["passed"] for s in after["suites"] for t in s["tasks"]}
    regressions = sorted(tid for tid in b_map if b_map[tid] and tid in a_map and not a_map[tid])
    improvements = sorted(tid for tid in b_map if not b_map[tid] and tid in a_map and a_map[tid])
    return {
        "before_pass_rate": before["summary"]["task_pass_rate"],
        "after_pass_rate": after["summary"]["task_pass_rate"],
        "regressions": regressions,
        "improvements": improvements,
    }
