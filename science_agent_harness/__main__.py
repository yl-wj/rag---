"""CLI entrypoint for Science Agent Local Harness."""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
from time import perf_counter

from app.science_agent.agent import ScientificAgent
from app.science_agent.config import PROJECT_ROOT, Settings
from app.science_agent.mysql_service import mysql_status, start_mysql, stop_mysql
from app.science_agent.store import ScienceStore

from .report import build_report, compare_reports, save_report
from .suites import (
    PROFILES,
    SUITE_REGISTRY,
    run_api_e2e,
    run_audit_security,
    run_live_vlm_e2e,
    run_mars_retrieval,
    run_multimodal_gate,
    run_seed_regression,
    run_storage_integrity,
    run_unit_and_mysql_regressions,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Science Agent 本地端到端 Harness 评测工具")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="查看全部可用套件与 profile")

    run_p = sub.add_parser("run", help="运行本地 Harness 评测")
    run_p.add_argument("--profile", choices=list(PROFILES.keys()), default="local")
    run_p.add_argument("--suite", action="append", choices=list(SUITE_REGISTRY.keys()), help="仅运行指定套件")
    run_p.add_argument("--per-domain", type=int, default=3, help="MARS-MM 13 领域每域抽样篇数（默认 3）")
    run_p.add_argument("--output", type=Path, help="输出报告目录")
    run_p.add_argument("--keep-mysql", action="store_true", help="如果本次自动启动了 MySQL，结束后保持运行")

    cmp_p = sub.add_parser("compare", help="对比两次评测报告")
    cmp_p.add_argument("before", type=Path)
    cmp_p.add_argument("after", type=Path)

    args = parser.parse_args()

    if args.command == "list":
        print(json.dumps({"profiles": PROFILES, "suites": SUITE_REGISTRY}, ensure_ascii=False, indent=2))
        return 0

    if args.command == "compare":
        diff = compare_reports(args.before, args.after)
        print(json.dumps(diff, ensure_ascii=False, indent=2))
        return 0 if not diff["regressions"] else 1

    selected = args.suite or PROFILES[args.profile]
    settings = Settings.from_env()
    started_mysql = False
    if settings.storage_backend == "mysql":
        st = mysql_status(settings)
        if not st.get("ready"):
            print("[harness] Starting dedicated science_agent MySQL...", flush=True)
            start_mysql(settings)
            started_mysql = True

    t_all = perf_counter()
    results = []
    try:
        store = ScienceStore(settings)
        agent = ScientificAgent(store)
        for name in selected:
            print(f"[harness] Running suite: {name} ...", flush=True)
            if name == "storage_integrity":
                res = run_storage_integrity(store, settings)
            elif name == "seed_regression":
                res = run_seed_regression(agent)
            elif name == "mars_retrieval":
                res = run_mars_retrieval(store, settings, agent, per_domain=args.per_domain)
            elif name == "multimodal_gate":
                res = run_multimodal_gate(store, settings)
            elif name == "audit_security":
                res = run_audit_security(agent)
            elif name == "api_e2e":
                res = run_api_e2e(settings)
            elif name == "unit_and_mysql_regressions":
                res = run_unit_and_mysql_regressions()
            elif name == "live_vlm_e2e":
                res = run_live_vlm_e2e(store, settings, agent)
            else:
                raise ValueError(f"Unknown suite: {name}")
            results.append(res)
            print(
                f"[harness] Done {name}: {res.passed}/{res.total} ({res.pass_rate * 100:.1f}%) in {res.elapsed_ms / 1000:.2f}s",
                flush=True,
            )
    finally:
        if started_mysql and not args.keep_mysql:
            print("[harness] Gracefully stopping dedicated MySQL...", flush=True)
            stop_mysql(settings)

    report = build_report(args.profile if not args.suite else "custom", results, (perf_counter() - t_all) * 1000)
    run_tag = datetime.now().strftime("local-%Y%m%d-%H%M%S")
    out_dir = args.output or (PROJECT_ROOT / "output/science_agent/harness" / run_tag)
    json_path, md_path = save_report(report, out_dir)
    s = report["summary"]
    print(
        f"\n[harness] SUMMARY: tasks={s['tasks_passed']}/{s['tasks_total']} ({s['task_pass_rate'] * 100:.2f}%), "
        f"checks={s['checks_passed']}/{s['checks_total']} ({s['check_pass_rate'] * 100:.2f}%), "
        f"gate={'PASS' if s['gate_passed'] else 'FAIL'}",
        flush=True,
    )
    print(f"[harness] JSON: {json_path}", flush=True)
    print(f"[harness] MD:   {md_path}", flush=True)
    return 0 if s["gate_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
