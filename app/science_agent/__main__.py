import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys

from .config import PROJECT_ROOT, Settings


def main():
    parser = argparse.ArgumentParser(description="独立的科学论文 RAG 与证据图谱")
    parser.add_argument("--data-dir", type=Path, help="独立数据目录；默认 output/science_agent/research")
    commands = parser.add_subparsers(dest="command", required=True)
    ingest = commands.add_parser("ingest", help="导入指定的单篇或多篇 PDF 文献")
    ingest.add_argument("--pdf", type=Path, nargs="+", required=True, help="要导入的 PDF 路径")
    ingest.add_argument("--kind", choices=["research_paper", "research_plan", "review"], default="research_paper")
    ingest.add_argument("--refresh", action="store_true", help="按当前解析与标注重建已存在的同一文献")
    ingest_mm = commands.add_parser("ingest-mars-mm", help="批量导入 MARS-MM 多模态论文子集（如 D:\\mars_mm_300）")
    ingest_mm.add_argument("--dataset-dir", type=Path, required=True, help="MARS-MM 数据集根目录")
    ingest_mm.add_argument("--limit", type=int, help="可选：限制导入篇数")
    ingest_mm.add_argument("--domain", help="可选：只导入指定 domain_id")
    ingest_mm.add_argument("--refresh", action="store_true", help="刷新已存在的论文")
    ingest_mm.add_argument("--replace", action="store_true", help="清空旧库后全量替换为该 MARS-MM 数据集")
    query = commands.add_parser("query", help="命令行科学问答")
    query.add_argument("question")
    query.add_argument("--mode", choices=["hybrid", "vector", "graph"], default="hybrid")
    query.add_argument("--paper-id", action="append")
    query.add_argument("--no-llm", action="store_true")
    query.add_argument("--output", type=Path, help="保存完整 JSON 回答与工具轨迹")
    serve = commands.add_parser("serve", help="启动独立论文工作台")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8010)
    commands.add_parser("stats", help="查看语料、图谱与向量规模")
    reindex = commands.add_parser("reindex", help="按当前向量后端原子重建索引")
    reindex.add_argument("--if-needed", action="store_true", help="仅在索引缺失、后端或模型变更时重建")
    export = commands.add_parser("export-graph", help="导出带来源的图谱 JSON")
    export.add_argument("--output", type=Path, default=PROJECT_ROOT / "output/science_agent/research/graph.json")
    mysql = commands.add_parser("mysql", help="启动、检查或停止独立 MySQL 实例")
    mysql.add_argument("action", choices=["start", "status", "stop"], default="start", nargs="?")
    args = parser.parse_args()
    settings = Settings.from_env()
    if args.data_dir:
        settings = replace(settings, data_dir=args.data_dir.expanduser().resolve())
    try:
        if args.command == "mysql":
            from .mysql_service import start_mysql, mysql_status, stop_mysql
            action = {"start": start_mysql, "status": mysql_status, "stop": stop_mysql}[args.action]
            print(json.dumps(action(settings), ensure_ascii=False, indent=2))
            return 0
        if args.command == "serve":
            import uvicorn
            from .api import create_app
            uvicorn.run(create_app(settings), host=args.host, port=args.port, workers=1)
            return 0
        from .store import ScienceStore
        store = ScienceStore(settings)
        if args.command == "ingest":
            from .ingest import CorpusImporter
            importer = CorpusImporter(store)
            result = importer.import_documents([{"path": path, "kind": args.kind} for path in args.pdf], args.refresh)
        elif args.command == "ingest-mars-mm":
            from .ingest import CorpusImporter
            importer = CorpusImporter(store)
            result = importer.import_mars_mm(args.dataset_dir, limit=args.limit, domain_id=args.domain, refresh=args.refresh, replace_existing=args.replace)
        elif args.command == "query":
            from .agent import ScientificAgent
            result = ScientificAgent(store).run(args.question, args.paper_id, args.mode, not args.no_llm)
            if args.output:
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
            print(result["answer"] or "当前证据不足，无法给出有来源的回答。")
            print("\n证据边界：")
            for item in result["boundary"]:
                print("- " + item)
            print(f"\n模式: {result['generation_mode']} | 工具: {result['tool_calls']}/{result['tool_budget']} | 耗时: {result['elapsed_ms']:.0f} ms")
            return 0
        elif args.command == "reindex":
            rebuilt = store.ensure_vectors(force=not args.if_needed)
            result = {"reindexed": rebuilt, **store.stats()}
        elif args.command == "export-graph":
            result = store.graph(limit=10000)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
            print(str(args.output))
            return 0
        else:
            result = store.stats()
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except Exception as error:
        message = str(error) if isinstance(error, (ValueError, FileNotFoundError)) else type(error).__name__
        print("操作未完成: " + message, file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
