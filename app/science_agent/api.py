"""Independent local science API. Run exactly one worker (bounded local corpus)."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager, closing
from pathlib import Path
import threading
import uuid

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator
from typing import Literal

from .agent import ScientificAgent
from .config import Settings
from .ingest import CorpusImporter
from .multimodal import analyze_single_asset, resolve_asset_file
from .store import ScienceStore, dumps


class QueryRequest(BaseModel):
    query: str = Field(min_length=1, max_length=6000)
    paper_ids: list[str] | None = Field(default=None, max_length=500)
    domain_id: str | None = Field(default=None, max_length=80)
    mode: Literal["hybrid", "vector", "graph"] = "hybrid"
    use_llm: bool = True
    use_vlm: bool = True

    @field_validator("query")
    @classmethod
    def nonblank(cls, value):
        if not value.strip():
            raise ValueError("请输入科学问题")
        return value.strip()


class AnalyzeAssetRequest(BaseModel):
    question: str = Field(default="", max_length=1000)
    force: bool = False


class ImportJobs:
    def __init__(self, store):
        self.store = store
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="science-import")
        self.jobs = {}
        self.lock = threading.Lock()

    def submit(self, specs):
        with self.lock:
            if any(item["status"] in {"queued", "running"} for item in self.jobs.values()):
                raise ValueError("已有导入任务正在进行，请完成后再导入")
            if len(self.jobs) >= 100:
                self.jobs.pop(next(iter(self.jobs)))
            job_id = "import_" + uuid.uuid4().hex
            self.jobs[job_id] = {"job_id": job_id, "status": "queued"}
        self.executor.submit(self._execute, job_id, specs)
        return job_id

    def _execute(self, job_id, specs):
        with self.lock:
            self.jobs[job_id]["status"] = "running"
        try:
            result = CorpusImporter(self.store).import_documents(specs)
            with self.lock:
                self.jobs[job_id].update(status="completed", result=result)
        except Exception as error:
            message = str(error) if isinstance(error, ValueError) else f"导入失败（{type(error).__name__}）"
            with self.lock:
                self.jobs[job_id].update(status="failed", error=message)
        finally:
            for spec in specs:
                Path(spec["path"]).unlink(missing_ok=True)

    def get(self, job_id):
        with self.lock:
            return dict(self.jobs[job_id]) if job_id in self.jobs else None


def create_app(settings: Settings | None = None):
    settings = settings or Settings.from_env()
    store = ScienceStore(settings)
    agent = ScientificAgent(store)
    imports = ImportJobs(store)

    @asynccontextmanager
    async def lifespan(application):
        yield
        imports.executor.shutdown(wait=True, cancel_futures=False)

    app = FastAPI(title="科学论文 RAG · Evidence Lab", version="0.1.0", lifespan=lifespan)
    app.state.store = store
    app.state.agent = agent
    app.state.imports = imports
    web = Path(__file__).parent / "web"
    app.mount("/assets", StaticFiles(directory=web), name="science-assets")

    @app.get("/")
    def page():
        return FileResponse(web / "index.html")

    @app.get("/health")
    def health():
        return {"status": "healthy", "service": "science-agent", "version": "0.1.0"}

    @app.get("/api/stats")
    def stats():
        return store.stats()

    @app.get("/api/papers")
    def papers(domain_id: str | None = Query(default=None)):
        return {"items": store.list_papers(domain_id=domain_id)}

    @app.get("/api/papers/{paper_id}/file")
    def source(paper_id: str):
        paper = store.get_paper(paper_id)
        if paper is None:
            raise HTTPException(404, "论文文件不存在")
        path = settings.data_dir / "papers" / (paper_id + ".pdf")
        if not path.is_file():
            ext_path = paper.get("metadata", {}).get("external_pdf_path") or ""
            candidate = Path(ext_path) if ext_path else None
            if candidate and candidate.is_file() and candidate.suffix.lower() == ".pdf":
                path = candidate
            else:
                raise HTTPException(404, "论文文件不存在")
        return FileResponse(path, media_type="application/pdf", filename=paper["source_name"], content_disposition_type="inline")

    @app.get("/api/papers/{paper_id}/assets")
    def paper_assets(paper_id: str):
        if store.get_paper(paper_id) is None:
            raise HTTPException(404, "论文不存在")
        items = store.list_assets(paper_id=paper_id, limit=100)
        for item in items:
            item["image_url"] = None if item.get("kind") == "table" else f"/api/papers/{paper_id}/assets/{item['id']}/image"
            item["source_url"] = f"/api/papers/{paper_id}/file#page={item['page']}"
        return {"items": items}

    @app.get("/api/papers/{paper_id}/assets/{asset_id:path}/image")
    def asset_image(paper_id: str, asset_id: str):
        rows = store.get_assets([asset_id])
        if not rows or rows[0]["paper_id"] != paper_id:
            raise HTTPException(404, "图像资产不存在")
        img_file = resolve_asset_file(rows[0], settings.data_dir)
        if img_file is None:
            raise HTTPException(404, "图像文件缺失")
        return FileResponse(img_file)

    @app.post("/api/papers/{paper_id}/assets/{asset_id:path}/analyze")
    def analyze_asset(paper_id: str, asset_id: str, request: AnalyzeAssetRequest):
        rows = store.get_assets([asset_id])
        if not rows or rows[0]["paper_id"] != paper_id:
            raise HTTPException(404, "图像资产不存在")
        asset = rows[0]
        if asset.get("vlm_summary") and not request.force and not request.question.strip():
            return {"asset_id": asset_id, "summary": asset["vlm_summary"], "cached": True}
        try:
            summary = analyze_single_asset(settings, asset, request.question.strip())
        except ValueError as error:
            raise HTTPException(400, str(error)) from error
        except FileNotFoundError as error:
            raise HTTPException(404, str(error)) from error
        except Exception as error:
            raise HTTPException(502, f"服务器 Qwen 读图请求未完成（{type(error).__name__}）") from error
        if not request.question.strip():
            store.update_asset_vlm_summary(asset_id, summary)
        return {"asset_id": asset_id, "summary": summary, "cached": False}

    @app.get("/api/evidence/{evidence_id}")
    def evidence(evidence_id: str):
        rows = store.get_evidence([evidence_id])
        if not rows:
            raise HTTPException(404, "证据不存在")
        item = rows[0]
        by_ev, _ = store.get_assets_for_evidence([evidence_id])
        linked = by_ev.get(evidence_id, [])
        for asset in linked:
            asset["image_url"] = None if asset.get("kind") == "table" else f"/api/papers/{asset['paper_id']}/assets/{asset['id']}/image"
        item["assets"] = linked
        return item

    @app.get("/api/graph")
    def graph(
        paper_ids: list[str] | None = Query(default=None),
        domain_id: str | None = Query(default=None),
        limit: int = Query(default=180, ge=10, le=800),
        trajectory_limit: int = Query(default=60, ge=10, le=300),
    ):
        scoped_ids = paper_ids
        if not scoped_ids and domain_id:
            scoped_ids = [p["id"] for p in store.list_papers(domain_id=domain_id)]
            if not scoped_ids:
                return {"nodes": [], "edges": [], "trajectories": [], "truncated": False, "total_nodes": 0, "total_trajectories": 0}
        return store.graph(scoped_ids, limit=limit, trajectory_limit=trajectory_limit)

    @app.post("/api/query")
    def query(request: QueryRequest):
        try:
            return agent.run(request.query, request.paper_ids, request.mode, request.use_llm, request.use_vlm, request.domain_id)
        except ValueError as error:
            raise HTTPException(400, str(error)) from error

    @app.post("/api/query/stream")
    def query_stream(request: QueryRequest):
        def events():
            yield "event: ready\ndata: {}\n\n"
            try:
                with closing(agent.stream(request.query, request.paper_ids, request.mode, request.use_llm, request.use_vlm, request.domain_id)) as stream:
                    for event in stream:
                        yield f"event: {event['event']}\ndata: {dumps(event['data'])}\n\n"
            except Exception as error:
                message = str(error) if isinstance(error, ValueError) else f"问答未完成（{type(error).__name__}）"
                yield "event: error\ndata: " + dumps({"error": message}) + "\n\n"
        return StreamingResponse(events(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    @app.get("/api/runs/{run_id}")
    def run_record(run_id: str):
        result = store.get_run(run_id)
        if result is None:
            raise HTTPException(404, "查询记录不存在，或已超出最近 200 条保留范围")
        return result

    @app.post("/api/import", status_code=202)
    async def upload(files: list[UploadFile] = File(...), kind: Literal["research_paper", "research_plan", "review"] = Form("research_paper")):
        if not 1 <= len(files) <= 5:
            raise HTTPException(400, "每次支持 1 至 5 个 PDF")
        specs = []
        upload_dir = settings.data_dir / "uploads"
        upload_dir.mkdir(parents=True, exist_ok=True)
        try:
            for uploaded in files:
                name = Path((uploaded.filename or "").replace("\\", "/")).name
                if Path(name).suffix.lower() != ".pdf":
                    raise ValueError("目前只支持 PDF 文献")
                target = upload_dir / (uuid.uuid4().hex + ".pdf")
                specs.append({"path": target, "source_name": name, "kind": kind})
                size = 0
                with target.open("wb") as output:
                    while data := await uploaded.read(1024 * 1024):
                        size += len(data)
                        if size > settings.max_upload_bytes:
                            raise ValueError("单个 PDF 不能超过 30 MB")
                        output.write(data)
                if not size:
                    raise ValueError("不能导入空文件")
            job_id = imports.submit(specs)
            return {"job_id": job_id, "status": "queued"}
        except ValueError as error:
            for spec in specs:
                Path(spec["path"]).unlink(missing_ok=True)
            raise HTTPException(400, str(error)) from error
        finally:
            for uploaded in files:
                await uploaded.close()

    @app.get("/api/import/{job_id}")
    def import_status(job_id: str):
        job = imports.get(job_id)
        if job is None:
            raise HTTPException(404, "导入任务不存在；任务进度在服务重启后清空，已入库数据仍保留")
        return job

    return app
