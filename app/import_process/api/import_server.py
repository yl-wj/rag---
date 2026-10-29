"""Document import API with bounded uploads and observable background tasks."""

import uuid
from datetime import datetime
from pathlib import Path

import uvicorn
from fastapi import BackgroundTasks, FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.core.logger import logger
from app.import_process.agent.state import get_default_state
from app.utils.path_util import PROJECT_ROOT
from app.utils.task_utils import (
    add_done_task, add_running_task, get_done_task_list, get_running_task_list,
    get_task_result, get_task_status, set_task_result, update_task_status,
)

app = FastAPI(title="言陵智库 · 文档导入服务")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
app.mount("/assets", StaticFiles(directory=PROJECT_ROOT / "app/web/assets"), name="assets")
MAX_UPLOAD_BYTES = 100 * 1024 * 1024


@app.get("/health")
def get_health():
    return {"status": "healthy", "service": "import"}


@app.get("/")
@app.get("/import")
@app.get("/import.html")
def import_page():
    return FileResponse(PROJECT_ROOT / "app/import_process/page/import.html")


def run_import_graph(task_id: str, local_file_path: str, local_dir: str):
    try:
        update_task_status(task_id, "processing")
        from app.import_process.agent.main_graph import kb_import_app

        state = get_default_state()
        state.update(local_file_path=local_file_path, local_dir=local_dir, task_id=task_id)
        for event in kb_import_app.stream(state):
            for node_name in event:
                logger.info("Task {}: {} 已完成", task_id, node_name)
        update_task_status(task_id, "completed")
    except Exception as exc:
        logger.exception("文档导入失败，任务 {}", task_id)
        set_task_result(task_id, "error", str(exc) or "文档处理失败，请重试。")
        update_task_status(task_id, "failed")


@app.post("/upload")
async def upload_file(background_tasks: BackgroundTasks, files: list[UploadFile] = File(...)):
    if not 1 <= len(files) <= 20:
        raise HTTPException(status_code=400, detail="每次请选择 1 至 20 个文档。")
    prepared = []
    for file in files:
        filename = Path((file.filename or "").replace(chr(92), "/")).name
        suffix = Path(filename).suffix.lower()
        if not filename or suffix not in {".pdf", ".md"}:
            raise HTTPException(status_code=400, detail="仅支持 PDF 和 Markdown 文档。")
        filename = Path(filename).stem + suffix
        prepared.append((file, filename))

    base_dir = PROJECT_ROOT / "output" / datetime.now().strftime("%Y%m%d")
    staged = []
    try:
        for file, filename in prepared:
            task_id = str(uuid.uuid4())
            directory = base_dir / task_id
            directory.mkdir(parents=True, exist_ok=False)
            target = directory / filename
            staged.append((task_id, target))
            total = 0
            with target.open("wb") as buffer:
                while chunk := await file.read(1024 * 1024):
                    total += len(chunk)
                    if total > MAX_UPLOAD_BYTES:
                        raise HTTPException(status_code=413, detail="单个文档不能超过 100 MB。")
                    buffer.write(chunk)
            if total == 0:
                raise HTTPException(status_code=400, detail="不能上传空文档。")
    except Exception:
        for _, target in staged:
            target.unlink(missing_ok=True)
            target.parent.rmdir()
        raise
    finally:
        for file, _ in prepared:
            await file.close()

    for task_id, target in staged:
        update_task_status(task_id, "pending")
        add_running_task(task_id, "upload_file")
        add_done_task(task_id, "upload_file")
        background_tasks.add_task(run_import_graph, task_id, str(target), str(target.parent))
    return {"code": 200, "message": "文件上传完成，正在导入知识库。", "task_ids": [task_id for task_id, _ in staged]}


@app.get("/status/{task_id}")
def get_task_progress(task_id: str):
    status = get_task_status(task_id)
    if not status:
        raise HTTPException(status_code=404, detail="导入任务不存在，服务重启后请重新上传。")
    return {
        "code": 200, "task_id": task_id, "status": status,
        "done_list": get_done_task_list(task_id),
        "running_list": get_running_task_list(task_id),
        "error": get_task_result(task_id, "error"),
    }


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
