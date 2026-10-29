"""Query API. Run one worker: task state and SSE queues live in this process."""

import uuid

import uvicorn
from fastapi import BackgroundTasks, FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from app.core.logger import logger
from app.core.query_monitor import query_monitor
from app.query_process.agent.state import create_query_default_state
from app.utils.path_util import PROJECT_ROOT
from app.utils.sse_utils import SSEEvent, create_sse_queue, get_sse_queue, push_to_session, sse_generator
from app.utils.task_utils import (
    clear_task, get_done_task_list, get_task_result, set_task_result, update_task_status,
)

app = FastAPI(title="言陵智库 · 问答服务")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
app.mount("/assets", StaticFiles(directory=PROJECT_ROOT / "app/web/assets"), name="assets")


@app.get("/health")
def get_health():
    return {"status": "healthy", "service": "query"}


@app.get("/")
@app.get("/chat.html")
def get_chat_page():
    return FileResponse(PROJECT_ROOT / "app/query_process/page/chat.html")


@app.get("/monitor")
@app.get("/query_monitor.html")
def get_monitor_page():
    return FileResponse(PROJECT_ROOT / "app/query_process/page/query_monitor.html")


class QueryRequest(BaseModel):
    query: str = Field(min_length=1, max_length=12000, description="用户问题")
    session_id: str | None = Field(default=None, min_length=1, max_length=128, pattern=r"^[a-zA-Z0-9_-]+$")
    is_stream: bool = False

    @field_validator("query")
    @classmethod
    def query_not_blank(cls, value: str):
        if not value.strip():
            raise ValueError("请输入问题")
        return value.strip()


def query_graph(query: str, session_id: str, is_stream: bool, request_id: str):
    try:
        update_task_status(session_id, "processing", is_stream)
        # Health and static pages remain independent of model/database initialization.
        from app.query_process.agent.main_graph import query_app

        result = query_app.invoke(create_query_default_state(
            original_query=query, session_id=session_id, is_stream=is_stream,
        ))
        answer = result.get("answer", "")
        images = result.get("image_urls", [])
        set_task_result(session_id, "answer", answer)
        set_task_result(session_id, "image_urls", images)
        update_task_status(session_id, "completed", is_stream)
        query_monitor.finish(request_id, answer=answer)
        if is_stream:
            # Clarifications and text-only answers also need a final event.
            push_to_session(session_id, SSEEvent.FINAL, {
                "answer": answer, "image_urls": images, "status": "completed",
            })
    except Exception as exc:
        logger.exception("查询失败，会话 {}", session_id)
        error = str(exc) or "查询处理失败，请稍后重试。"
        set_task_result(session_id, "error", error)
        update_task_status(session_id, "failed", is_stream)
        query_monitor.finish(request_id, error=error)
        if is_stream:
            push_to_session(session_id, SSEEvent.ERROR, {"error": error})
    finally:
        if is_stream:
            push_to_session(session_id, SSEEvent.CLOSE, {})


@app.post("/query")
def query(request: QueryRequest, background_tasks: BackgroundTasks):
    session_id = request.session_id or f"sess-{uuid.uuid4()}"
    request_id = query_monitor.start(session_id, request.query)
    if request_id is None:
        raise HTTPException(status_code=409, detail="当前会话正在生成回答，请等待完成后再提问。")
    clear_task(session_id)
    update_task_status(session_id, "pending")
    if request.is_stream:
        create_sse_queue(session_id)
        background_tasks.add_task(query_graph, request.query, session_id, True, request_id)
        return {"message": "任务已开始", "session_id": session_id, "request_id": request_id}
    query_graph(request.query, session_id, False, request_id)
    error = get_task_result(session_id, "error")
    if error:
        raise HTTPException(status_code=500, detail=error)
    return {
        "message": "处理完成", "session_id": session_id, "request_id": request_id,
        "answer": get_task_result(session_id, "answer"),
        "image_urls": get_task_result(session_id, "image_urls", []),
        "done_list": get_done_task_list(session_id),
    }


@app.get("/stream/{session_id}")
def stream(session_id: str, request: Request):
    if get_sse_queue(session_id) is None:
        raise HTTPException(status_code=404, detail="会话流已结束，请重新提问。")
    return StreamingResponse(sse_generator(session_id, request), media_type="text/event-stream", headers={
        "Cache-Control": "no-cache", "X-Accel-Buffering": "no",
    })


@app.get("/query/monitor/recent")
def get_recent_queries(limit: int = Query(default=200, ge=1, le=200)):
    return query_monitor.recent(limit)


@app.get("/query/monitor/{request_id}")
def get_query_detail(request_id: str):
    item = query_monitor.get(request_id)
    if item is None:
        raise HTTPException(status_code=404, detail="查询记录不存在，可能已过期或服务已重启。")
    return item


@app.get("/history/{session_id}")
def get_history(session_id: str, limit: int = Query(default=10, ge=1, le=100)):
    from app.clients.mongo_history_utils import get_recent_messages
    return {"session_id": session_id, "items": get_recent_messages(session_id, limit)}


@app.delete("/history/{session_id}")
def delete_history(session_id: str):
    from app.clients.mongo_history_utils import clear_history
    return {"deleted_count": clear_history(session_id), "message": "删除成功"}


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8008)
