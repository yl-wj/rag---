
# 6个接口  健康状态 返回页面  发起提问   sse长连接  查看历史对话  清空历史对话
from pathlib import Path
import uuid
import uvicorn
from fastapi import FastAPI, BackgroundTasks, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field
from starlette.middleware.cors import CORSMiddleware
from app.core.logger import logger
from app.query_process.agent.state import create_query_default_state
from app.utils.path_util import PROJECT_ROOT

from app.utils.task_utils import *
from app.utils.sse_utils import create_sse_queue, SSEEvent, sse_generator
from app.clients.mongo_history_utils import *
from app.query_process.agent.main_graph import query_app


# 定义fastapi对象
app = FastAPI(title="query service", description="掌柜智库查询服务！")

# 跨域配置
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/health")
def get_health():
    return {"status": "healthy"}

@app.get("/chat.html")
def get_chat_page():
    page_path = PROJECT_ROOT / "app" / "query_process" / "page" / "chat.html"
    if not page_path.exists():
        raise HTTPException(status_code=404, detail="Chat page not found")
    return FileResponse(page_path)


class QueryRequest(BaseModel):
    query: str = Field(description="用户的问题")
    session_id : str = Field(None ,description="会话id")
    is_stream : bool = Field(False,description="是否流式返回")

def query_graph(query: str,session_id: str,is_stream: bool):
    # 初始化状态
    try:
        update_task_status(session_id,"processing",is_stream)
        state = create_query_default_state(
            # 状态里的字段名是 original_query，之前传成 query= 会导致用户问题在流程中被丢掉
            original_query=query,
            session_id=session_id,
            is_stream=is_stream,
        )
        query_app.invoke(state)

        update_task_status(session_id,"completed",is_stream)
        update_task_status(session_id,"completed",is_stream)
    except Exception as e:
        logger.exception(f"查询失败，会话id：{session_id}，错误信息：{str(e)}")
        update_task_status(session_id,"failed",is_stream)
        push_to_session(session_id,SSEEvent.ERROR,{"error":str(e)})


@app.post("/query")
def query(request: QueryRequest, background_tasks: BackgroundTasks):
    # 从数据库中获取会话状态
    session_id = request.session_id
    query = request.query
    is_stream = request.is_stream

    if is_stream:
        create_sse_queue(session_id)
        background_tasks.add_task(query_graph, query,session_id,is_stream)
        logger.info(f"添加任务到后台队列，会话id：{session_id}")
        return {
            "message":"任务已添加到后台队列,正在处理结果中",
            "session_id":session_id,
        }


    else:
        query_graph(query, session_id, is_stream)
        answer = get_task_result(session_id,"answer")
        logger.info(f"查询完成，会话id：{session_id}，开启了同步返回，返回答案：{answer}")
        return {
            "message":"处理完成",
            "session_id":session_id,
            "answer":answer,
            "done_list":[]
        }

@app.get("/stream/{session_id}")
def stream(session_id: str, request: Request):
    logger.info(f"创建长连接，会话id：{session_id}")
    return StreamingResponse(sse_generator(session_id,request),  media_type="text/event-stream")






#获取聊天记录
@app.get("/history/{session_id}")
def get_history(session_id: str,limit: int = 10):

    chats = get_recent_messages(session_id,limit)
    logger.info(f"获取聊天记录，会话id：{session_id}，返回记录数：{len(chats)}")
    return{
        "session_id":session_id,
        "items":chats,
    }

@app.delete("/history/{session_id}")
def delete_history(session_id: str):
    deleted_count = clear_history(session_id)
    logger.info(f"删除会话记录，会话id：{session_id}，删除记录数：{deleted_count}")
    return{
        "deleted_count":deleted_count,
        "message":"删除成功",
    }



if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8008)




