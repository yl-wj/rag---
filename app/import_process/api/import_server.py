import os
import shutil
import uuid
from typing import List, Dict, Any
from datetime import datetime
import uvicorn
# 第三方库
from fastapi import FastAPI, UploadFile, File, BackgroundTasks, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
# 项目内部工具/配置/客户端
from app.clients.minio_utils import get_minio_client
from app.utils.path_util import PROJECT_ROOT
from app.utils.task_utils import (
    add_running_task,
    add_done_task,
    get_done_task_list,
    get_running_task_list,
    update_task_status,
    get_task_status,
)
from app.import_process.agent.state import get_default_state
from app.import_process.agent.main_graph import kb_import_app  # LangGraph全流程编译实例
from app.core.logger import logger  # 项目统一日志工具

# 初始化FastAPI应用实例
# 标题和描述会在Swagger文档(http://ip:port/docs)中展示
app = FastAPI(
    title="File Import Service",
    description="Web service for uploading files to Knowledge Base (PDF/MD → 解析 → 切分 → 向量化 → Milvus入库)"
)

# 跨域中间件配置：解决前端调用后端接口的跨域限制
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # 允许所有前端域名访问（生产环境建议指定具体域名）
    allow_credentials=True,  # 允许携带Cookie等认证信息
    allow_methods=["*"],  # 允许所有HTTP方法（GET/POST/PUT/DELETE等）
    allow_headers=["*"],  # 允许所有请求头
)

# --------------------------
# 静态页面路由：返回文件导入前端页面import.html
# 访问地址：http://localhost:8000/import.html
# --------------------------
@app.get("/import", response_class=FileResponse)
async def import_page():
    import_html_path = PROJECT_ROOT/"app"/"import_process"/"page"/"import.html"
    if not import_html_path.exists():
        raise HTTPException(status_code=404, detail="Import.html not found")
    return FileResponse(import_html_path)



def run_import_graph(task_id: str,local_file_path: str,local_dir):


    try:
        update_task_status(task_id,"processing")
        state = get_default_state()
        state['local_file_path'] = local_file_path
        state['local_dir'] = local_dir
        state['task_id'] = task_id
        for event in kb_import_app.stream(state):
            for node_name,result in event.items():
                logger.info(f"Node {node_name}已经完成")



        update_task_status(task_id,"completed")
        logger.info(f"Task {task_id} completed")
    except Exception as e:
        logger.exception("======图执行失败，发生异常=======")
        update_task_status(task_id,"failed")
        logger.error(f"Task {task_id} failed")

@app.post("/upload", summary="文件上传接口", description="支持多文件批量上传，自动触发知识库导入全流程")
async def upload_file(
    background_tasks: BackgroundTasks,
    files: List[UploadFile] = File(...),
):
    #获取当前的天
    current_date = datetime.now().strftime("%Y%m%d")

    base_output_dir = PROJECT_ROOT/"output"/str(current_date)
    task_ids = []
    for file in files:
        task_id = str(uuid.uuid4())
        task_ids.append(task_id)
        add_running_task(task_id,"upload_file")
        dir_path = base_output_dir/task_id
        dir_path.mkdir(parents=True, exist_ok=True)
        local_file_path = dir_path/file.filename
        with open(local_file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        add_done_task(task_id,"upload_file")

        background_tasks.add_task(run_import_graph, task_id, str(local_file_path), str(dir_path))
        logger.info(f"Task {task_id} 完成了文件上传，并开启了对应的异步任务")

    return {
        "code": 200,
        "messages":f"完成了文件上传，并开启了异步任务，文件数量为{len(files)}",
        "task_ids": task_ids,
    }




# --------------------------
# 核心接口：任务状态查询接口
# 前端轮询此接口获取单个任务的处理进度和状态
# 访问地址：http://localhost:8000/status/{task_id} （GET请求）
# --------------------------
@app.get("/status/{task_id}", summary="任务状态查询", description="根据TaskID查询单个文件的处理进度和全局状态")
async def get_task_progress(task_id: str):
    """
    任务状态查询接口
    前端轮询此接口（如每秒1次），获取任务的实时处理进度
    返回数据均来自内存中的任务管理字典（task_utils.py），高性能无IO

    :param task_id: 全局唯一任务ID（由/upload接口返回）
    :return: 包含任务全局状态、已完成节点、运行中节点的JSON响应
    """
    # 构造任务状态返回体
    task_status_info: Dict[str, Any] = {
        "code": 200,
        "task_id": task_id,
        "status": get_task_status(task_id),  # 任务全局状态：pending/processing/completed/failed
        "done_list": get_done_task_list(task_id),  # 已完成的节点/阶段列表
        "running_list": get_running_task_list(task_id)  # 正在运行的节点/阶段列表
    }
    # 记录状态查询日志，方便追踪前端轮询情况
    logger.info(
        f"[{task_id}] 任务状态查询，当前状态：{task_status_info['status']}，已完成节点：{task_status_info['done_list']}")
    return task_status_info


# --------------------------
# 服务启动入口
# 直接运行此脚本即可启动FastAPI服务，无需额外执行uvicorn命令
# --------------------------
if __name__ == "__main__":
    """服务启动入口：本地开发环境直接运行"""
    logger.info("File Import Service 服务启动中...")
    # 启动uvicorn服务，绑定本地IP和8000端口，关闭自动重载（生产环境建议用workers多进程）
    uvicorn.run(
        app=app,
        host="127.0.0.1",  # 仅本地访问，生产环境改为0.0.0.0（允许所有IP访问）
        port=8000  # 服务端口
    )


