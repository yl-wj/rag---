import sys

from app.core.logger import logger
from app.import_process.agent.state import ImportGraphState


"""
  主要目标： 将md中图片进行单独处理，方便后去模型识别图片的含义！
  主要动作： 图片->文件服务器-> 图片网络地址    （上文100）图片（下文100）->视觉模型-> 图片总结  
           ---》 [图片的总结](网络图片地址) -> state ->  md_content == 新的内容（图片处理后的）|| md_path = 处理后的md的地址
  总结技术：
        minio
        视觉模型： 提示词 + 访问 
  总结步骤： 
     1. 校验并且获取本次操作的数据 
        参数： state  -> md_path md_content 
        响应： 1. 校验后的md_content  2.md路径对象  3. 获取图片的文件夹 images
     2. 识别md中使用过的图片，采取做下一步（进行图片总结）
        参数： 1. md_content 2. images图片的文件夹地址
        响应： [(图片名,图片地址,(上文,下文))]
     3. 进行图片内容的总结和处理 （视觉模型）
        参数： 第二次的响应 [(图片名,图片地址,(上文,下文))]   || md文件的名称（提示词中 md文件名就是存储图片images的文件名）
        响应： {图片名:总结,......}
     4. 上传图片minio以及更新md的内容 
        参数：minio_client || {图片名:总结,......} || [(图片名,图片地址,(上文,下文))] (minio) || md_content 旧 || md文件的名称（提示词中 md文件名就是存储图片images的文件名）
        响应：new_md_content
        state[md_content] = new_md_content
     5. 进行数据的最终处理和备份 
        参数：new_md_content , 原md地址 -》 xx.md -> xx_new.md  
        响应：新的md的地址 new_md_path 
        state[md_path] = new_new_md_path
    return state
"""


import os
import re
import sys
import base64
from pathlib import Path
from typing import Dict, List, Tuple
from collections import deque

# MinIO相关依赖
from minio import Minio
from minio.deleteobjects import DeleteObject

# 【核心改造1：移除原生OpenAI，导入LangChain工具类和多模态消息模块】
from app.clients.minio_utils import get_minio_client
from app.import_process.agent.state import ImportGraphState
from app.utils.task_utils import add_running_task
# LLM客户端工具类（核心复用，替换原生OpenAI调用）
from app.lm.lm_utils import get_llm_client
# LangChain多模态依赖（消息构造+异常捕获）
from langchain.messages import HumanMessage
from langchain_core.exceptions import LangChainException
# 项目配置
from app.conf.minio_config import minio_config
from app.conf.lm_config import lm_config
# 项目日志工具（统一使用）
from app.core.logger import logger
# api访问限速工具
from app.utils.rate_limit_utils import apply_api_rate_limit
# 提示词加载工具
from app.core.load_prompt import load_prompt

# MinIO支持的图片格式集合（小写后缀，统一匹配标准）
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp"}

def is_supported_image(filename: str) -> bool:
    return os.path.splitext(filename)[1].lower() in IMAGE_EXTENSIONS

def step_1_get_content(state):


    md_path = state["md_path"]
    if not md_path:
        raise ValueError(f"md_path 不能为空")
    md_path_obj = Path(md_path)
    if not md_path_obj.exists():
        raise FileNotFoundError(f"md_path 不存在")
    images_dir_obj = md_path_obj.parent / "images"
    if not images_dir_obj.exists():
        raise FileNotFoundError(f"images_dir 不存在")

    md_content = state["md_content"]
    if not md_content:
        with open(md_path_obj, "r", encoding="utf-8") as f:
            md_content = f.read()
            state["md_content"] = md_content
    return md_content,md_path_obj,images_dir_obj


def find_image_in_md_content(md_content, image_file,context_length:int=100)->Tuple[str,str]:
    pattern = re.compile(r"!\[.*?\]\(.*?"+image_file+"\)")
    results = []
    for item in pattern.finditer(md_content):
        start,end = item.span()
        pre_context = md_content[max(0,start-context_length):start]
        post_context = md_content[end:min(len(md_content),end+context_length)]
        results.append((pre_context,post_context))

    if results:
        logger.info(f"图片 {image_file} 在 md_content 中找到上下文 {results[0]} ")
        return results[0]


def step_2_scan_images(md_content, images_dir_object)->List[Tuple[str,str,Tuple[str,str]]]:
    targets:List[Tuple[str,str,Tuple[str,str]]] = []
    for image_file in os.listdir(images_dir_object):
        if not is_supported_image(image_file):
            logger.warning(f"不支持的图片格式: {image_file}")
            continue
        content_data = find_image_in_md_content(md_content, image_file)
        if not content_data:
            logger.warning(f"图片 {image_file} 未在 md_content 中找到")
            continue
        image_str = str(images_dir_object / image_file)
        targets.append((image_file,image_str,content_data))
    return targets



def node_md_img(state: ImportGraphState) -> ImportGraphState:
    """
    节点: 图片处理 (node_md_img)
    为什么叫这个名字: 处理 Markdown 中的图片资源 (Image)。
    未来要实现:
    1. 扫描 Markdown 中的图片链接。
    2. 将图片上传到 MinIO 对象存储。
    3. (可选) 调用多模态模型生成图片描述。
    4. 替换 Markdown 中的图片链接为 MinIO URL。
    """
    function_name = sys._getframe().f_code.co_name
    logger.info(f">>> [Stub] 执行节点: {function_name}")
    add_running_task(task_id=state["task_id"],node_name=function_name)

    #1. 校验并且获取本次操作的数据
     #    参数： state  -> md_path md_content
     #    响应： 1. 校验后的md_content  2.md路径对象  3. 获取图片的文件夹 images
    md_content, md_path_object, images_dir_object = step_1_get_content(state)
     # 2. 识别md中使用过的图片，采取做下一步（进行图片总结）
     #    参数： 1. md_content 2. images图片的文件夹地址
     #    响应： [(图片名,图片地址,(上文,下文))]

    targets= step_2_scan_images(md_content,images_dir_object)




    return state