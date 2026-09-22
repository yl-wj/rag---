
import sys
import os
from typing import Any, List, Dict

from app.import_process.agent.state import ImportGraphState
from app.lm.embedding_utils import get_bge_m3_ef, generate_embeddings
from app.utils.task_utils import add_running_task,add_done_task

from app.core.logger import logger
from app.import_process.agent.state import ImportGraphState
# ==========================================
# BGE-M3向量化核心节点
# 核心能力：将文本切片转换为稠密/稀疏双向量，为Milvus向量检索提供数据基础
# 依赖模型：BAAI/bge-m3（多语言、多粒度，同时支持语义/关键词检索）
# 向量说明：
#   1. 稠密向量：1024维固定长度，记录文本深层语义信息，用于语义相似度匹配
#   2. 稀疏向量：变长键值对，记录文本关键词/特征位置，用于关键词精准匹配
# 核心设计：
#   - 单例模型：避免重复加载模型，节省显存/时间
#   - 批量处理：分批生成向量，防止大批次导致的显存溢出
#   - 文本增强：拼接商品名+切片内容，强化核心特征，提升检索准确性
# ==========================================
def node_bge_embedding(state: ImportGraphState) -> ImportGraphState:
    """
    节点: 向量化 (node_bge_embedding)
    为什么叫这个名字: 使用 BGE-M3 模型将文本转换为向量 (Embedding)。
    未来要实现:
    1. 加载 BGE-M3 模型。
    2. 对每个 Chunk 的文本进行 Dense (稠密) 和 Sparse (稀疏) 向量化。
    3. 准备好写入 Milvus 的数据格式。
    """
    # 获取当前节点名称，用于日志和任务状态记录
    current_node = sys._getframe().f_code.co_name
    logger.info(f">>> 开始执行LangGraph节点：{current_node}")

    # 标记任务运行状态，用于任务监控/前端进度展示
    add_running_task(state.get("task_id", ""), current_node)
    logger.info("--- BGE-M3 文本向量化处理启动 ---")

    try:
        # 1.获取要生成向量的chunks
        chunks = state.get("chunks")
        if not chunks or not isinstance(chunks, list):
            logger.error(">>> chunks数据无效，请检查数据格式")
            raise  ValueError(">>> chunks数据无效，请检查数据格式")
        final_chunks = []
        batch_size = 5#BGE-M3 max_token = 8192
        #    已知条件：
        #   - BGE-M3 max_token = 8192
        #   - 单条文本 ≈ 300~500 token
        #   - 设备可能是 CPU 或小显存 GPU
        #
        # 推算：
        #   8192 / 500 ≈ 16（理论上限）
        #   但考虑 padding 开销 + 显存余量 → 取 1/3 ~ 1/2
        #   → 保守选 5 ✅

        for i in range(0, len(chunks), batch_size):

            batch_chunks = chunks[i:i+batch_size]
            item_texts = []
            for index,chunk in enumerate(batch_chunks):
                item_text = f"商品名：{chunk['item_name']},标题：{chunk['title']},内容：{chunk['content']}"
                item_texts.append(item_text)
                result = generate_embeddings(item_texts)
                item_chunk = chunk.copy()
                item_chunk["dense_vector"] = result["dense"][index]
                item_chunk["sparse_vector"] = result["sparse"][index]
                final_chunks.append(item_chunk)

        state["chunks"] = final_chunks
        add_done_task(state.get("task_id", ""), current_node)




        # 2.给每个chunk生成向量
        # 2.1 获取嵌入式模型的客户端
        # 2.2 批量生成向量

        """
          1. 什么内容需要生成向量
              chunks - chunk - content - 生成向量                                     华为手机       充电器            什么开机的问题
               用户 - 问题 （华为手机（主语）怎么开机！） - 向量 -混合检索-  向量 （item_name 华为手机 title 开机方式  content 三击屏幕侧方按钮，即可开机！！）
                     问题 -》 item_name  == ||  item_name  确保不会差错文档！！
               什么东西 content - 向量 
                       item_name  content(title+内容)
                       f"商品名：item_name,介绍：content" 
                       有中文，尽量使用中文的标点符号！ 
                       原则：核心词前置 （前置集中力 权重 前128token）
          2. 列表能放一个字符串
              for - chunk - [content,content,content] -> 生成向量 
              8192 - token - 5
        """
    except Exception as e:
        # 捕获节点所有异常，记录错误堆栈，不中断整体流程
        logger.error(f"BGE-M3向量化节点执行失败：{str(e)}", exc_info=True)

    return state

