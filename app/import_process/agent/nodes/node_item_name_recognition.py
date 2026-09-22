# 导入基础库：系统、路径、类型注解（类型注解提升代码可读性和可维护性）
import os
import sys
from typing import List, Dict, Any, Tuple

# 导入Milvus客户端（向量数据库核心操作）、数据类型枚举（定义集合Schema）
from pymilvus import MilvusClient, DataType
# 导入LangChain消息类（标准化大模型对话消息格式）
from langchain_core.messages import SystemMessage, HumanMessage

from app.conf.milvus_config import milvus_config
# 导入自定义模块：
# 1. 流程状态载体：ImportGraphState为LangGraph流程的统一状态管理对象
from app.import_process.agent.state import ImportGraphState
# 2. Milvus工具：获取单例Milvus客户端，实现连接复用
from app.clients.milvus_utils import get_milvus_client
# 3. 大模型工具：获取大模型客户端，统一模型调用入口
from app.lm.lm_utils import get_llm_client
# 4. 向量工具：BGE-M3模型实例、向量生成方法（稠密+稀疏向量）
from app.lm.embedding_utils import get_bge_m3_ef, generate_embeddings
# 5. 稀疏向量工具：归一化处理，保证向量长度为1，提升检索准确性
from app.utils.normalize_sparse_vector import normalize_sparse_vector
# 6. 任务工具：更新任务运行状态，用于任务监控和管理
from app.utils.task_utils import add_running_task, add_done_task
# 7. 日志工具：项目统一日志入口，分级输出（info/warning/error）
from app.core.logger import logger
# 8. 提示词工具：加载本地prompt模板，实现提示词与代码解耦
from app.core.load_prompt import load_prompt

from app.utils.escape_milvus_string_utils import escape_milvus_string
from app.utils.format_utils import summarize_state

# --- 配置参数 (Configuration) ---
# 大模型识别商品名称的上下文切片数：取前5个切片，避免上下文过长导致大模型输入超限
DEFAULT_ITEM_NAME_CHUNK_K = 5
# 单个切片内容截断长度：防止单切片内容过长，占满大模型上下文
SINGLE_CHUNK_CONTENT_MAX_LEN = 800
# 大模型上下文总字符数上限：适配主流大模型输入限制，默认2500
CONTEXT_TOTAL_MAX_CHARS = 2500
# kb_item_names 集合的稠密向量维度：必须与 BGE-M3 输出一致（BGE-M3 dense 为 1024）
ITEM_NAME_DENSE_DIM = 1024
# kb_item_names 集合的必需业务字段：用于识别历史残留的不兼容 schema
ITEM_NAME_REQUIRED_FIELDS = ("dense_vector", "sparse_vector", "file_title", "item_name")
def step_1_validate(state):
    chunks = state["chunks"]
    file_title = state.get("file_title")
    if not chunks:
        logger.error("chunks 为空, 无法进行商品名称识别")
        raise ValueError("chunks 为空, 无法进行商品名称识别")

    if not file_title:
        #将md_content的文件名作为file_title
        file_title = os.path.basename(state["md_content"]).split(".")[0]

    return file_title, chunks

def step_2_build_context(chunks):

    parts = []
    total_chars = 0
    # 防止chunk数量小于DEFAULT_ITEM_NAME_CHUNK_K
    for index, chunk in enumerate(chunks[:min(DEFAULT_ITEM_NAME_CHUNK_K, len(chunks))], start=1):
        content = chunk['content']
        title = chunk['title']
        part = f"切片：{index}，标题：{title}，\n内容：{content}\n\n"
        # 先判断是否会超限，再决定是否完整加入
        if total_chars + len(part) > CONTEXT_TOTAL_MAX_CHARS:
            logger.warning(f"切片{index}内容过长，已截断至{CONTEXT_TOTAL_MAX_CHARS}字符")
            # 计算剩余可用空间，保留刚好能填满上限的字符数
            remaining_chars = CONTEXT_TOTAL_MAX_CHARS - total_chars
            if remaining_chars > 0:
                part = part[:remaining_chars]
                parts.append(part)
            break
        total_chars += len(part)
        parts.append(part)
    return "\n".join(parts)


def step_3_call_llm(context, file_title):
    human_prompt = load_prompt("item_name_recognition",file_title=file_title,context=context)
    system_prompt = load_prompt("product_recognition_system")
    messages = [SystemMessage(content=system_prompt), HumanMessage(content=human_prompt)]

    llm = get_llm_client()
    response = llm.invoke(messages)
    item_name = response.content
    if not item_name:
        item_name = file_title

    return item_name

def step_4_modify_chunks(state, chunks, item_name):
    for chunk in chunks:
        chunk["item_name"] = item_name

    state["chunks"] = chunks
    # 同步写回 state 顶层字段：后续按 item_name 检索/幂等清理时取的是 state["item_name"]
    # 少了这一行，state["item_name"] 就是 None，下游一旦拿它拼 filter，会被转义成空串导致检索结果永远为空
    state["item_name"] = item_name
    logger.info(f"已经把{item_name}赋值给所有chunk的item_name字段，并写入state['item_name']")


def step_5_generate_embeddings(item_name):

    result = generate_embeddings([item_name])
    dense_embedding = result["dense"][0]
    sparse_embedding = result["sparse"][0]
    return dense_embedding, sparse_embedding


def build_item_name_schema():
    """
    构建 kb_item_names 的 schema：auto_id 主键 + 稠密/稀疏向量 + 业务字段
    说明：auto_id=True 时主键由 Milvus 自动生成并填充，字段只需声明 is_primary=True
    """
    schema = MilvusClient.create_schema(
        auto_id=True,
        enable_dynamic_field=True,
    )
    schema.add_field(field_name="pk", datatype=DataType.INT64, is_primary=True)
    schema.add_field(field_name="dense_vector", datatype=DataType.FLOAT_VECTOR, dim=ITEM_NAME_DENSE_DIM)
    schema.add_field(field_name="sparse_vector", datatype=DataType.SPARSE_FLOAT_VECTOR)
    schema.add_field(field_name="file_title", datatype=DataType.VARCHAR, max_length=512)
    schema.add_field(field_name="item_name", datatype=DataType.VARCHAR, max_length=512)
    return schema


def build_item_name_index_params(milvus_client):
    """
    构建 kb_item_names 的索引参数：稠密向量用 HNSW+COSINE，稀疏向量用倒排索引+IP
    """
    index_params = milvus_client.prepare_index_params()
    index_params.add_index(
        field_name="dense_vector",
        index_type="HNSW",
        index_name="vector_index",
        metric_type="COSINE",
        params={"M": 16, "efConstruction": 200}
    )
    index_params.add_index(
        field_name="sparse_vector",
        index_type="SPARSE_INVERTED_INDEX",
        index_name="sparse_ip_index",
        metric_type="IP",
        params={"inverted_index_algo": "DAAT_MAXSCORE"},
    )
    return index_params


def create_item_name_collection(milvus_client, collection_name):
    """
    按统一 schema + 索引创建 kb_item_names 集合
    """
    milvus_client.create_collection(
        schema=build_item_name_schema(),
        index_params=build_item_name_index_params(milvus_client),
        collection_name=collection_name
    )
    logger.info(f"创建向量数据库 {collection_name}")


def is_item_name_schema_compatible(milvus_client, collection_name):
    """
    校验已存在集合的字段与稠密维度是否可用
    早期实验残留的旧 schema（缺字段 / 维度不符）会让插入抛出难以定位的报错，这里提前识别并触发重建
    """
    try:
        fields = {
            field["name"]: field
            for field in milvus_client.describe_collection(collection_name)["fields"]
        }
    except Exception as e:
        logger.warning(f"读取集合 {collection_name} 的 schema 失败，将按最新 schema 重建：{str(e)}")
        return False

    missing_fields = [name for name in ITEM_NAME_REQUIRED_FIELDS if name not in fields]
    if missing_fields:
        logger.warning(f"集合 {collection_name} 缺少字段 {missing_fields}，将按最新 schema 重建")
        return False

    dim = (fields["dense_vector"].get("params") or {}).get("dim")
    if dim is not None and int(dim) != ITEM_NAME_DENSE_DIM:
        logger.warning(
            f"集合 {collection_name} 的稠密向量维度为 {dim}，与 BGE-M3 的 {ITEM_NAME_DENSE_DIM} 不一致，将按最新 schema 重建"
        )
        return False

    return True


def step_6_store_embeddings(state, dense_embedding, sparse_embedding, file_title, item_name):
    """
    把 item_name 对应的稠密/稀疏向量写入 kb_item_names 集合
    幂等策略：
        1. 集合不存在 -> 创建；集合存在但 schema 不兼容 -> 重建一次
        2. 集合可复用 -> 只删除同一条 item_name 的旧记录（不再 drop 整个集合），保证多篇文档共存
        3. load 集合后插入新记录并 flush，保证后续 query/search 能立刻检索到
    """
    milvus_client = get_milvus_client()
    collection_name = milvus_config.item_name_collection
    safe_name = escape_milvus_string(item_name)

    if not milvus_client.has_collection(collection_name):
        create_item_name_collection(milvus_client, collection_name)
    elif not is_item_name_schema_compatible(milvus_client, collection_name):
        milvus_client.drop_collection(collection_name)
        logger.warning(f"集合 {collection_name} schema 不兼容，已删除并按最新 schema 重建")
        create_item_name_collection(milvus_client, collection_name)
    else:
        # 幂等删除：只清理当前 item_name 的旧记录，其他文档的数据不受影响
        if safe_name:
            delete_result = milvus_client.delete(
                collection_name=collection_name,
                filter=f'item_name=="{safe_name}"'
            )
            deleted = delete_result.get("delete_count", 0) if isinstance(delete_result, dict) else delete_result
            logger.info(f"清理 {collection_name} 中 item_name=='{item_name}' 的旧记录：{deleted} 条")
        else:
            logger.warning("item_name 为空，已跳过幂等删除，避免误删集合内全部数据")

    # 集合必须 load 之后才能被 query/search 检索到
    milvus_client.load_collection(collection_name)

    # ========== insert：不需要主键，Milvus auto_id 自动生成 ==========
    items = [
        {
            "dense_vector": dense_embedding,
            "sparse_vector": sparse_embedding,
            "file_title": file_title,
            "item_name": item_name
        }
    ]
    milvus_client.insert(collection_name=collection_name, data=items)
    logger.info(f"向向量数据库 {collection_name} 插入数据成功")

    milvus_client.flush(collection_name=collection_name)
    logger.info(f"刷新向量数据库 {collection_name}")

def node_item_name_recognition(state: ImportGraphState) -> ImportGraphState:
    """
    节点: 主体识别 (node_item_name_recognition)
    为什么叫这个名字: 识别文档核心描述的物品/商品名称 (Item Name)。
    未来要实现:
    1. 取文档前几段内容。
    2. 调用 LLM 识别这篇文档讲的是什么东西 (如: "Fluke 17B+ 万用表")。
    3. 存入 state["item_name"] 用于后续数据幂等性清理。
    """

    """
      主要目标：
         1. 录用文本大模型识别当前chunks对应的item_name！用于区分不同的文档
         2. 使用嵌入式模型，将item_name生成向量存储到向量数据库 
         3. 修改state[chunks] -> chunk {title parent_title part file_title content item_name => 每个赋值 }
      实现步骤：
         1. 校验和取值 （file_title,chunks）
         2. 构建上下文环境  chunks -> top 5 -> 拼接成context文本 
         3. 调用模型，拼接提示词，识别chunks对应item_name
         4. 修改state chunks -》 item_name 
         5. item_name生成向量（稠密/稀疏）
         6. 存储向量到向量数据库 kb_item_name (id / file_title / item_name / 稠密 和 稀疏)
     """
    function_name = sys._getframe().f_code.co_name
    logger.info(f" >>>[{function_name}]正在执行，状态摘要: {summarize_state(state)}")
    add_running_task(state["task_id"], function_name)

    try:
        # 1. 校验和取值 （file_title,chunks）
        file_title, chunks = step_1_validate(state)
        # 2. 构建上下文环境  chunks -> top 5 -> 拼接成context文本
        context = step_2_build_context(chunks)
        # 3. 调用模型，拼接提示词，识别chunks对应item_name
        item_name = step_3_call_llm(context, file_title)
        # 4. 修改state chunks -》 item_name
        step_4_modify_chunks(state, chunks, item_name)
        # 5. item_name生成向量（稠密/稀疏）
        dense_embedding, sparse_embedding = step_5_generate_embeddings(item_name)
        # 6. 存储向量到向量数据库 kb_item_name (id / file_title / item_name / 稠密 和 稀疏)
        step_6_store_embeddings(state, dense_embedding, sparse_embedding, file_title, item_name)


    except Exception as e:
        logger.error(f" >>>[{function_name}]执行异常，错误信息：：{str(e)}")
        raise
    finally:
        logger.info(f" >>>[{function_name}]执行完成，状态摘要: {summarize_state(state)}")
        add_done_task(state["task_id"], function_name)
    return state

# ===================== 本地测试方法（直接运行调试，无需启动LangGraph） =====================
def test_node_item_name_recognition():
    """
    商品名称识别节点本地测试方法
    功能：模拟LangGraph流程输入，独立测试node_item_name_recognition节点全链路逻辑
    适用场景：本地开发、调试、单节点功能验证，无需启动整个LangGraph流程
    测试前准备：
        1. 确保项目环境变量配置完成（MILVUS_URL/ITEM_NAME_COLLECTION等）
        2. 确保大模型、Milvus、BGE-M3服务均可正常访问
        3. 确保prompt模板（item_name_recognition/product_recognition_system）已存在
    使用方法：
        直接运行该函数：if __name__ == "__main__": test_node_item_name_recognition()
    """
    logger.info("=== 开始执行商品名称识别节点本地测试 ===")
    try:
        # 1. 构造模拟的ImportGraphState状态（模拟上游节点产出数据）
        mock_state = ImportGraphState({
            "task_id": "test_task_123456",  # 测试任务ID
            "file_title": "华为Mate60 Pro手机使用说明书",  # 模拟文件标题
            "file_name": "华为Mate60Pro说明书.pdf",  # 模拟原始文件名（兜底用）
            # 模拟文本切片列表（上游切片节点产出，含title/content字段）
            "chunks": [
                {
                    "title": "产品简介",
                    "content": "华为Mate60 Pro是华为公司2023年发布的旗舰智能手机，搭载麒麟9000S芯片，支持卫星通话功能，屏幕尺寸6.82英寸，分辨率2700×1224。"
                },
                {
                    "title": "拍照功能",
                    "content": "华为Mate60 Pro后置5000万像素超光变摄像头+1200万像素超广角摄像头+4800万像素长焦摄像头，支持5倍光学变焦，100倍数字变焦。"
                },
                {
                    "title": "电池参数",
                    "content": "电池容量5000mAh，支持88W有线超级快充，50W无线超级快充，反向无线充电功能。"
                }
            ]
        })

        # 2. 调用商品名称识别核心节点
        result_state = node_item_name_recognition(mock_state)

        # 3. 打印测试结果（调试用）
        logger.info("=== 商品名称识别节点本地测试完成 ===")
        logger.info(f"测试任务ID：{result_state.get('task_id')}")
        logger.info(f"最终识别商品名称：{result_state.get('item_name')}")
        logger.info(f"切片数量：{len(result_state.get('chunks', []))}")
        logger.info(f"第一个切片商品名称：{result_state.get('chunks', [{}])[0].get('item_name')}")

        # 4. 验证Milvus存储（可选）
        milvus_client = get_milvus_client()
        collection_name = os.environ.get("ITEM_NAME_COLLECTION")
        if milvus_client and collection_name:
            milvus_client.load_collection(collection_name)
            # 检索测试结果
            # 优先取 state 顶层字段，兜底取第一个 chunk（避免拿到 None 后 filter 变成空串）
            item_name = result_state.get('item_name') or result_state.get('chunks', [{}])[0].get('item_name')
            safe_name = escape_milvus_string(item_name)
            if not safe_name:
                logger.warning("item_name 为空，filter 会退化成 item_name == \"\"，检索结果必然为空")
            logger.info(f"用于检索的 filter：item_name==\"{safe_name}\"")
            res = milvus_client.query(
                collection_name=collection_name,
                filter=f'item_name=="{safe_name}"',
                output_fields=["file_title", "item_name"]
            )
            logger.info(f"Milvus中检索到的数据：{res}")

    except Exception as e:
        logger.error(f"商品名称识别节点本地测试失败，原因：{str(e)}", exc_info=True)


# 测试方法运行入口：直接执行该文件即可触发测试
if __name__ == "__main__":
    # 执行本地测试
    test_node_item_name_recognition()

























