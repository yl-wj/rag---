import json
import os
import sys
import re
from app.core.logger import logger
from app.import_process.agent.state import ImportGraphState
from app.utils.task_utils import add_running_task, add_done_task
from app.utils.format_utils import summarize_state
from app.utils.path_util import PROJECT_ROOT
from langchain_text_splitters import RecursiveCharacterTextSplitter
# --- 配置参数 (Configuration) ---
# 单个Chunk最大字符长度：超过则触发二次切分（适配大模型上下文窗口）
DEFAULT_MAX_CONTENT_LENGTH = 2000 # 512 - 1500 token
# 短Chunk合并阈值：同父标题的短Chunk会被合并，减少碎片化
MIN_CONTENT_LENGTH = 500 # 最小的长度


def step_1_get_splitter_content_and_validate(state:ImportGraphState):
    md_content = state["md_content"]
    file_title = state.get("file_title", "default_title")
    md_content = md_content.replace("\r\n", "\n").replace("\r", "\n")
    if not md_content:
        logger.error("md_content 为空, 无法进行切分")
        raise ValueError("md_content 为空, 无法进行切分")

    return md_content, file_title


def step_2_get_splitter_by_title(md_content, file_title):
    splitter_pattern = re.compile(r"^\s*#{1,6}\s+.+")  # ① 编译成正则对象
    current_title = ""
    current_lines = []
    is_code_block = False
    fence_marker = ""
    title_count = 0
    line_count = 0
    lines = md_content.splitlines()
    sessions = []

    for line in lines:
        # ② 区分代码块内外：代码块内不 strip 内容行，保留缩进
        stripped = line.strip()
        # ③ 代码块围栏行本身必须保留，否则代码块的 ``` 会被丢掉
        if stripped.startswith("```") or stripped.startswith("~~~"):
            marker = stripped[:3]
            if not is_code_block:
                is_code_block = True
                fence_marker = marker
            elif marker == fence_marker:
                is_code_block = False
            current_lines.append(line)
            line_count += 1
            continue

        # 2️⃣ 代码块内：所有行（含空行、带缩进行）原样保留，跳过后续判断
        if is_code_block:
            current_lines.append(line)
            line_count += 1
            continue

        if not stripped:
            continue



        # ④ 只有在非代码块内才做标题切分
        if splitter_pattern.match(stripped):
            # 遇到新标题 → 把"上一个标题块"存起来
            # 空行直接跳过（代码块内外都跳，Markdown 空行无语义）

            if current_title or current_lines:
                sessions.append({
                    # ⑤ 第一个标题之前的内容（封面/前言）没有标题，用文件名兜底
                    "title": current_title or file_title,
                    "content": "\n".join(current_lines).strip(),
                    "file_title": file_title
                })
            title_count += 1
            current_title = stripped  # 直接赋值新标题
            current_lines = []  # ⑤ 每次都清空，不需要和上一个比
            line_count += 1
            continue

        # ⑥ 普通内容行追加（代码块内的标题行也走到这里，当作普通内容）
        current_lines.append(line)  # 注意用原始 line，不是 stripped，保留缩进
        line_count += 1

    # ⑦ 循环结束后，补上最后一个标题块！
    if current_title or current_lines:
        sessions.append({
            "title": current_title or file_title,
            "content": "\n".join(current_lines).strip(),
            "file_title": file_title
        })


    logger.info(f" >>>[node_document_split]切分完成，共切分 {title_count} 个标题，共 {line_count} 行")

    return sessions, title_count, line_count


def splitter_long_chunk(chunk, max_length):
    """
    对过长的段落进行二次切分
    :param chunk: 包含 content 字段的字典，content 是一个字符串
    :param max_length: content 最大字符长度
    :return: 切分后的段落列表
    """
    content = chunk['content']
    if len(content) <= max_length:
        logger.info(f" >>>[node_document_split]段落 {chunk['title']} 长度 {len(content)} 不超过最大长度 {max_length}，无需切分")
        return [chunk]

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=max_length,
        chunk_overlap=100,
        #最后一项必须是空字符串：没有任何分隔符的长文本（如超长表格行/URL）
        #会退化为按字符硬切分，否则整段会原样返回，chunk_size 失效
        separators=["\n\n", "\n", "。", "！", "？", "；", "，", "!", "?", ";", ",", " ", ""]
        )
    parent_title = chunk['title']
    sub_texts = splitter.split_text(content)
    file_title = chunk['file_title']
    sub_chunks = []
    for i, sub_text in enumerate(sub_texts, start=1):
        sub_chunks.append({
            "title": f"{parent_title} _ {i}",
            "content": sub_text.strip(),
            "parent_title": parent_title,
            "part": i,
            "file_title": file_title
        })
    return sub_chunks


def merge_short_chunks(final_chunks, min_length, max_length):
    merged_chunks = []
    #合并规则：同父标题的短Chunk会被合并，减少碎片化
    #不同父标题的Chunk不会被合并，保持独立
    #只有长度不超过min_length的短chunk才会被合并
    #合并后不能超过max_length，否则宁可保持独立，避免产生超长chunk
    #合并后的chunk，会包含所有被合并的chunk的内容，标题会取第一个chunk的标题
    for current_chunk in final_chunks:
        if not merged_chunks:
            merged_chunks.append(current_chunk)
            continue

        pre_chunk = merged_chunks[-1]
        is_same_parent_title = (
            pre_chunk.get("parent_title")
            and pre_chunk.get("parent_title") == current_chunk.get("parent_title")
        )
        is_short = len(current_chunk.get("content", "")) <= min_length
        merged_length = (
            len(pre_chunk.get("content", ""))
            + len(current_chunk.get("content", ""))
            + 2  # 合并时插入的 "\n\n"
        )
        if is_same_parent_title and is_short and merged_length <= max_length:
            pre_chunk['content'] = (
                pre_chunk.get("content", "").rstrip()
                + "\n\n"
                + current_chunk.get("content", "").lstrip()
            )
            continue

        merged_chunks.append(current_chunk)

    return merged_chunks




def step_3_refine_chunks(chunks, max_length,min_length):
    final_chunks = []
    for chunk in chunks:
        sub_chunks = splitter_long_chunk(chunk, max_length)
        final_chunks.extend(sub_chunks)

    #给所有的chunk添加part和parent_title字段，必须在合并之前完成：
    #否则普通chunk没有parent_title，merge_short_chunks的同父标题判断永远为假，合并会整体失效
    for chunk in final_chunks:
        chunk['part'] = chunk.get("part",1)
        chunk['parent_title'] = chunk.get("parent_title") or chunk['title']

    final_chunks = merge_short_chunks(final_chunks, min_length, max_length)
    return final_chunks


def step_4_back_up_chunks(state: ImportGraphState, chunks):
    #local_dir没有赋值时给默认值，且目录不存在时自动创建，避免写文件直接失败
    local_str = str(state.get('local_dir') or (PROJECT_ROOT / "output"))
    os.makedirs(local_str, exist_ok=True)
    split_path = os.path.join(local_str, "chunks.json")
    with open(split_path, "w", encoding="utf-8") as f:

        json.dump(chunks, f, ensure_ascii=False, indent=4)
        logger.info(f" >>>[node_document_split]备份完成，共备份 {len(chunks)} 个chunk")
    #回写分块结果路径，供后续节点（向量化/入库）使用
    state['split_path'] = split_path

def node_document_split(state: ImportGraphState) -> ImportGraphState:
    """
    节点: 文档切分 (node_document_split)
    为什么叫这个名字: 将长文档切分成小的 Chunks (切片) 以便检索。
    未来要实现:
    1. 基于 Markdown 标题层级进行递归切分。
    2. 对过长的段落进行二次切分。
    3. 生成包含 Metadata (标题路径) 的 Chunk 列表。
    """
    """
       完成md内容的切块！ 
       最终： chunks -> 存储块的集合   chunks ->  备份到本地 -> chunks.json 
       1. 参数校验 （材料是否完整）
       2. 粗粒度切割（md）语义完善 -》 使用标题切割  （保证语义）
       3. 特殊场景，一个文档没有标题，我们给他一个默认标题 （兜底 文档 -》 没有标题 ）
       4. 细粒度切割（md）大小和重叠合适 -> 大 -》（设置重叠） 小 || 小 -》 合并  （大 -》 小 || 小 -》 合并）
          大小合适，语义完整的chunks 
       5. 数据的备份和chunks属性的修改 (chunks -> state  | chunks -> 本地备份一下)
       返回 state 
    """
    function_name = sys._getframe().f_code.co_name
    logger.info(f" >>>[{function_name}]正在执行，状态摘要: {summarize_state(state)}")
    add_running_task(state["task_id"], function_name)


    try:
        # 1. 参数校验 （材料是否完整）
        md_content, file_title = step_1_get_splitter_content_and_validate(state)
        #2. 粗粒度切割（md）语义完善 -》 使用标题切割  （保证语义）
        chunks,title_count,line_count = step_2_get_splitter_by_title(md_content, file_title)
        if title_count == 0:
            chunks = [{
                "title": "没有标题",
                "content": md_content,
                "file_title": file_title
            }]
        #4. 细粒度切割（md）大小和重叠合适 -> 大 -》（设置重叠） 小 || 小 -》 合并  （大 -》 小 || 小 -》 合并）
          # 大小合适，语义完整的chunks
        max_length = DEFAULT_MAX_CONTENT_LENGTH
        min_length =  MIN_CONTENT_LENGTH
        chunks = step_3_refine_chunks(chunks, max_length,min_length)
        state['chunks'] = chunks
        step_4_back_up_chunks(state,chunks)

    except Exception as e:
        logger.error(f" >>>[{function_name}]执行异常，错误信息：：{str(e)}")
        raise
    finally:
        logger.info(f" >>>[{function_name}]执行完成，状态摘要: {summarize_state(state)}")
        add_done_task(state["task_id"], function_name)
    return state


if __name__ == '__main__':
    """
    单元测试：联合node_md_img（图片处理节点）进行集成测试
    测试条件：1.已配置.env（MinIO/大模型环境） 2.存在测试MD文件 3.能导入node_md_img
    测试流程：先运行图片处理→再运行文档切分，验证端到端流程
    """

    """本地测试入口：单独运行该文件时，执行MD图片处理全流程测试"""
    from app.utils.path_util import PROJECT_ROOT
    from app.import_process.agent.nodes.node_md_img import node_md_img

    logger.info(f"本地测试 - 项目根目录：{PROJECT_ROOT}")

    # 测试MD文件路径（需手动将测试文件放入对应目录）
    test_md_name = os.path.join(r"output\hak180产品安全手册", "hak180产品安全手册.md")
    test_md_path = os.path.join(PROJECT_ROOT, test_md_name)

    # 校验测试文件是否存在
    if not os.path.exists(test_md_path):
        logger.error(f"本地测试 - 测试文件不存在：{test_md_path}")
        logger.info("请检查文件路径，或手动将测试MD文件放入项目根目录的output目录下")
    else:
        # 构造测试状态对象，模拟流程入参
        test_state = {
            "md_path": test_md_path,
            "task_id": "test_task_123456",
            "md_content": "",
            "file_title": "hak180产品安全手册",
            "local_dir":os.path.join(PROJECT_ROOT, "output"),
        }
        logger.info("开始本地测试 - MD图片处理全流程")
        # 执行核心处理流程
        result_state = node_md_img(test_state)
        logger.info(f"本地测试完成 - 处理结果状态：{result_state}")
        logger.info("\n=== 开始执行文档切分节点集成测试 ===")

        logger.info(">> 开始运行当前节点：node_document_split（文档切分）")
        final_state = node_document_split(result_state)
        final_chunks = final_state.get("chunks", [])
        logger.info(f"✅ 测试成功：最终生成{len(final_chunks)}个有效Chunk{final_chunks}")
