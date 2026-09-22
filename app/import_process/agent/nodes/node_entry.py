import os
import sys

from app.core.logger import logger
from app.import_process.agent.state import ImportGraphState, create_default_state
from app.utils.task_utils import add_running_task, add_done_task
from app.utils.format_utils import summarize_state


def node_entry(state: ImportGraphState) -> ImportGraphState:
    """
    节点: 入口节点 (node_entry)
    为什么叫这个名字: 作为图的 Entry Point，负责接收外部输入并决定流程走向。
    设计的state: local_file_path [ is_read_md_enabled is_read_pdf_enabled ] md_path pdf_path file_title
    未来要实现:
       1.进入节点的日志输出 【节点 + 核心参数】
         记录任务状态 【哪个任务开始了】 -》 给前端推送信息 （埋点）
       2. 参数校验 （local_file_path -> 没有传入文件 -> end  / local_dir -> 没有传入输出文件夹 -> 创建一个临时）
       3. 解析文件类型，修改state对应的参数 local_file_path -> md | pdf
          -> is_md_read_enabled True  ||   is_pdf_read_enabled True
          -> md_path = local_file_path | pdf_path = local_file_path
          -> file_tile = 读取文件名
       4.结束节点的日志输出 【节点 + 核心参数】
         记录任务状态 【哪个任务结束了】 -》 给前端推送信息 （埋点）
    """
    function_name = sys._getframe().f_code.co_name
    logger.info(f" >>>[{function_name}]正在执行，状态摘要: {summarize_state(state)}")
    add_running_task(state["task_id"],function_name)

    local_file_path = state['local_file_path']
    if not local_file_path:
        logger.error(f"[{function_name}]没有传入文件，文件解析失败")
        return state

    if local_file_path.endswith(".md"):
        state['is_md_read_enabled'] = True
        state['md_path'] = local_file_path


    elif local_file_path.endswith(".pdf"):
        state['is_pdf_read_enabled'] = True
        state['pdf_path'] = local_file_path


    else:
        logger.error(f"[{function_name}]输入的文件格式既不是md也不是pdf,无法解析")

    file_title = os.path.basename(local_file_path).split(".")[0]
    state['file_title'] = file_title








    logger.info(f" >>>[{function_name}]执行完成，状态摘要: {summarize_state(state)}")
    add_done_task(state["task_id"],function_name)
    return state






if __name__ == '__main__':

    # 单元测试：覆盖不支持类型、MD、PDF三种场景
    logger.info("===== 开始node_entry节点单元测试 =====")

    # 测试1: 不支持的TXT文件
    test_state1 = create_default_state(
        task_id="test_task_001",
        local_file_path="联想海豚用户手册.txt"
    )
    node_entry(test_state1)

    # 测试2: MD文件
    test_state2 = create_default_state(
        task_id="test_task_002",
        local_file_path="小米用户手册.md"
    )
    node_entry(test_state2)

    # 测试3: PDF文件
    test_state3 = create_default_state(
        task_id="test_task_003",
        local_file_path="万用表的使用.pdf"
    )
    node_entry(test_state3)

    logger.info("===== 结束node_entry节点单元测试 =====")
