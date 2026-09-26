import asyncio
import os
import json
import sys
from agents.mcp import MCPServerSse # pip install openai-agents
from agents.mcp import MCPServerStreamableHttp # pip install openai-agents
from app.core.logger import  logger

from app.conf.bailian_mcp_config import mcp_config
from app.utils.task_utils import add_running_task,add_done_task

DASHSCOPE_BASE_URL_STREAMABLE = mcp_config.mcp_base_url
DASHSCOPE_API_KEY = mcp_config.api_key

# 百炼 EnhancedSearch MCP 实际暴露的工具名（注意：不是服务地址里的 EnhancedSearch）
MCP_TOOL_NAME = "search_pro"
# search_pro 的 query 入参约束：长度 1~500
MCP_QUERY_MIN_LEN = 1
MCP_QUERY_MAX_LEN = 500
# 单次调用超时（秒）：外部联网搜索较慢，10s 偏紧，长问题容易超时
MCP_TIMEOUT_SECONDS = 20

async def mcp_server_streamable(query: str):
    search_mcp = MCPServerStreamableHttp(
        name="EnhancedSearch",
        params={
            "url":DASHSCOPE_BASE_URL_STREAMABLE,
            "headers": {"Authorization": f"Bearer {DASHSCOPE_API_KEY}"},
            "timeout": MCP_TIMEOUT_SECONDS
        },
        max_retry_attempts=3,
    )
    try:
        await search_mcp.connect()
        tools = await search_mcp.list_tools()
        # 边界：工具名不存在时提前抛出明确异常。
        # 否则服务端只会返回 {"error_code":"TOOL_NOT_FOUND"} 错误体，
        # 被后面的 pages 解析静默吞掉，表面看起来就是“搜索不到内容”。
        available_tools = [getattr(tool, "name", "") for tool in (tools or [])]
        if MCP_TOOL_NAME not in available_tools:
            raise ValueError(
                f"MCP 服务端不存在工具[{MCP_TOOL_NAME}]，当前可用工具：{available_tools}"
            )

        result = await search_mcp.call_tool(
            tool_name=MCP_TOOL_NAME,
            arguments={
                "query": query,
            }

        )
        return result



    finally:
        await search_mcp.cleanup()


def parse_web_search_docs(result) -> list:
    """
    解析 MCP 联网搜索结果，提取 pages 列表。
    边界处理：调用结果为 None、content 为空、内容不是合法 JSON、
    返回的是错误体、缺少 pages 字段等情况统一返回空列表，不向外抛异常。
    :param result: MCPServerStreamableHttp.call_tool 的返回值
    :return: list[dict]，解析失败返回 []
    """
    contents = getattr(result, "content", None) or []
    if not contents:
        logger.error("MCP 联网搜索返回内容为空：content 为空")
        return []

    text = getattr(contents[0], "text", None)
    if not isinstance(text, str) or not text.strip():
        logger.error(f"MCP 联网搜索返回内容不可解析，类型：{type(contents[0])}")
        return []

    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        logger.error(f"MCP 联网搜索返回内容不是合法 JSON：{text[:200]}")
        return []

    if not isinstance(payload, dict):
        logger.error(f"MCP 联网搜索返回内容结构异常，类型：{type(payload)}")
        return []

    # 服务端把调用失败也放在 200 响应体里，这里单独识别并记录
    error_code = payload.get("error_code")
    if error_code:
        logger.error(
            f"MCP 联网搜索调用失败：error_code={error_code}, "
            f"retryable={payload.get('retryable')}, error={payload.get('error')}"
        )
        return []

    pages = payload.get("pages")
    if not isinstance(pages, list):
        logger.error(f"MCP 联网搜索返回结果缺少 pages 列表，实际字段：{list(payload.keys())}")
        return []

    # 过滤掉非字典的脏数据，保证下游 RRF/重排拿到的是规范结构
    return [page for page in pages if isinstance(page, dict)]


def node_web_search_mcp(state):
    """
    节点功能，调用外部搜索引擎补充信息
    :param state:
    :return:
    """
    add_running_task(state["session_id"], sys._getframe().f_code.co_name,state.get("is_stream"))
    print("---node-web-search-mcp处理---")

    # 兜底：联网搜索属于外部依赖，任何一步失败都只降级为空结果，
    # 不能让整个查询图因为「补充信息」这一路而中断
    web_search_docs = []
    try:
        # 边界1：rewritten_query 缺失/非字符串/为空时，不调用外部接口
        raw_query = state.get("rewritten_query")
        query = raw_query.strip() if isinstance(raw_query, str) else ""

        if len(query) < MCP_QUERY_MIN_LEN:
            logger.warning("rewritten_query 为空，跳过 MCP 联网搜索，返回空结果")
        else:
            # 边界2：超出入参长度上限时截断，保证接口能正常返回而不是报错
            if len(query) > MCP_QUERY_MAX_LEN:
                logger.warning(
                    f"rewritten_query 长度 {len(query)} 超出上限 {MCP_QUERY_MAX_LEN}，已截断后搜索"
                )
                query = query[:MCP_QUERY_MAX_LEN]

            # 调用mcp外部引擎
            print(f"调用外部mcp引擎")
            # 边界3：网络异常/超时/鉴权失败/工具不存在时降级为空结果
            try:
                result = asyncio.run(mcp_server_streamable(query))
            except Exception as e:
                logger.error(f"MCP 联网搜索调用异常：{e}", exc_info=True)
                result = None

            #结果解析（含错误体、空内容、非法 JSON 等边界）
            web_search_docs = parse_web_search_docs(result)
            logger.info(f"通过MCP WebSearch获取到的文档内容: {web_search_docs}")
    finally:
        add_done_task(state["session_id"],sys._getframe().f_code.co_name,state.get("is_stream"))

    print("---node-web-search-mcp处理结束---")
    return {
        "web_search_docs": web_search_docs,

    }


if __name__ == '__main__':
    # 测试代码：单独运行该文件时，验证MCP搜索功能是否正常
    print("\n" + "=" * 50)
    print(">>> 启动 node_web_search_mcp 本地测试")
    print("=" * 50)

    test_state = {
        "session_id": "test_mcp_session",
        "rewritten_query": "HAK 180 在出厂默认状态下，若想在纸张上只把烫金膜转印到顶部 50 mm–170 mm 的局部区域，应在操作面板上如何设置",
        "is_stream": False
    }

    try:
        # 调用MCP搜索节点函数，执行测试
        result_state = node_web_search_mcp(test_state)

        print("\n" + "=" * 50)
        print(">>> 测试结果摘要:")
        search_results = result_state.get('web_search_docs', [])
        print(f"搜索结果数量: {len(search_results)}")
        if search_results:
            print("首条结果预览:")
            print(json.dumps(search_results[0], indent=2, ensure_ascii=False))
        else:
            print("未获取到搜索结果")
        print("=" * 50)

    except Exception as e:
        logger.exception(f"测试运行期间发生未捕获异常: {e}")
