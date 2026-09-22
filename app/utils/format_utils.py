"""
JSON 格式化工具模块

提供统一的 JSON 序列化和格式化功能，确保项目中 JSON 输出的一致性
"""

import json
from typing import Any, Dict, List


# 状态摘要中单字段预览的最大字符数，防止长文本刷屏
_MAX_PREVIEW_CHARS = 30


def _brief(value: Any, max_chars: int = _MAX_PREVIEW_CHARS) -> str:
    """把字段值压缩成单行短文本，超长则截断加省略号"""
    text = " ".join(str(value).split())
    if len(text) > max_chars:
        return text[:max_chars] + "..."
    return text


def summarize_state(state: Dict[str, Any]) -> str:
    """
    生成工作流状态摘要（单行、精简），专供日志打印使用

    设计目的：
        直接打印整个 state 会把 chunks 里的稠密/稀疏向量全部展开，
        控制台会被几十万字符的向量数据淹没。这里只输出关键字段的规模信息，
        既能确认节点执行结果，又不会刷屏。

    Args:
        state: ImportGraphState 工作流状态字典

    Returns:
        形如 "task_id=xxx，file_title=xxx，item_name=xxx，chunks=12，向量化=12/12" 的摘要字符串

    Example:
        >>> summarize_state({"task_id": "001", "item_name": "万用表", "chunks": [{"chunk_id": "1"}]})
        'task_id=001，item_name=万用表，chunks=1，已入库=1/1'
    """
    if not isinstance(state, dict):
        return _brief(state)

    parts: List[str] = []

    # 1. 标识类字段：任务ID、文档标题、商品名
    for field in ("task_id", "file_title", "item_name"):
        value = state.get(field)
        if value:
            parts.append(f"{field}={_brief(value)}")

    # 2. 文本类字段：只打印长度，不打印内容
    md_content = state.get("md_content")
    if md_content:
        parts.append(f"md_content={len(md_content)}字符")

    # 3. 切片类字段：只统计数量与向量化/入库进度，不打印向量本体
    chunks = state.get("chunks")
    if isinstance(chunks, list):
        parts.append(f"chunks={len(chunks)}")
        if chunks:
            vectorized = sum(
                1 for chunk in chunks
                if isinstance(chunk, dict)
                and chunk.get("dense_vector") is not None
                and chunk.get("sparse_vector") is not None
            )
            stored = sum(
                1 for chunk in chunks
                if isinstance(chunk, dict) and chunk.get("chunk_id") is not None
            )
            if vectorized:
                parts.append(f"已向量化={vectorized}/{len(chunks)}")
            if stored:
                parts.append(f"已入库={stored}/{len(chunks)}")

    return "，".join(parts) if parts else "（空状态）"


def format_state(state: Dict[str, Any], indent: int = 4) -> str:
    """
    专门用于格式化工作流状态（ImportGraphState）

    Args:
        state: ImportGraphState 工作流状态字典
        indent: JSON 缩进空格数，默认 4

    Returns:
        格式化后的 JSON 字符串

    Example:
        >>> state = {"task_id": "001", "pdf_path": "test.pdf"}
        >>> print(format_state(state))
        {
            "task_id": "001",
            "pdf_path": "test.pdf"
        }
    """

    return json.dumps(state, indent=indent, ensure_ascii=False)


def format_json(data: Any, indent: int = 4, ensure_ascii: bool = False) -> str:
    """
    通用 JSON 格式化函数

    Args:
        data: 需要格式化的数据（字典、列表等可序列化对象）
        indent: JSON 缩进空格数，默认 4
        ensure_ascii: 是否转义非 ASCII 字符，默认 False（保留中文等字符）

    Returns:
        格式化后的 JSON 字符串

    Example:
        >>> data = {"name": "测试", "value": 123}
        >>> print(format_json(data))
        {
            "name": "测试",
            "value": 123
        }
    """
    return json.dumps(data, indent=indent, ensure_ascii=ensure_ascii)

