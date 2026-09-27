"""
本地大模型的初始化保护。

FlagEmbedding / transformers 在加载模型时依赖 accelerate 的 init_empty_weights，
而 accelerate.big_modeling.init_on_device 是**进程级**地 monkey-patch
torch.nn.Module.register_parameter，本身不是线程安全的：
两个线程同时首次加载模型时，其中一份模型的参数会残留在 meta 设备上，
之后调用 model.to(device) 就会抛出
"Cannot copy out of meta tensor; no data! Please use torch.nn.Module.to_empty() ..."

LangGraph 的并行分支（例如 node_search_embedding 与 node_search_embedding_hyde）
会在首个请求时同时触发模型懒加载，因此这里用一把全局可重入锁把所有本地模型的
初始化串行化，避免 meta 设备残留。
"""

import threading

# 所有本地 torch 模型（BGE-M3、bge-reranker 等）共用的初始化锁
MODEL_INIT_LOCK = threading.RLock()


def assert_weights_materialized(module, label: str = "模型") -> None:
    """校验模型权重已真正落到设备上（防止并发初始化导致的 meta 设备残留）。

    :param module: 待校验的 torch 模块，非 torch 模块（或 None）时直接跳过
    :param label: 日志里显示的模型名称
    :raise RuntimeError: 存在残留在 meta 设备上的参数时抛出
    """
    if module is None or not hasattr(module, "named_parameters"):
        return

    meta_params = [
        name for name, param in module.named_parameters()
        if getattr(getattr(param, "device", None), "type", "") == "meta"
    ]
    if meta_params:
        raise RuntimeError(
            f"{label}有 {len(meta_params)} 个参数仍停留在 meta 设备（例如 {meta_params[0]}），"
            "说明模型权重没有真正加载完成；该实例已被丢弃，重新调用即可再次加载"
        )
