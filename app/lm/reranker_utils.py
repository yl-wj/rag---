from FlagEmbedding import FlagReranker
from app.conf.reranker_config import reranker_config
from app.core.logger import logger
from app.lm.model_init_lock import MODEL_INIT_LOCK, assert_weights_materialized

_reranker_model = None

def get_reranker_model():
    global _reranker_model
    if _reranker_model is not None:
        return _reranker_model

    # 与 BGE-M3 共用同一把锁：两者都走 accelerate 的 init_empty_weights，
    # 并行首次加载会互相污染（参数残留在 meta 设备上）
    with MODEL_INIT_LOCK:
        if _reranker_model is not None:
            logger.debug("重排模型已由其它线程初始化完成，直接复用")
            return _reranker_model

        try:
            reranker_model = FlagReranker(
                model_name_or_path=reranker_config.bge_reranker_large,
                device=reranker_config.bge_reranker_device,
                use_fp16=reranker_config.bge_reranker_fp16
            )
            # 校验权重确实落到设备上，避免把 meta 状态的坏实例缓存成单例
            assert_weights_materialized(getattr(reranker_model, "model", None), "bge-reranker")
            _reranker_model = reranker_model
            logger.success("重排模型初始化成功")
            return _reranker_model
        except Exception as e:
            _reranker_model = None
            logger.error(f"重排模型初始化失败：{str(e)}", exc_info=True)
            raise
