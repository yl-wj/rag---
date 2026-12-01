"""Persistent corpus TF-IDF vectors, or the project's optional local BGE-M3 model."""

from collections import Counter
import hashlib
from pathlib import Path
import threading

import numpy as np

from .config import Settings
from .text import index_tokens


class EmbeddingIndex:
    def __init__(self, settings: Settings):
        self.settings = settings
        self._model = None
        self._lock = threading.Lock()

    def _bge(self):
        if self._model is not None:
            return self._model
        model_path = Path(self.settings.bge_model_path).expanduser()
        if not self.settings.bge_model_path or not (model_path / "config.json").is_file():
            raise ValueError("BGE-M3 模型目录无效；请设置 SCIENCE_BGE_MODEL_PATH，或使用默认 tfidf")
        if not any(model_path.glob("*.safetensors")) and not any(model_path.glob("pytorch_model*.bin")):
            raise ValueError("BGE-M3 本地权重不完整；请先准备权重文件，本服务不会自动下载模型")
        # Reuse the original project's protection against concurrent model loading.
        from app.lm.model_init_lock import MODEL_INIT_LOCK, assert_weights_materialized
        from FlagEmbedding import BGEM3FlagModel
        import torch
        #MODEL_INIT_LOCK 是一把全局可重入线程锁，用来把本地 torch 模型（BGE-M3 等）的初始化加载串行化，
        # 避免多线程并发首次加载时因 accelerate 的非线程安全 monkey-patch 导致模型权重残留在 meta 设备上而崩溃。
        with MODEL_INIT_LOCK:
            if self._model is None:
                if self.settings.bge_device == "cpu":
                    torch.set_num_threads(self.settings.bge_cpu_threads)
                model = BGEM3FlagModel(str(model_path), devices=self.settings.bge_device, use_fp16=False)
                assert_weights_materialized(model.model, "Science BGE-M3")
                self._model = model
        return self._model
# 1.str(model_path)：本地模型目录的绝对路径；
# 2.config.read_bytes()：模型目录下 config.json 的完整内容（模型结构、维度等配置）；
# 3.stamp：目录下所有权重文件（*.safetensors、pytorch_model*.bin）的 文件名:字节大小:最后修改时间戳（L47-L48）。
    def _signature(self):
        model_path = Path(self.settings.bge_model_path).expanduser().resolve()
        config = model_path / "config.json"
        if not config.is_file():
            raise ValueError("SCIENCE_BGE_MODEL_PATH 中缺少 config.json")
        weights = sorted([*model_path.glob("*.safetensors"), *model_path.glob("pytorch_model*.bin")])
        stamp = "|".join(f"{path.name}:{path.stat().st_size}:{path.stat().st_mtime_ns}" for path in weights)
        return hashlib.sha256(str(model_path).encode() + config.read_bytes() + stamp.encode()).hexdigest()
#判断"当前已存的向量索引"是否还和"现在配置的向量后端/模型"一致
    def matches(self, meta):
        if not meta or meta.get("backend") != self.settings.embedding_backend:
            return False
        return meta["backend"] != "bge-m3" or meta.get("signature") == self._signature()

    def fit(self, texts: list[str]) -> tuple[np.ndarray, dict]:
        if not texts:
            return np.empty((0, 0), dtype=np.float32), {"backend": self.settings.embedding_backend, "dimension": 0}
        if self.settings.embedding_backend == "bge-m3":
            with self._lock:
                matrix = self._bge().encode(texts, batch_size=self.settings.bge_batch_size, max_length=1024, return_dense=True, return_sparse=False, return_colbert_vecs=False)["dense_vecs"]
            matrix = self._normalize(np.asarray(matrix, dtype=np.float32))
            return matrix, {"backend": "bge-m3", "dimension": matrix.shape[1], "signature": self._signature()}
        token_lists = [index_tokens(text) for text in texts]
        frequencies = Counter(token for tokens in token_lists for token in set(tokens))
        vocabulary = sorted(frequencies, key=lambda term: (-frequencies[term], term))[:12000]
        idf = [float(np.log((1 + len(texts)) / (1 + frequencies[term])) + 1) for term in vocabulary]
        meta = {"backend": "tfidf", "version": 1, "dimension": len(vocabulary), "vocabulary": vocabulary, "idf": idf}
        return self._tfidf(token_lists, meta), meta

    def query(self, text: str, meta: dict) -> np.ndarray:
        if meta.get("backend") != self.settings.embedding_backend:
            raise ValueError("向量后端与现有索引不一致；请运行 reindex 重建科学论文索引")
        if meta.get("dimension", 0) == 0:
            return np.empty(0, dtype=np.float32)
        if meta["backend"] == "bge-m3":
            if meta.get("signature") != self._signature():
                raise ValueError("BGE-M3 模型与索引不一致；请运行 reindex")
            with self._lock:
                matrix = self._bge().encode([text], batch_size=1, max_length=512, return_dense=True, return_sparse=False, return_colbert_vecs=False)["dense_vecs"]
            return self._normalize(np.asarray(matrix, dtype=np.float32))[0]
        return self._tfidf([index_tokens(text)], meta)[0]

    @staticmethod
    def _normalize(matrix):
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        return matrix / np.maximum(norms, 1e-12)

    def _tfidf(self, token_lists, meta):
        vocabulary = {term: i for i, term in enumerate(meta["vocabulary"])}
        idf = np.asarray(meta["idf"], dtype=np.float32)
        matrix = np.zeros((len(token_lists), len(vocabulary)), dtype=np.float32)
        for i, tokens in enumerate(token_lists):
            for token, count in Counter(tokens).items():
                if token in vocabulary:
                    column = vocabulary[token]
                    matrix[i, column] = (1 + np.log(count)) * idf[column]
        return self._normalize(matrix)
#假设词表只有 3 个词：
# vocabulary = ["sensor", "cnt", "ecg"]
# idf = [1.0, 2.0, 2.5]（sensor 常见所以 IDF 低，ecg 稀有所以 IDF 高）
# 现在有一段文本分词结果是 ["sensor", "sensor", "cnt"]（sensor 2 次，cnt 1 次，ecg 0 次）：
# 填原始权重：
# 列 0（sensor）：$(1 + \ln 2) \times 1.0 \approx 1.693$
# 列 1（cnt）：$(1 + \ln 1) \times 2.0 = 2.0$
# 列 2（ecg）：0.0
# 得到行向量 [1.693, 2.0, 0.0]
# 2.L2 归一化：
# 模长 $\sqrt{1.693^2 + 2.0^2 + 0^2} \approx 2.620$
# 除以模长得到最终向量：[0.646, 0.763, 0.0]
# 当用户问含 cnt 的问题时，查询向量在列 1 也有很高的值，两者做点积 matrix @ vector 就会得到高相似度分数，把这段论文召回出来。