from dataclasses import dataclass
import os
from pathlib import Path
import re

from dotenv import dotenv_values


PROJECT_ROOT = Path(__file__).resolve().parents[2]

#_flag 是一个将环境变量解析为布尔开关（bool）的辅助函数
def _flag(value: str | None, default: bool = False) -> bool:
    return default if value is None else value.lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    data_dir: Path = PROJECT_ROOT / "output" / "science_agent" / "research"
    storage_backend: str = "mysql"
    mysql_host: str = "127.0.0.1"
    mysql_port: int = 3307
    mysql_database: str = "science_agent"
    mysql_user: str = "science_agent"
    mysql_password: str = ""
    embedding_backend: str = "tfidf"
    bge_model_path: str = ""
    bge_device: str = "cpu"
    bge_cpu_threads: int = 4
    bge_batch_size: int = 4
    llm_enabled: bool = True
    llm_base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    llm_api_key: str = ""
    llm_model: str = "qwen-flash"
    llm_timeout: float = 45.0
    llm_enable_thinking: bool = False
    vlm_enabled: bool = True
    vlm_base_url: str = ""
    vlm_api_key: str = ""
    vlm_model: str = ""
    vlm_timeout: float = 90.0
    vlm_max_images: int = 4
    vlm_enable_thinking: bool = False
    mars_mm_dir: str = ""
    extract_on_import: bool = True
    chunk_size: int = 1400
    chunk_overlap: int = 180
    max_papers: int = 500
    max_pages: int = 80
    max_chunks_per_paper: int = 120
    max_upload_bytes: int = 30 * 1024 * 1024
    tool_budget: int = 6

    def __post_init__(self):
        if self.storage_backend not in {"mysql", "sqlite"}:
            raise ValueError("SCIENCE_STORAGE_BACKEND 只支持 mysql 或 sqlite")
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,63}", self.mysql_database):
            raise ValueError("MySQL 数据库名称无效")
        if self.embedding_backend not in {"tfidf", "bge-m3"}:
            raise ValueError("SCIENCE_EMBEDDING_BACKEND 只支持 tfidf 或 bge-m3")
        if not 1 <= self.bge_cpu_threads <= 64 or not 1 <= self.bge_batch_size <= 128:
            raise ValueError("BGE CPU 线程数须为 1–64，批量大小须为 1–128")
        if not 400 <= self.chunk_size <= 4000:
            raise ValueError("chunk_size 必须介于 400 和 4000 之间")
        if not 0 <= self.chunk_overlap < self.chunk_size // 2:
            raise ValueError("chunk_overlap 必须小于 chunk_size 的一半")
        if not 3 <= self.tool_budget <= 6:
            raise ValueError("工具调用预算必须介于 3 和 6 之间")
        if not 1 <= self.vlm_max_images <= 6:
            raise ValueError("单次多模态图像预算须介于 1 和 6 之间")
        if min(self.max_papers, self.max_pages, self.max_chunks_per_paper) < 1:
            raise ValueError("语料规模上限必须大于零")

    @staticmethod
    def _is_local_url(url: str) -> bool:
        lower = (url or "").lower()
        return any(host in lower for host in ("127.0.0.1", "localhost", "172.", "192.168.", "10.", "0.0.0.0"))

    @property
    def database_path(self) -> Path:
        return self.data_dir / "science.sqlite3"

    @property
    def generation_available(self) -> bool:
        if not self.llm_enabled:
            return False
        if self._is_local_url(self.llm_base_url):
            return True
        return bool(self.llm_api_key)

    @property
    def resolved_vlm_base_url(self) -> str:
        return self.vlm_base_url or self.llm_base_url

    @property
    def resolved_vlm_api_key(self) -> str:
        if self.vlm_api_key:
            return self.vlm_api_key
        if self._is_local_url(self.resolved_vlm_base_url):
            return "EMPTY"
        return self.llm_api_key

    @property
    def vlm_available(self) -> bool:
        if not self.vlm_enabled:
            return False
        url = self.resolved_vlm_base_url
        if not url:
            return False
        if self._is_local_url(url):
            return True
        return bool(self.resolved_vlm_api_key) and bool(self.vlm_model)

    @classmethod
    def from_env(cls) -> "Settings":
        # Read configuration without changing the original application's environment.
        values = {
            **dotenv_values(PROJECT_ROOT / ".env"),
            **dotenv_values(PROJECT_ROOT / ".env.science"),
            **os.environ,
        }

        def get(name, fallback=""):
            return str(values.get(name) or fallback)

        data_dir = Path(get("SCIENCE_DATA_DIR", str(cls.data_dir))).expanduser()
        if not data_dir.is_absolute():
            data_dir = PROJECT_ROOT / data_dir
        return cls(
            data_dir=data_dir.resolve(),
            storage_backend=get("SCIENCE_STORAGE_BACKEND", "mysql"),
            mysql_host=get("SCIENCE_MYSQL_HOST", "127.0.0.1"),
            mysql_port=int(get("SCIENCE_MYSQL_PORT", "3307")),
            mysql_database=get("SCIENCE_MYSQL_DATABASE", "science_agent"),
            mysql_user=get("SCIENCE_MYSQL_USER", "science_agent"),
            mysql_password=get("SCIENCE_MYSQL_PASSWORD"),
            embedding_backend=get("SCIENCE_EMBEDDING_BACKEND", "tfidf"),
            bge_model_path=get("SCIENCE_BGE_MODEL_PATH", get("BGE_M3_PATH")),
            bge_device=get("SCIENCE_BGE_DEVICE", "cpu"),
            bge_cpu_threads=int(get("SCIENCE_BGE_CPU_THREADS", "4")),
            bge_batch_size=int(get("SCIENCE_BGE_BATCH_SIZE", "4")),
            llm_enabled=_flag(values.get("SCIENCE_LLM_ENABLED"), True),
            llm_base_url=get("SCIENCE_LLM_BASE_URL", get("OPENAI_BASE_URL", cls.llm_base_url)),
            llm_api_key=get("SCIENCE_LLM_API_KEY", get("OPENAI_API_KEY")),
            llm_model=get("SCIENCE_LLM_MODEL", get("LLM_DEFAULT_MODEL", "qwen-flash")),
            llm_timeout=float(get("SCIENCE_LLM_TIMEOUT", "45")),
            llm_enable_thinking=_flag(values.get("SCIENCE_LLM_ENABLE_THINKING"), False),
            vlm_enabled=_flag(values.get("SCIENCE_VLM_ENABLED"), True),
            vlm_base_url=get("SCIENCE_VLM_BASE_URL", ""),
            vlm_api_key=get("SCIENCE_VLM_API_KEY", ""),
            vlm_model=get("SCIENCE_VLM_MODEL", get("VL_MODEL", "")),
            vlm_timeout=float(get("SCIENCE_VLM_TIMEOUT", "90")),
            vlm_max_images=int(get("SCIENCE_VLM_MAX_IMAGES", "4")),
            vlm_enable_thinking=_flag(values.get("SCIENCE_VLM_ENABLE_THINKING"), False),
            mars_mm_dir=get("SCIENCE_MARS_MM_DIR", ""),
            extract_on_import=_flag(values.get("SCIENCE_EXTRACT_ON_IMPORT"), True),
            chunk_size=int(get("SCIENCE_CHUNK_SIZE", "1400")),
            chunk_overlap=int(get("SCIENCE_CHUNK_OVERLAP", "180")),
            max_papers=int(get("SCIENCE_MAX_PAPERS", "500")),
            max_pages=int(get("SCIENCE_MAX_PAGES", "80")),
            max_chunks_per_paper=int(get("SCIENCE_MAX_CHUNKS_PER_PAPER", "120")),
            tool_budget=int(get("SCIENCE_TOOL_BUDGET", "6")),
        )
