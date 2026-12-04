> **🔬 独立子项目入口：科学论文多模态循证智能体（MARS-MM · Evidence Lab）**
> 完整覆盖 **300 篇 13 领域多模态知识库与图表治理**、**`Qwen3.5-9B` 零泄漏 QLoRA 微调（盲测 `0.8837 → 0.9717`）** 及 **本地 7 套件 + 真多模态 Harness 端到端验收**，详见 👉 **[science_agent/README.md](science_agent/README.md)**。

---

# 言陵智库 · 设备手册知识库问答系统

基于 **LangGraph + Milvus + BGE-M3** 的文档知识库系统，包含「文档导入」和「检索问答」两条完整流水线：

把设备手册（PDF / Markdown）解析、切分、向量化后写入 Milvus；用户提问时走
**商品名识别 → 多路召回（混合检索 / HyDE / 联网搜索）→ RRF 融合 → Cross-Encoder 重排 → LLM 作答**，
支持 SSE 流式推送进度与答案、历史会话持久化。

```
doc/*.pdf ──► 导入服务 :8000 ──► MinerU 解析 ──► 切分 ──► BGE-M3 向量化 ──► Milvus / MinIO
                                                                                  │
用户提问 ──► 问答服务 :8008 ──► 多路召回 ──► RRF ──► Rerank ──► Qwen ──► 答案 + 引用图片 ◄┘
```

## 能力概览

| 环节 | 能力 |
| --- | --- |
| 文档解析 | PDF → Markdown（MinerU API）、Markdown 直读；图片抽取、视觉模型打标、上传 MinIO 后回填网络地址 |
| 文档切分 | 按 Markdown 标题层级切分，长块二次切分、短块合并，保留 `title` / `parent_title` 层级信息 |
| 主体识别 | LLM 从切片中识别商品/设备名称，写入 `kb_item_names`，供检索时按主体过滤 |
| 向量化 | BGE-M3 同时产出 **稠密向量（1024 维，语义）+ 稀疏向量（关键词权重）**，稠密向量做 L2 归一化 |
| 混合检索 | Milvus 稠密 + 稀疏双路检索，`WeightedRanker` 加权融合（问答默认 0.9 / 0.1） |
| 增强召回 | HyDE（先让 LLM 生成假设性答案再检索）、百炼 MCP 联网搜索补充 |
| 精排 | `bge-reranker-large` Cross-Encoder 打分 + 防断崖 TopK（最多 10 条、最少 1 条，相对 0.25 / 绝对 0.5） |
| 生成 | Qwen 生成答案，自动提取并附加图片区块；支持 SSE 流式输出 |
| 会话 | MongoDB 保存历史对话，作为多轮问答上下文 |
| 工程 | FastAPI + 内置页面、内存态任务进度、日志分级落盘 |

## 目录结构

```
rag_repository/
├─ app/
│  ├─ conf/                         # 各组件配置对象（从 .env 读取）
│  ├─ core/                         # 日志、Prompt 加载
│  ├─ clients/                      # Milvus / MinIO / MongoDB / Neo4j 客户端封装
│  ├─ lm/                           # LLM、BGE-M3、Reranker 模型入口
│  │  └─ model_init_lock.py         # 本地模型初始化全局锁（见「关键实现」）
│  ├─ import_process/               # 【导入链路】
│  │  ├─ api/import_server.py       #   导入服务入口 :8000
│  │  ├─ agent/main_graph.py        #   LangGraph 编排
│  │  ├─ agent/state.py             #   导入流程状态定义
│  │  ├─ agent/nodes/               #   各处理节点
│  │  └─ page/import.html           #   上传页面
│  ├─ query_process/                # 【问答链路】
│  │  ├─ api/query_server.py        #   问答服务入口 :8008
│  │  ├─ agent/main_graph.py        #   LangGraph 编排
│  │  ├─ agent/nodes/               #   各处理节点
│  │  ├─ sse/                       #   SSE 分步实现（参考）
│  │  └─ page/chat.html             #   对话页面
│  ├─ tool/                         # 模型下载脚本
│  ├─ utils/                        # 任务状态、SSE、路径、格式化等工具
│  ├─ web/assets/                   # 页面共享的样式、图标和交互
│  └─ test/                         # 流程级测试脚本
├─ doc/                             # 待导入的原始手册（PDF）
├─ prompts/                         # 提示词模板（与代码解耦，可热改）
├─ output/                          # 导入过程中的中间产物（按日期 / task_id 分目录）
├─ logs/                            # 应用日志（按天切分）
├─ volumes/                         # Docker 数据落盘目录
├─ Dockerfile                      # CPU 后端与存储初始化镜像
├─ docker-compose.yml              # 前端、两个 API 与全部基础服务
├─ deploy/                         # Nginx 配置、前端镜像与部署说明
├─ .env.example                    # 配置模板
└─ .env                             # 应用配置（含密钥，勿提交）
```

## 业务流程

### 导入链路（`app/import_process`）

```
node_entry ──► node_pdf_to_md ──► node_md_img ──► node_document_split
 文件校验        PDF→MD(MinerU)    图片打标+MinIO     按标题切分
                                                     │
                    node_import_milvus ◄── node_bge_embedding ◄── node_item_name_recognition
                      写 kb_chunks          稠密+稀疏向量           主体名识别 → kb_item_names
```

- 输入 `.md` 时跳过 `node_pdf_to_md`，其余流程一致（由 `node_entry` 的 `router_after_entry` 决定走向）。
- 每个节点通过 `task_utils` 记录「运行中 / 已完成」，供前端轮询 `/status/{task_id}` 展示进度。

### 问答链路（`app/query_process`）

```
用户提问
   │
   ▼
node_item_name_confirm ── 取历史会话(MongoDB) → LLM 抽取商品名 + 改写问题 → 匹配 kb_item_names
   │
   ├─ 命中商品 ─► 三路并行召回
   │                ├─ node_search_embedding        问题向量 → kb_chunks 混合检索（稠密0.9 / 稀疏0.1）
   │                ├─ node_search_embedding_hyde   HyDE 假设性答案 → kb_chunks 混合检索
   │                └─ node_web_search_mcp          MCP 联网搜索（异常自动降级为空）
   │                         │
   │                         ├─ 两路向量检索结果 ─► node_rrf   倒数排名融合（k=60，两路等权）
   │                         └─ 联网结果 ────────────────┐
   │                                                     ▼
   │                                             node_rerank   合并后 Cross-Encoder 精排 + 防断崖 TopK
   │                                                     ▼
   └─ 未命中商品 ───────────────────────────────────► node_answer_output   组装 Prompt → LLM 作答 → END
```

未识别到明确商品名时，`router` 直接跳到 `node_answer_output`，向用户追问具体设备。

## 快速开始（Docker）

前端、问答 API、文档导入 API、MinIO、Milvus、etcd、MongoDB 和 Attu 均由 Docker Compose 启动，无需在宿主机分别运行 Python 服务。

### 1. 准备配置与模型

安装并启动 Docker Desktop（Linux 容器模式，支持 Compose V2+）；建议为 Docker 提供至少 16 GB 内存。
如果已有 `.env`，保留原配置；新环境从模板复制：

```powershell
Copy-Item .env.example .env
```

在 `.env` 中填写 `OPENAI_API_KEY`（百炼问答与联网搜索）和 `MINERU_API_TOKEN`（PDF 解析），并将以下两个变量指向宿主机上已有的模型目录：

```dotenv
BGE_M3_PATH=D:/ai_models/modelscope_cache/models/models/BAAI--bge-m3/snapshots/master
BGE_RERANKER_LARGE=D:/ai_models/modelscope_cache/models/rerank/models/BAAI--bge-reranker-large/snapshots/master
```

目录中应包含 `config.json` 和完整模型权重。容器分别挂载到 `/models/bge-m3`、`/models/reranker`，按 CPU 模式离线加载。
没有模型时，可先使用 `app/tool/download_bgem3.py` 与 `app/tool/download_reranker.py` 下载；下载后的实际路径填入上述配置。

### 2. 一条命令启动全部服务

在项目根目录运行：

```powershell
docker compose up -d --build
docker compose ps --all
```

首次需要下载依赖和镜像。存储初始化任务 `minio-init` 成功后显示 `Exited (0)`，其余服务持续运行。
Compose 会等待数据库健康与存储桶准备完成，再启动两个 API 和前端。

### 3. 打开工作台

| 页面 | 默认地址 |
| --- | --- |
| 知识问答 | <http://localhost:8080/> |
| 文档导入 | <http://localhost:8080/import> |
| 查询监控 | <http://localhost:8080/monitor> |
| Attu 向量库管理 | <http://localhost:8081/login>（首次创建管理员） |
| MinIO 控制台 | <http://localhost:9001/> |

先导入 PDF / Markdown 文档，再在知识问答里提问。前端统一通过 Nginx 访问两个 API，实时回答保持 SSE 流式传输，参考图片通过 `/files/` 同源访问。

```powershell
docker compose logs -f query-api import-api  # 查看应用日志
docker compose stop                         # 停止服务，保留数据
docker compose up -d                         # 再次启动
docker compose up -d --build                 # 更新页面或代码后重建
```

端口、模型挂载、持久化和开发模式详见 [Docker 部署说明](deploy/README.md)。

## 接口说明

### 导入服务（默认 `127.0.0.1:8000`）

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/import` | 文件上传页面 |
| POST | `/upload` | 多文件上传（`multipart/form-data`，字段名 `files`），立即返回 `task_ids`，后台异步执行导入图 |
| GET | `/status/{task_id}` | 任务状态：`status` + `done_list`（已完成节点，中文）+ `running_list`（运行中节点） |

```powershell
curl.exe -X POST "http://127.0.0.1:8000/upload" -F "files=@doc\hak180使用说明书.pdf"
curl.exe "http://127.0.0.1:8000/status/<task_id>"
```

### 问答服务（默认 `127.0.0.1:8008`）

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/health` | 健康检查 |
| GET | `/chat.html` | 对话页面 |
| POST | `/query` | 提问：`{"query": "...", "session_id": "...", "is_stream": false}`；`is_stream=true` 时任务转后台，前端需再连 `/stream/{session_id}` |
| GET | `/stream/{session_id}` | SSE 长连接，事件类型：`ready` / `progress` / `delta` / `final` / `error` |
| GET | `/history/{session_id}?limit=10` | 最近的会话记录 |
| DELETE | `/history/{session_id}` | 清空该会话历史 |

```powershell
$body = @{ query = "HAK 180 烫金机怎么操作？"; session_id = "demo-001"; is_stream = $false } | ConvertTo-Json
Invoke-RestMethod -Uri "http://127.0.0.1:8008/query" -Method Post `
  -ContentType "application/json; charset=utf-8" `
  -Body ([System.Text.Encoding]::UTF8.GetBytes($body))
```

## 数据存储

| 存储 | 位置 | 内容 |
| --- | --- | --- |
| Milvus | 集合 `kb_chunks` | 切片主表：`chunk_id`(INT64 主键、自增) / `file_title` / `item_name` / `content` / `title` / `parent_title` / `part` / `dense_vector`(FLOAT_VECTOR 1024) / `sparse_vector`(SPARSE_FLOAT_VECTOR)；稠密索引 HNSW + COSINE |
| Milvus | 集合 `kb_item_names` | 每个文档的主体名及其向量，用于「提问商品名 → 标准商品名」匹配 |
| Milvus | 集合 `kb_graph_entity_names` | 预留（实体名称），当前未使用 |
| MinIO | 桶 `knowledge-base-files` | 手册图片，桶策略为匿名只读，可直接拼 URL 访问 |
| MinIO | 桶 `milvus` | Milvus 内部段文件，勿手工改动 |
| MongoDB | `kb002.chat_message` | 历史会话：`session_id` / `role` / `text` / `rewritten_query` / `item_names` / `ts` |

集合 schema 与索引在首次导入时自动创建（`node_import_milvus.py`），无需手工建表。

## 配置项说明

**大模型与外部服务**

| 变量 | 说明 |
| --- | --- |
| `OPENAI_API_KEY` | 阿里云百炼 API Key，LLM 与 MCP 联网搜索共用 |
| `OPENAI_BASE_URL` | OpenAI 兼容端点，默认 `https://dashscope.aliyuncs.com/compatible-mode/v1` |
| `LLM_DEFAULT_MODEL` | 问答 / 改写 / 识名主模型，默认 `qwen-flash` |
| `VL_MODEL` | 图片理解模型，默认 `qwen3-vl-flash` |
| `LLM_DEFAULT_TEMPERATURE` | 采样温度，默认 `0.1` |
| `MCP_DASHSCOPE_BASE_YRL_STREAMABLE` | 联网搜索 MCP（StreamableHttp）地址，工具名固定为 `search_pro` |
| `MINERU_API_TOKEN` / `MINERU_BASE_URL` | MinerU 服务凭据与地址（PDF 转 Markdown） |
| `NEO4J_*` | 预留，当前流程未接入图数据库 |

**本地模型**

| 变量 | 说明 |
| --- | --- |
| `BGE_M3_PATH` | BGE-M3 本地目录；留空则回落到 `BGE_M3` 自动下载 |
| `BGE_M3` | 仓库名，默认 `BAAI/bge-m3` |
| `BGE_DEVICE` / `BGE_FP16` | 运行设备（`cpu` / `cuda:0`）与半精度开关；CPU 上建议 `0` |
| `BGE_RERANKER_LARGE` | bge-reranker-large 本地目录 |
| `BGE_RERANKER_DEVICE` / `BGE_RERANKER_FP16` | 同上 |
| `MODELSCOPE_CACHE` / `HF_HOME` | 模型缓存目录 |
| `MODELSCOPE_OFFLINE` | `1` 表示只用本地模型，不联网拉取 |

**存储**

| 变量 | 说明 |
| --- | --- |
| `MILVUS_URL` | Milvus 地址，本地编排为 `http://127.0.0.1:19530` |
| `CHUNKS_COLLECTION` / `ITEM_NAME_COLLECTION` | 切片集合、主体名集合名称 |
| `ENTITY_NAME_COLLECTION` | 预留集合名 |
| `MONGO_URL` | 连接串；账号建在 `admin` 库时**必须带 `authSource=admin`** |
| `MONGO_DB_NAME` | 历史会话库名，默认 `kb002` |
| `MINIO_ENDPOINT` / `MINIO_ACCESS_KEY` / `MINIO_SECRET_KEY` | MinIO 地址与凭据 |
| `MINIO_BUCKET_NAME` / `MINIO_IMG_DIR` | 图片桶名与桶内目录前缀 |
| `MINIO_SECURE` | `False` 走 HTTP，`True` 走 HTTPS |

**日志**

| 变量 | 说明 |
| --- | --- |
| `LOG_CONSOLE_ENABLE` / `LOG_CONSOLE_LEVEL` | 控制台日志开关与级别 |
| `LOG_FILE_ENABLE` / `LOG_FILE_LEVEL` | 文件日志开关与级别 |
| `LOG_FILE_RETENTION` | 日志保留时长，如 `7 days`（自动清理过期文件） |

> 暂未接入代码的预留项（写在 `.env` 里也不会生效）：
> `EMBEDDING_DIM`、`MILVUS_METRIC_TYPE`、`MILVUS_MIN_COSINE_SCORE`、`ITEM_NAME_DIAG`、`MD_ROOT_DIR`、`MCP_DASHSCOPE_BASE_URL`。

## 关键实现

**本地模型初始化锁（重要）**　`app/lm/model_init_lock.py`

FlagEmbedding → transformers → accelerate 加载模型时会**进程级** monkey-patch
`torch.nn.Module.register_parameter`（`accelerate.big_modeling.init_on_device`），该补丁不是线程安全的。
问答图里 `node_search_embedding` 与 `node_search_embedding_hyde` 是并行分支，首个请求会同时触发模型懒加载，
导致其中一份模型的参数停留在 `meta` 设备上，随后 `model.to("cpu")` 抛出：

```
NotImplementedError: Cannot copy out of meta tensor; no data!
Please use torch.nn.Module.to_empty() instead of torch.nn.Module.to()
```

因此 `get_bge_m3_ef()` / `get_reranker_model()` 共用同一把 `MODEL_INIT_LOCK`，加载完成后调用
`assert_weights_materialized()` 体检，失败时不会把半成品缓存成单例。
**新增其它本地 torch 模型加载点时，请同样套用这把锁。**

**两级融合**　第一级是 Milvus 内部的混合检索：`WeightedRanker` 融合稠密/稀疏两路，权重 `(0.9, 0.1)`
（`node_search_embedding.py` / `node_search_embedding_hyde.py`）。第二级是 `node_rrf`：
把「普通检索」与「HyDE 检索」结果按倒数排名融合（`k=60`，两路等权），此时联网结果还未参与；
联网文档由 `node_rerank.step_1_merge_rrf_mcp` 与 RRF 结果合并后再统一精排。

**稀疏向量归一化**　BGE-M3 输出的稀疏权重经 `app/utils/normalize_sparse_vector.py` 归一化后再入库；
`generate_embeddings()` 会把 `np.int64` / `np.float32` 转成 Python 原生类型，避免字典 key 不可哈希或 JSON 序列化失败。

**多路去重**　RRF 以 `chunk_id` 为聚合键，同一片段被多路召回时合并计分，避免答案出现重复引用。

**空召回短路**　`node_rerank` 在 `doc_list` 为空时直接跳过重排，既避免对空列表调用 Cross-Encoder 报
`IndexError`，也避免无意义地加载上 GB 的重排模型。

**提示词外置**　所有 Prompt 放在 `prompts/*.prompt`，由 `app/core/load_prompt.py` 按名加载，改提示词无需改代码。

## 服务编排（Docker Compose）

```text
浏览器 :8080 → frontend（Nginx）
                 ├─ /api/query/*  → query-api:8008 → MongoDB / Milvus / 外部 LLM
                 ├─ /api/import/* → import-api:8000 → MinerU / Milvus / MinIO
                 └─ /files/*      → minio:9000

milvus → etcd + minio       attu:3000 → milvus:19530
```

| 服务 | 默认宿主端口 | 作用 |
| --- | --- | --- |
| `frontend` | 8080 | 三个页面、API 反向代理、图片访问 |
| `query-api` | 8008（仅本机） | 问答、SSE、历史会话与查询监控 |
| `import-api` | 8000（仅本机） | 文档上传与导入进度 |
| `minio` | 9000 / 9001（仅本机） | 图片与 Milvus 对象数据 |
| `minio-init` | 无 | 轻量一次性任务：建桶、设置应用图片只读策略 |
| `etcd` | 仅容器网络 | Milvus 元数据 |
| `milvus` | 19530 / 9091（仅本机） | 向量检索 |
| `mongodb` | 27017（仅本机） | 历史对话 |
| `attu` | 8081（仅本机） | 支持 Milvus 3.x 的可视化客户端 |

两个 API 使用同一份 CPU 运行时镜像，各运行一个 worker；任务进度和 SSE 队列保存在进程内存里。
所有配置统一从项目根 `.env` 读取，容器内的存储地址由 Compose 改写成服务名。
旧的 `deploy/.env` 不再作为默认入口，其中相对路径和 Attu 端口不适用于当前编排；需要自定义的变量请放到根 `.env`。

`volumes/` 保留数据库和对象存储，`output/` 保留上传与解析文件，`logs/` 保留应用日志；模型以只读方式挂载，不复制进镜像。
`docker compose down` 会移除容器，保留这些目录和命名卷。不要使用 `down -v` 清理有用的模型缓存与 Attu 配置。

Attu 默认连接 `milvus:19530`，访问 <http://localhost:8081/login> 首次创建管理员后使用。
其版本与环境变量按 [Attu 官方说明](https://github.com/zilliztech/attu#quick-start) 配置；服务启动条件参考 [Docker Compose 文档](https://docs.docker.com/compose/how-tos/startup-order/)。

MongoDB 账号从 `MONGO_ROOT_USER` / `MONGO_ROOT_PASSWORD` 读取；已有数据目录的账号保持原值，修改 `.env` 不会自动更改数据库中已有账号。

## 验证部署

```powershell
docker compose config --quiet
docker compose ps --all
Invoke-RestMethod http://localhost:8080/healthz
Invoke-RestMethod http://localhost:8080/api/query/health
Invoke-RestMethod http://localhost:8080/api/import/health
Invoke-RestMethod http://localhost:9091/healthz
```

也可以在运行中的问答容器检查现有集合：

```powershell
docker compose exec query-api python -c "from pymilvus import MilvusClient; print(MilvusClient(uri='http://milvus:19530').list_collections())"
```

## 排障

**服务启动类**

- **`ModuleNotFoundError: No module named 'app'`**：用 `python -m app.xxx.xxx_server` 启动，不要直接跑文件路径。
- **`/status` 一直为空或停在 processing**：任务状态保存在进程内存里，多 worker / 多进程部署读不到；服务重启后历史状态也会清空。
- **端口占用**：导入服务 8000、问答服务 8008、前端 8080、Attu 8081、
  Milvus 19530、MinIO 9000/9001、MongoDB 27017。
  用 `Get-NetTCPConnection -LocalPort <端口> -State Listen | Select OwningProcess` 定位占用进程。

**模型与检索类**

- **`Cannot copy out of meta tensor`**：并发首次加载本地模型所致，已通过 `MODEL_INIT_LOCK` 修复；
  自行新增 torch 模型加载点时记得同样加锁。
- **`list index out of range`（rerank 阶段）**：召回为空时仍调用重排模型所致，`node_rerank.py` 已加空结果短路。
- **答案答非所问 / 提示词里「用户问题」为空**：检查 `/query` 写入初始状态时用的是 `original_query=`（字段名不一致会让用户问题整条链路丢失），
  以及 `node_item_name_confirm` 是否返回了完整 state 而不是写死的占位值。
- **`kb_chunks` 检索恒为 0 条**：检索表达式是 `item_name in [...]`，先确认主体名识别结果和集合里的 `item_name` 是否对得上，
  商品名错了会直接把结果过滤干净。
- **首次提问很慢**：BGE-M3（约 2.3 GB）与 Reranker（约 1.3 GB）是懒加载，第一个请求需要等模型载入，属正常现象。
- **显存 / 内存不足**：把 `BGE_DEVICE`、`BGE_RERANKER_DEVICE` 设为 `cpu`，并保持 `BGE_FP16=0`、`BGE_RERANKER_FP16=0`。

**基础设施类**

- **9000/9001 端口被占用**：之前手工 `docker run` 的 `minio` 容器会抢端口，
  先 `docker stop minio; docker rm minio`（数据在 `./volumes/minio/data`，不会丢），再 `docker compose up -d`。
- **27017 端口被占用**：本机装过 MongoDB 服务（Windows 服务里通常叫 `MongoDB`）时会和容器抢 27017。
  要么 `Stop-Service MongoDB` 停掉本机服务，要么在 `.env` 加 `MONGO_PORT=27018` 并同步改 `MONGO_URL`。
- **拉镜像卡死不动**：检查 Docker Desktop → Settings → Resources → Proxies，HTTP/HTTPS 代理是否指向了没人监听的端口
  （本机代理端口会变，例如 `127.0.0.1:7890` 失效、实际在 `127.0.0.1:12000`）。代理不对时表现就是 `docker pull` 一直无输出。
- **MongoDB 起不来、日志报 `Illegal instruction`**：老 CPU 上 MongoDB 5.0+ 需要 AVX，把 `MONGO_IMAGE` 换成 `mongo:4.4` 试试。
- **Milvus 起不来、日志报 CPU 指令集**：Milvus 需要支持 AVX2 的 CPU（`docker compose logs milvus`）。
- **改完 `.env` 没生效**：compose 变量在启动时读取，需 `docker compose up -d` 重建容器；应用侧配置则需重启服务。
- **想彻底重置 Milvus**：`docker compose down` 后删掉 `./volumes/milvus` 与 `./volumes/etcd`，再启动。

**切换远端 / 本地 Milvus**：`MILVUS_URL` 指向哪套，应用就用哪套。本地 Milvus 初始是空的，
`kb_chunks`、`kb_item_names` 需要重新跑导入流程生成；远端那套的历史数据不会自动同步，两套可以并存（改配置后重启服务即可切换）。

## 开发与测试

```powershell
# 问答全流程（会真实调用 LLM / Milvus / MongoDB）
& .\.venv\Scripts\python.exe -m app.test.test_query_graph

# 导入全流程（main_graph 自带 __main__ 测试分支）
& .\.venv\Scripts\python.exe -m app.import_process.agent.main_graph

# 单个节点自测（每个节点文件都带 __main__ 示例，可直接运行）
& .\.venv\Scripts\python.exe -m app.query_process.agent.nodes.node_rerank
```

排查线上问题时按这个顺序看：`logs/app_YYYYMMDD.log`（应用日志，含各节点输入输出摘要）
→ `docker compose logs milvus` / `mongodb` → 前端 SSE 事件流。

## 注意事项

- `.env` 含真实密钥；现有 `.gitignore` 和 `.dockerignore` 已排除本地配置、数据库、模型与运行产物。
- `output/` 与 `logs/` 会随使用持续增长，注意定期清理。
- 切分长度、检索权重、重排阈值等参数集中在各节点文件顶部或 `app/clients/milvus_utils.py`，按业务语料调整更合适。
- 任务状态与 SSE 队列目前是**单进程内存态**实现，若要多 worker / 多机部署，需替换为 Redis 等外部状态存储。
