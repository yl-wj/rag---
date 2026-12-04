# 科学论文 RAG 智能体架构

根据当前 `app/science_agent/` 实现绘制，覆盖科学论文工作台、导入、检索、图谱和问答流程。原手册 RAG 保持独立。

## 项目整体架构

![科学论文 RAG 智能体整体架构](diagrams/architecture.png)

[高清 SVG](diagrams/architecture.svg) · [PNG 图片](diagrams/architecture.png) · [可编辑 Mermaid 源文件](diagrams/architecture.mmd)

系统有两条主要流程：

1. **论文导入**：
   - **批量导入（主链路）**：通过 `ingest-mars-mm` 批量导入 MARS-MM 300 篇多模态论文（13 个功能材料领域、`data.json` 结构化证据与 MARS 轨迹、原图资产、JATS XML 无损表格与原文 PDF 映射）→ 向量、全文索引和功能图谱 → MySQL 事务提交。
   - **增量上传（补充链路）**：工作台支持手工上传单篇 PDF → 校验黑名单与去重 → PyMuPDF 按页切分与图片提取 → 可选 LLM 抽取 MARS 路径 → MySQL 事务提交。
2. **在线问答**：研究问题 → LangGraph 9 节点工作流规划论文/领域范围 → 受限工具三路 RRF 检索、MARS 路径追踪与原文/原图打开 → 覆盖检查与扩搜 → Qwen3.5-9B 多模态读图观测账本与条件门控 `G(i,j)` → 模型综合或原文摘录 → 引用、原图及语料版本审计 → 返回回答、来源、边界和轨迹。

三篇架构参考论文只指导工具约束、功能角色和来源组织，导入器按 [design_references.json](design_references.json) 中的文件 SHA-256 强制拦截，不混入检索语料。

## retrieval.py 的内部流程

![混合检索与证据工作区](diagrams/retrieval.png)

[高清 SVG](diagrams/retrieval.svg) · [PNG 图片](diagrams/retrieval.png) · [可编辑 Mermaid 源文件](diagrams/retrieval.mmd)

图中三路召回对应默认 `hybrid` 模式。`vector` 只做向量召回，并跳过路径追踪；`graph` 只做图谱召回，随后可以追踪路径。

`ScientificRetriever` 负责召回、排序与功能路径查询；`EvidenceWorkspace` 保存每次问答的候选、已暴露编号、已打开原文、路径和工具轨迹。`agent.py` 决定何时调用这些动作，以及是否需要一次补充检索。

加权 RRF 使用各通道排名融合：`score(d) = Σ weight(channel) / (60 + rank(d, channel))`。当前向量、全文和图谱权重分别是 `1.0 / 1.0 / 0.75`。融合后执行名称约束、相关性过滤、主题覆盖排序和论文多样性调整，默认返回 8 条候选。

三种工具共用最多 6 次调用的预算。检索和路径查询负责暴露证据编号，`inspect_evidence` 只能打开本次已暴露编号，每次最多 12 条。最终引用必须来自已打开原文；跨论文主题联系仍标为待验证候选。

## 模块与代码对应

| 架构职责 | 主要代码 |
| --- | --- |
| 工作台与独立 API | [web/](../app/science_agent/web/)、[api.py](../app/science_agent/api.py) |
| MARS-MM 批量导入、XML 表格提取与单篇 PDF 解析 | [ingest.py](../app/science_agent/ingest.py) |
| 向量编码（BGE-M3 / TF-IDF）、词项及双语术语 | [embeddings.py](../app/science_agent/embeddings.py)、[text.py](../app/science_agent/text.py) |
| 功能关系抽取、原文锚点与 MARS 知识图谱 | [extraction.py](../app/science_agent/extraction.py)、[knowledge.py](../app/science_agent/knowledge.py) |
| Qwen3.5-9B 多模态读图、观测账本与条件门控 `G(i,j)` | [multimodal.py](../app/science_agent/multimodal.py) |
| LangGraph 9 节点编排、覆盖检查和补充检索 | [agent.py](../app/science_agent/agent.py) |
| 三路检索、RRF、路径追踪及证据工作区 | [retrieval.py](../app/science_agent/retrieval.py) |
| 模型综合、对比表、原文摘录和引用审计 | [generation.py](../app/science_agent/generation.py)；版本检查与记录保存由 `agent.py` 完成 |
| 统一数据访问、MySQL 适配和实例管理 | [store.py](../app/science_agent/store.py)、[mysql_backend.py](../app/science_agent/mysql_backend.py)、[mysql_service.py](../app/science_agent/mysql_service.py) |
| 端到端评测 Harness（本地 7 套件 + live-vlm） | [science_agent_harness/](../science_agent_harness/) |

## MySQL 中保存的内容

| 数据 | 表 |
| --- | --- |
| 论文身份与原文证据 | `papers`、`evidence` |
| 图表资产与图文双向绑定 | `paper_assets`、`evidence_assets` |
| 向量、词表和索引版本 | `vectors`、`index_meta` |
| InnoDB FULLTEXT 索引 | `evidence_fts` |
| 论文内实体、关系和 MARS 功能路径 | `nodes`、`edges`、`trajectories` |
| 问答结果及工具审计记录 | `runs` |

本机启动默认连接 `127.0.0.1:3307/science_agent`。使用 `start.ps1 -Docker` 时，工作台与独立 MySQL 分别运行在容器内；MySQL 通过 Compose 网络访问，网页默认映射到本机 8011，数据库和论文数据与本机版本分开保存。Docker 模式的完整启动说明见 [README](README.md)。

向量以 float32 BLOB 存入 MySQL，余弦相似度在应用侧计算；图谱也使用 MySQL 属性表。支持 TF-IDF 与本地 BGE-M3 1024 维稠密向量。本机和 Docker 启动都会检查后端及模型签名是否与索引一致，必要时原子重建；Docker 的 BGE 模式通过 `docker-compose.bge.yml` 只读挂载权重。引用审计验证编号与原文对齐，不执行科学结论的语义蕴含验证。
