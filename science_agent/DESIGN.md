# 三篇参考论文如何落实为系统设计

三篇参考材料只作为架构和方法依据。实际检索数据来自 **MARS-MM 300 篇多模态材料论文子集**（覆盖 13 个功能材料领域，由 `ingest-mars-mm` 批量入库）及工作台手工上传的增量 PDF。

三篇参考文件的内容 SHA-256 保存在 [design_references.json](design_references.json)。导入器与 Harness 都会持续校验并拒绝这些内容，即使改了文件名也不会作为研究语料入库。

| 参考材料 | 阅读后采用的设计 | 代码中的落点 |
| --- | --- | --- |
| `chen.pdf` / PathAnchor | 以问题为起点建立有界证据工作区；三个只读动作分别完成发现、路径追踪和原文/原图打开；路径是发现线索，最终引用必须来自已打开记录；保留证据边界 | `retrieval.EvidenceWorkspace`、`agent.ScientificAgent`、`generation.audit_draft`：总计最多六次工具调用，暴露编号与已打开编号分离，记录调用轨迹、原图关联和引用摘录 |
| `01_MS3_Main_Manuscript_Linenumbered.pdf` | 先取得来源证据，再标定论文内功能角色术语，最后组装有方向的功能关系；没有证据的角色、关系和条件保留缺失 | `knowledge.build_mars_mm_knowledge` 直接消费 MARS-MM 验证轨迹；增量上传 PDF 时由 `extraction.py` + `knowledge.build_knowledge` 抽取并校验原文锚点 |
| `MARS_Graph_WWW_Research_Plan_20261010.pdf` | 统一采用 `Material → Architecture → Response → System`（MARS）四层角色，保留实验条件和跨论文候选对齐；引入条件兼容性门控 `G(i,j)`，禁止跨条件强行比较 | `knowledge.py` 统一 MARS Schema（兼容 `MS³` 别名映射）；`multimodal.py` 实现观测账本与 `evaluate_condition_gate` 条件门控 |

## 当前处理流程（300 篇 MARS-MM）

1. 通过 `ingest-mars-mm --dataset-dir <MARS-MM目录>` 批量读取 300 篇论文的 `data.json`、原图清单 `figures/manifest.json`、JATS XML 无损 `<table-wrap>` 表格与参考实验条件。
2. 将论文、证据、BGE-M3 1024 维稠密向量、InnoDB FULLTEXT 索引、MARS 属性图、图表资产及图文双向绑定写入独立 MySQL 8.0；原图与 PDF 保持存算分离。
3. 增量上传单篇 PDF 时，沿用 `parse_pdf` + `extract_pdf_assets` + 可选 LLM MARS 抽取完成入库。
4. 问答时执行 9 节点 LangGraph 状态机：范围锁定 → 三路 RRF 检索 → MARS 路径追踪 → 打开原文与关联图表 → 缺口扩搜 → Qwen3.5-9B 多模态观测账本与 `G(i,j)` 门控 → 综合生成 → 全量来源与图表审计。
5. 通过独立评测脚手架 [science_agent_harness](../science_agent_harness/)（本地 7 套件 + `live-vlm` 联调）持续验证存储、检索、门控、安全审计与 API 契约。
