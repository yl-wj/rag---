# 科学论文多模态循证智能体 · Evidence Lab（MARS-MM）

> **图文同源，让每个结论回到证据。**
> 基于 **MARS（Material → Architecture → Response → System）四层功能架构 + 9 节点 LangGraph 循证工作流 + BGE-M3/全文/图谱三路 RRF 混合检索 + 单卡微调 `Qwen3.5-9B` 多模态读图模型 + 条件兼容性门控 `G(i,j)`** 构建的端到端材料科研多模态智能体系统。

项目完整打通 **业务架构（300 篇 13 领域多模态知识库与图文资产治理）→ 模型微调（`Qwen3.5-9B` 零泄漏 5 任务 QLoRA 蒸馏与 2 号卡上线部署）→ 评测护城河（本地 7 套件 Harness + 真多模态在线联调验收）** 三大工程闭环。

---

## 核心成果速览

| 维度 | 核心指标 / 工程成果 |
| :--- | :--- |
| **多模态科研知识库** | MySQL 8.0 统一托管 **300 篇 MARS-MM 论文**（覆盖全部 **13 个功能材料领域**）、**3,377 条原文证据 & 1024 维 BGE-M3 向量**、**2,500 份图表资产**（原图 + 无损 XML 表格）、**4,466 节点 / 5,624 边 / 818 条 MARS 路径** |
| **微调多模态模型 (`qwen35-9b-mars-lora`)** | 严格 0 泄漏 300 篇盲测（200 题）：**Macro Avg `0.8837 → 0.9717` (`+8.80%`)**；`figure_explain` **`100.0%`**、`cross_figure_synthesis` **`0.9812`**、`comparison_verdict` 反事实陷阱准确率 **`61.1% → 83.3%` (`+22.2%`)**、`abstention_refusal` **`100.0%`** |
| **单卡训练收敛** | 单张 RTX 3090 (24 GB) 4-bit NF4 QLoRA（1,902 篇 / 8,966 条训练样本，561 步）：`train_loss = 0.1058`，`eval_loss = 0.0562`（4 个验证点严格单调下降、零过拟合） |
| **本地 Harness 底座验收** | 7 套件全量复测：**`72/74 (97.30%)`**，总断言 **`280/282 (99.29%)`**；6 个工程套件（存储/回归/多模态门控/安全审计/FastAPI 接口/既有 35 项单测）**全 100% 绿灯**；13 领域 BGE-M3 混合检索目标论文召回 **`94.59%`** |
| **在线真多模态联调 (`live-vlm`)** | 直连服务器 GPU 2 `qwen35-9b-mars-lora`（`:8015`）：5 大材料领域 × 4 张原图观测账本 **5/5 全部通过**（0 降级、0 幻觉图号、100% 通过引用审计），单图灯箱深度解读 `~8.3 s/次` |

---

## 前端工作台界面展示

Evidence Lab 工作台（`http://127.0.0.1:8010`）实时展示 **300 篇多领域论文库、13 个功能材料领域筛选、混合检索与 Qwen 多模态读图开关、实时 MARS 图谱、原文证据与关联原图双栏联动、灯箱大图深度精读** 及右下角在线 VLM 状态指示（`已连接 · 300 篇 · VLM: qwen35-9b-mars-lora`）。

![Evidence Lab MARS-MM 多模态科研工作台](images/ui-workbench.png)

---

## 一、业务层面：MARS 多模态循证架构与资产治理

### 1. 系统总架构与 9 节点循证工作流

材料科研问答最致命的三个痛点是：**① 看错 SEM 比例尺/曲线数值与单位；② 把不同测试条件（温度、应变、电流密度）的样品强行拉踩对比；③ 编造未检索到的论文编号或数值**。

系统采用 **LangGraph 9 节点有界状态机**（硬约束：**最多 6 次检索工具调用**、**单次最多精读 4 张原图**、**未打开的原文与图片一律禁止引用**），总体架构与检索链路见 [架构图与模块说明](ARCHITECTURE.md)：

![系统总体架构图](diagrams/architecture.png)

![混合检索与循证流程](diagrams/retrieval.png)

```text
plan (范围锁定: 指定论文 > 13 领域 > 简称 > 全库)
  ──► search (BGE-M3 稠密 + InnoDB FULLTEXT + MARS 图谱 三路 RRF)
  ──► trace  (追踪 MARS 功能路径 Material → Architecture → Response → System)
  ──► inspect (按预算打开 Top-12 原文切片 + 关联图表资产)
  ──► assess ─[有概念缺口 & 余额≥2]─► expand (中英双语同义词扩搜) ─► inspect
         │
         ▼
      observe (调用服务器 GPU 2 Qwen3.5-9B-MARS 精读 ≤4 图 → 观测账本 + 条件门控 G(i,j))
         │
         ▼
      synthesize (结合原文/路径/无损表格/观测账本生成结构化 JSON 回答与对比表)
         │
         ▼
      audit (逐字核对 evidence_id / quote / asset_id / 表格单元格 + 内部编号脱敏)
```

### 2. 统一 MARS 知识体系与 300 篇多领域语料

- **统一 Schema**：主 Schema 统一为 **`MARS`（`Material → Architecture → Response → System`）**，自动兼容历史 `MS³` 角色映射；每条路径保留显式关系、实验条件与未覆盖缺口（`gaps`）。
- **架构参考论文黑名单隔离**：[design_references.json](design_references.json) 记录设计参考论文的 SHA-256，入库时强制拦截，即使改名上传也绝不混入检索语料。
- **MySQL 8.0 统一持久化（`127.0.0.1:3307/science_agent`）**：

| 数据表 / 目录 | 职责与当前规模（纯 300 篇 MARS-MM） |
| :--- | :--- |
| `papers` / `evidence` | **300 篇**论文元数据（13 领域）与 **3,377 条**原文证据切片 |
| `evidence_fts` | InnoDB FULLTEXT 全文索引 |
| `vectors` / `meta` | **3,377 条** 1024 维 BGE-M3 `float32` BLOB 向量 + 权重签名版本（免重复编码） |
| `nodes` / `edges` / `trajectories` | **4,466 节点 / 5,624 边 / 818 条 MARS 路径** |
| `paper_assets` / `evidence_assets` | **2,500 份图表资产**元数据（原图 + 无损 XML 表格）及图文多对多绑定表 |
| `runs` | 最近 200 次问答完整轨迹、工具调用与审计结果 |

### 3. 海量图表资产的四层维护体系

面对 300 篇 2,500 份图表资产（以及生产级数十万张图的扩容需求），系统实现了 **「存算分离 + 内容哈希 + 双向绑定 + 懒计算缓存」** 四层维护机制（见 [`ingest.py`](../app/science_agent/ingest.py)、[`multimodal.py`](../app/science_agent/multimodal.py)）：

1. **存算分离**：MySQL `paper_assets` 仅保存轻量元数据、文件路径、图功能标签（显微/曲线/示意图）与 `vlm_summary` 摘要；原图像素二进制保存在独立文件目录（大规模可零改造切换 MinIO/S3），XML 原生表格则以无损 `table_markdown` 直接结构化保存。
2. **内容哈希与级联清理**：提取图片时计算 `sha256` 自动去重；刷新或删除论文时通过 `paper_id` 外键级联清理 `paper_assets` 与 `evidence_assets`，杜绝孤立脏记录。
3. **图文双向绑定（`evidence_assets`）**：显式记录 `image_ref` / `explicit_mention` / `same_page` 关联类型；检索期先用轻量文本与图谱精准锁定 Top-K 证据，再反查关联原图，避免对全库图片做昂贵的视觉扫描。
4. **预算裁剪 + 懒计算写回缓存**：
   - 入库时不预跑 VLM；查询时按 `显微图 (+3) > 性能曲线/光谱 (+3) > 示意图 (+1)` 排序，单次最多送审 **`4` 张**（`max_edge=1280` 动态缩边）；
   - 前端灯箱单图精读（`/api/papers/{id}/assets/{aid}/analyze`）结果自动回写 `paper_assets.vlm_summary`，二次访问直接 **0 ms 命中 MySQL 缓存**。

### 4. 多模态观测账本、条件门控 `G(i,j)` 与防伪引用审计

- **以样本为中心的观测账本（`build_observation_ledger`）**：将多张图的样本名、子图/曲线位置、定量读数、单位与测试条件结构化入账，并自动过滤模型编造的非法 `asset_id` 与 `<think>` 思考标签。
- **条件兼容性门控 `G(i,j)`（`evaluate_condition_gate`）**：对同一物理量的跨样本比较，自动归一化同义条件键（如 `Temp/temperature`、`applied-strain/strain`），严格判定 `compatible` / `condition-mismatch`（单位或数值不匹配）/ `insufficient-evidence`（条件缺失），禁止跨条件硬比较。
- **全量来源审计（`audit_draft`）**：逐条核查结论中的 `evidence_id`、`quote` 原文对齐、`asset_id` 打开状态与 `comparison_table` 单元格溯源，剔除不合格主张并将内部论文编号自动替换为可读的《论文名》。

---

## 二、微调层面：`Qwen3.5-9B` MARS-MM 多模态 QLoRA 蒸馏

### 1. 严格 0 泄漏数据集构建与 5 类确定性真值任务

数据构建脚本 [`build_mars_sft_dataset.py`](../scripts/qwen35_mars_ft/build_mars_sft_dataset.py) 直接从服务器 `MARS-MM` 语料（`/data/MARS-MM/releases/MARS-MM-20261127`）出发，通过 `--exclude-ids exclude_300_ids.json` **100% 物理剔除本地入库的 300 篇论文**（`zero_leakage_verified: true`），从剩余 13 个领域均衡抽样（每领域 154 篇）构建训练与验证集：

- **数据规模**：训练集 **1,902 篇 / 8,966 条**、验证集 **100 篇 / 481 条**、独立 0 泄漏盲测集 **300 篇 / 1,223 条**（分层抽取 **200 题** = 5 类 × 40 题用于 Base vs FT 严格对照）。
- **5 类程序化真值任务**：

| 任务类型 | 训练条数 | 标准答案构建方式与核心能力目标 |
| :--- | :---: | :--- |
| `figure_explain` | 2,619 | 结合 `data.json` 与原图构建单图「观察账本 + 证据编号 `[E#]` + 关键读数」 |
| `abstention_refusal` | 1,900 | 从材料指标池专挑论文中**绝对不存在的指标**发问，强制输出 `VERDICT: NOT_OBSERVABLE` 杜绝幻觉 |
| `scale_unit_grounding` | 1,767 | 锚定显微图比例尺、坐标轴与精确 `(数值, 单位)` 对及单位换算 |
| `cross_figure_synthesis` | 1,749 | 多图 + XML 表格 + 正文联合的 MARS 四要素跨图综合账本 |
| `comparison_verdict` | 931 | 解析出版商无损 JATS XML `<table-wrap>`，由 Python 精确计算大小与差值，构造 1:1 正例（`SUPPORTED`）与反事实陷阱（`CONTRADICTED`） |

### 2. 单卡 RTX 3090 训练配置与收敛曲线

配置文件见 [`qwen35_9b_mars_lora.yaml`](../scripts/qwen35_mars_ft/qwen35_9b_mars_lora.yaml)（实际训练配置与日志归档于 `output/qwen35_mars_ft_results/configs_and_logs/`）：

- **硬件与超参**：单卡 RTX 3090 (24 GB)，4-bit BnB NF4 QLoRA（`r=16, alpha=32, dropout=0.05, lora_target=all`，冻结视觉塔 `freeze_vision_tower=true`、放开多模态投影层 `freeze_multi_modal_projector=false`），`cutoff_len=6144`，`image_max_pixels=401408`，等效 Batch 16，Cosine LR `1e-4`，1.0 epoch = **561 步**（耗时 10h19m）。
- **收敛表现**：`train_loss = 0.1058`，`eval_loss = 0.0562`；4 个验证检查点（`140 / 280 / 420 / 561`）严格单调下降（`0.0702 → 0.0612 → 0.0573 → 0.0562`），**零回弹、零过拟合**。

| 训练损失曲线 (`training_loss.png`) | 验证损失曲线 (`training_eval_loss.png`) |
| :---: | :---: |
| ![训练损失曲线](images/training_loss.png) | ![验证损失曲线](images/training_eval_loss.png) |

### 3. 300 篇 0 泄漏盲测：Base vs Fine-tuned 对比成绩单

评测脚本 [`eval_mars_vlm.py`](../scripts/qwen35_mars_ft/eval_mars_vlm.py) 采用确定性结构化事实锚点评分（不依赖主观 LLM Judge），完整报告见 `output/qwen35_mars_ft_results/eval_comparison_report.md`：

| 任务类型（各 40 题） | Base 均分 | **FT 均分** | 提升 (Delta) | Base 通过率 | **FT 通过率** | 关键改进说明 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `figure_explain` | 0.9016 | **1.0000** | **+0.0984** | 80.0% | **100.0%** | 观察账本与证据引用拉满 |
| `cross_figure_synthesis` | 0.8257 | **0.9812** | **+0.1555** | 87.5% | **97.5%** | 跨图多跳 MARS 绑定大幅跃升 |
| `comparison_verdict` | 0.7750 | **0.9250** | **+0.1500** | 77.5% | **92.5%** | **反事实陷阱准确率 `61.11% → 83.33%` (`+22.22%`)**，根治“先盲猜 `SUPPORTED` 再算错账” |
| `scale_unit_grounding` | 0.9162 | **0.9525** | **+0.0363** | 90.0% | **97.5%** | 比例尺与数值单位精确锚定 |
| `abstention_refusal` | 1.0000 | **1.0000** | +0.0000 | 100.0% | **100.0%** | 保持零幻觉、零退化 |
| **总体 Macro Avg（200 题）** | **0.8837** | **0.9717** | **+0.0880** | — | — | **5 项全优、0 退化** |

### 4. 服务器 GPU 2 多模态服务上线

通过 [`serve_mars_vlm.py`](../scripts/qwen35_mars_ft/serve_mars_vlm.py) 在服务器空闲 **GPU 2** 上以 BF16 + LoRA 权重合并模式部署标准 OpenAI 兼容多模态接口（`:8015/v1`，模型 ID `qwen35-9b-mars-lora`，默认关闭 `<think>` 慢思考），本地 `.env.science` 直连即可在前端工作台实时调用。

---

## 三、Harness 评测层面：底座 7 套件 + 真多模态联调验收

针对旧版 `eval_cases.json` 仅覆盖 8 条种子回归的局限，项目新建了独立端到端评测脚手架 [`science_agent_harness/`](../science_agent_harness/)，支持 **8 个正交套件、8 层根因归因**（`storage` / `retrieval` / `graph_mars` / `multimodal_gate` / `citation_audit` / `api_contract` / `regression` / `harness`）、`report.json` + `summary.md` 自动落盘及 `compare` 基线回归对比。

### 1. 本地 7 套件底座验收成绩单（针对真实 300 篇 MySQL + BGE-M3）

报告路径：`output/science_agent/harness/local-300-verified/summary.md`（总任务 **`72/74 = 97.30%`**，总断言 **`280/282 = 99.29%`**）：

| 套件 | 通过/总数 | 通过率 | 验证内容与结论 |
| :--- | :---: | :---: | :--- |
| `storage_integrity` | **6/6** | **100.0%** | MySQL 300 篇规模、3,377 向量 1:1 对齐、13 领域、架构参考黑名单、BGE 签名免重建、抽样 PDF/原图物理文件存在性 |
| `seed_regression` | **8/8** | **100.0%** | 300 篇跨 6 大材料领域双语核心问答 + 2 项越界/架构文档拒答全过 |
| `mars_retrieval` | **35/37** | **94.6%** | 跨全部 **13 个领域**真实 BGE-M3 混合检索（含一半无领域过滤的全库 300 篇硬搜），**11/13 领域 100% 召回** |
| `multimodal_gate` | **7/7** | **100.0%** | 条件门控 `G(i,j)`（兼容/单位冲突/条件冲突/缺失条件/同义键）、`<think>` 清洗、4 图上限与伪造 `asset_id` 过滤、VLM 故障降级 |
| `audit_security` | **7/7** | **100.0%** | 伪造引文剔除、未打开图拦截、表格假单元格审计、内部编号脱敏、提示词注入与非法输入边界拦截 |
| `api_e2e` | **7/7** | **100.0%** | FastAPI `TestClient` 端到端检验 `/health`、`/api/stats`、`/api/papers`、PDF 流、原图二进制流、三模式 `/api/query` 与 404/422 契约 |
| `unit_and_mysql_regressions` | **2/2** | **100.0%** | 既有 **32 项单元测试 + 3 项 MySQL 事务回滚集成测试（35/35）** 全部通过 |

> **Harness 实战捕获并修复的真实生产 Bug**：首轮评测中 `mars.protective_surface_materials.FD_EXP_41F592CFE9D5FE` 触发了 `citation_audit = False`。经根因定位发现 [`generation.py`](../app/science_agent/generation.py#L151) 原内部编号正则 `P_[a-zA-Z0-9_]+` 将论文正文里的物理变量 **`P_on`** 误判为未绑定内部论文 ID 导致合法引文被误杀。收紧正则后复测彻底清零，所有 35 项既有单测零回归。

### 2. 在线真多模态联调验收（`--profile live-vlm`，直连 GPU 2）

报告路径：`output/science_agent/harness/live-vlm-gpu2-verified/summary.md`（总断言 **`34/35 = 97.14%`**）：

| 测试场景 | 耗时 | 实测观测账本与读图表现 |
| :--- | :---: | :--- |
| `/v1/models` 端点连通性 | `0.0 s` | 直连 `http://172.20.137.245:8015/v1` 发现 `qwen35-9b-mars-lora` |
| **电化学储能**（4 原图） | `87.0 s` | 产出 **6 条观察 + 4 条跨图关联**（准确区分 `HPCS` / `FHPCS` 空心多孔碳球 SEM/TEM） |
| **光伏与光电子**（4 原图） | `58.6 s` | 产出 **4 条观察 + 4 条关联**（读准 `0.3 V/s` 扫速、`10-cycle ALD Al2O3`、`25 C / 75 C`） |
| **传感与生物电子**（4 原图） | `48.2 s` | 产出 **4 条观察 + 3 条关联**（从截面 SEM 读准 **`~242 μm`** 厚度与双层裂纹） |
| **催化与转化**（4 原图） | `49.7 s` | 产出 **4 条观察 + 4 条关联**（识别 `RuIrOx nano-netcages`、`AC HAADF-STEM`、`Cu-mCeO2-1.3`） |
| **分离与传质**（4 原图） | `40.8 s` | 产出 **4 条观察 + 3 条关联**（读准 `88%` 油水分离率与 1–6 次循环） |
| **单图灯箱深度读图接口** | `~8.3 s/次` | 返回规范中文结构化解读（无 `<think>` 泄漏，准确提取 `242 μm`） |

---

## 四、目录结构与快速启动指南

### 1. 核心目录分工

```text
rag_repository/
├── app/science_agent/              # 科学智能体核心后端与前端工作台
│   ├── agent.py                    # 9 节点 LangGraph 循证状态机
│   ├── retrieval.py                # BGE-M3 + 全文 + MARS 图谱三路 RRF 与有界工作区
│   ├── knowledge.py                # MARS 四层图谱与路径构建
│   ├── multimodal.py               # Qwen VLM 客户端、观测账本与条件门控 G(i,j)
│   ├── generation.py               # LLM 综合生成、对比表与全量防伪引用审计 audit_draft
│   ├── ingest.py / store.py / mysql_backend.py  # 300 篇 MARS-MM 批量导入与 MySQL 持久化
│   ├── api.py / web/               # FastAPI 接口与 Evidence Lab 前端工作台
├── science_agent/                  # 文档、架构图、界面截图、Docker 配置与启动脚本
│   ├── README.md                   # 本文件
│   ├── ARCHITECTURE.md / DESIGN.md # 架构详解与论文设计对照
│   ├── start.ps1                   # 本机 / Docker 一键启动入口
│   ├── images/ & diagrams/         # 工作台截图、Loss 曲线与架构图
├── scripts/qwen35_mars_ft/         # Qwen3.5-9B MARS-MM 数据构建、QLoRA 微调、盲测与 GPU 2 推理服务
├── science_agent_harness/          # 本地 7 套件 + live-vlm 端到端 Harness 评测脚手架
└── tests/science_agent/            # 35 项单元与 MySQL 事务回滚回归测试
```

### 2. 一键启动本机工作台（推荐）

在仓库根目录 `D:\Python-Project\rag_repository` 运行：

```powershell
# 300 篇 MARS-MM 与 BGE-M3 向量已入库时秒开启动（跳过导入）
.\science_agent\start.ps1 -SkipImport

# 首次全新导入 D:\mars_mm_300（需在 .env.science 中配置 SCIENCE_MARS_MM_DIR）
.\science_agent\start.ps1
```

访问 **<http://127.0.0.1:8010>** 即可打开 Evidence Lab 工作台；独立 MySQL 服务控制命令：

```powershell
.\.venv\Scripts\python.exe -m app.science_agent mysql status
.\.venv\Scripts\python.exe -m app.science_agent stats
.\.venv\Scripts\python.exe -m app.science_agent mysql stop
```

### 3. Docker 一键启动（独立数据卷，端口 `8011`）

```powershell
.\science_agent\start.ps1 -Docker
.\science_agent\start.ps1 -Docker -SkipImport
docker compose --env-file .env.science.docker -f science_agent/docker-compose.yml down
```

### 4. 服务器 GPU 2 多模态服务启动与 Harness 复现

```bash
# 服务器端（GPU 2，8015 端口）启动微调版 Qwen3.5-9B MARS-MM 多模态服务
screen -dmS mars_vlm_gpu2 bash -lc 'CUDA_VISIBLE_DEVICES=2 /home/chuangxinyuren/wj/llm_customer_service/.venv/bin/python /data/wj_mars_ft/scripts/serve_mars_vlm.py --host 0.0.0.0 --port 8015 2>&1 | tee /data/wj_mars_ft/logs/serve_mars_vlm.log'
```

```powershell
# 本地全量 7 套件 Harness 评测（零外部 API 费）
.\.venv\Scripts\python.exe -m science_agent_harness run --profile local

# 本地直连服务器 GPU 2 真多模态端到端验收
.\.venv\Scripts\python.exe -m science_agent_harness run --profile live-vlm

# 对比两次基线报告
.\.venv\Scripts\python.exe -m science_agent_harness compare <before/report.json> <after/report.json>
```
