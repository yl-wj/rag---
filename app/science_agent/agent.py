from time import perf_counter
import inspect
from itertools import zip_longest
from typing import TypedDict
import uuid

from langgraph.graph import END, StateGraph

from .generation import audit_draft, extractive_draft, generate_draft
from .multimodal import build_observation_ledger
from .retrieval import EvidenceWorkspace, ScientificRetriever
from .text import contains_alias, matching_concepts, normalized


class AgentState(TypedDict, total=False):
    question: str
    paper_ids: list[str] | None
    domain_id: str | None
    mode: str
    use_llm: bool
    use_vlm: bool
    run_id: str
    start: float
    workspace: EvidenceWorkspace
    expanded: bool
    needs_more: bool
    retrieval_gaps: list[str]
    observation_ledger: dict
    vlm_warning: str
    draft: dict
    generation_mode: str
    result: dict
    corpus_revision: str


class ScientificAgent:
    def __init__(self, store, draft_generator=None, vlm_observer=None):
        self.store = store
        self.retriever = ScientificRetriever(store)
        self.draft_generator = draft_generator or generate_draft
        self.vlm_observer = vlm_observer or build_observation_ledger
        builder = StateGraph(AgentState)
        for name in ["plan", "search", "trace", "inspect", "assess", "expand", "observe", "synthesize", "audit"]:
            builder.add_node(name, getattr(self, "_" + name))
        builder.set_entry_point("plan")
        builder.add_edge("plan", "search")
        builder.add_edge("search", "trace")
        builder.add_edge("trace", "inspect")
        builder.add_edge("inspect", "assess")
        builder.add_conditional_edges("assess", lambda state: "expand" if state["needs_more"] else "observe")
        builder.add_edge("expand", "inspect")
        builder.add_edge("observe", "synthesize")
        builder.add_edge("synthesize", "audit")
        builder.add_edge("audit", END)
        self.graph = builder.compile()

    # _plan是问答流程的初始化节点，负责校验问题合法性、按“指定论文 > 领域 > 简称匹配 > 全库”的优先级确定检索论文范围，并创建带预算的
    # EvidenceWorkspace
    # 及初始化后续步骤所需的空状态与语料版本号。
    def _plan(self, state):
        if not isinstance(state["question"], str) or not state["question"].strip() or len(state["question"]) > 6000:
            raise ValueError("问题不能为空且不能超过 6000 字符")
        paper_ids = state.get("paper_ids")
        #domain_id 是科研领域（学科/材料方向）的分类 ID（str | None）
        domain_id = state.get("domain_id")
        papers = self.store.list_papers()
        if paper_ids:
            known = {paper["id"] for paper in papers}
            #issubset() 方法用于判断一个集合 set 是否是另一个集合的子集。
            if not set(paper_ids).issubset(known):
                raise ValueError("论文筛选包含不存在的编号")
        elif domain_id:
            scoped = [paper["id"] for paper in papers if (paper.get("metadata", {}).get("domain_id") or "general") == domain_id]
            if not scoped:
                raise ValueError(f"领域 {domain_id} 下暂无论文")
            paper_ids = scoped
        else:
            named = [paper["id"] for paper in papers if paper["metadata"].get("short_name")
                     and len(paper["metadata"]["short_name"]) <= 32
                     and contains_alias(state["question"], paper["metadata"]["short_name"])]
            if named:
                paper_ids = named
        return {"workspace": EvidenceWorkspace(self.retriever, self.store.settings.tool_budget, paper_ids, state["mode"]),
                "expanded": False, "retrieval_gaps": [], "question": state["question"].strip(),
                "observation_ledger": {"enabled": False, "observations": [], "sample_links": [], "condition_checks": [], "inspected_asset_ids": []},
                "vlm_warning": "",
                "corpus_revision": self.store.corpus_revision()}

    def _search(self, state):
        state["workspace"].search_mars(state["question"])
        return {}

    def _trace(self, state):
        workspace = state["workspace"]
        if state["mode"] != "vector" and workspace.visible_papers:
            workspace.trace_paths(workspace.visible_papers, state["question"], cross_paper=len(workspace.visible_papers) > 1)
        return {}

    def _inspect(self, state):
        workspace = state["workspace"]
        # 此时只有两类会成为新的candidates：
        # i.刚刚_expand扩搜新找出来的证据；
        # ii.第一轮在
        # workspace.candidates里、但因单次
        # 12条上限还没来得及打开的剩余候选。
        candidates = [item["id"] for item in workspace.candidates if item["id"] not in workspace.opened]
        #把多条图谱功能路径（workspace.paths）里的证据 ID，“雨露均沾”地轮流各取一条拼起来，并去掉空值、已打开的和重复的 ID。
        route_sources = list(dict.fromkeys(eid for row in zip_longest(
            *(path["evidence_ids"] for path in workspace.paths.values())) for eid in row
            if eid is not None and eid not in workspace.opened))
        ids = candidates[:4] + route_sources[:6] + candidates[4:]
        for candidate in workspace.candidates[:4]:
            ids.extend(eid for eid in candidate.get("context_ids", []) if eid not in workspace.opened)
        ids = list(dict.fromkeys(ids))[:12]
        if ids and workspace.remaining:
            workspace.inspect_evidence(ids)
        return {}
    #_assess负责检查已打开的原文是否完整覆盖了问题中的科学概念（忽略元指令词），
    # 把缺失项记入 retrieval_gaps，并据此结合“尚未扩搜且剩余预算 ≥ 2”的条件决定是否触发一轮补充检索（needs_more）。
    def _assess(self, state):
        workspace = state["workspace"]
        combined = "\n".join(item["content"] for item in workspace.opened.values())
        gaps = []
        if not workspace.opened:
            gaps.append("本次检索没有找到相关原文")
        #meta_requests 是_assess 里的**“元指令概念豁免清单”，用来过滤掉用户提问中对系统的回答要求**，避免误判成“论文没覆盖到的科学缺口”。
        meta_requests = {"evidence", "provenance", "citation", "retrieval"}
        for key, label, _kind, aliases in matching_concepts(state["question"]):
            if key in meta_requests:
                continue
            if not any(normalized(alias) in normalized(combined) for alias in aliases):
                gaps.append("已打开证据未覆盖：" + label)
        needs_more = bool(gaps) and not state["expanded"] and workspace.remaining >= 2
        return {"needs_more": needs_more, "retrieval_gaps": gaps}
    #用户常常拿中文提问，而科研论文大多是英文；第一轮直接搜原问题可能召回不全。
    # _expand 借词典前两个核心英文词做一次跨语言同义词扩展重搜（且限制每个概念只取 2 个，防止词太多把搜索权重稀释掉）。
    def _expand(self, state):
        aliases = [alias for _, _, _, group in matching_concepts(state["question"]) for alias in group[:2]]
        query = " ".join(aliases) if aliases else state["question"]
        state["workspace"].search_mars(query)
        return {"expanded": True}
#今天就先学到这里把
    def _observe(self, state):
        workspace = state["workspace"]
        #use_vlm是否是开启多模态模型
        if not state.get("use_vlm", True) or not self.store.settings.vlm_available or not workspace.opened_assets:
            return {}
        try:
            ledger = self.vlm_observer(
                self.store.settings,
                state["question"],
                list(workspace.opened.values()),
                list(workspace.opened_assets.values()),
            )
            return {"observation_ledger": ledger, "vlm_warning": ""}
        except Exception as error:
            return {
                "observation_ledger": {"enabled": False, "observations": [], "sample_links": [], "condition_checks": [], "inspected_asset_ids": []},
                "vlm_warning": f"服务器 Qwen 多模态读图未完成（{type(error).__name__}），已保留原论文图片与正文循证回答。",
            }

    # _call_generator就是一个 **“看菜下碟”的兼容包装器 **：调用写回答的函数前先看它能收几个参数——新版函数（能收
    # 6个参数或 * args）就把正文、图谱路径外加图表和多模态读图结果全传进去；老版函数（比如旧测试里只收
    # 4个参数的假生成器）就只传前4个纯文本参数，防止传多参数报错。
    def _call_generator(self, settings, question, opened, paths, opened_assets, ledger):
        try:
            sig = inspect.signature(self.draft_generator)
            params = list(sig.parameters.values())
            accepts_extra = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params) or len(params) >= 6
        except (TypeError, ValueError):
            accepts_extra = False
        if accepts_extra:
            return self.draft_generator(settings, question, opened, paths, opened_assets, ledger)
        return self.draft_generator(settings, question, opened, paths)
#_synthesize 是**“组织初稿回答”的节点**：如果开了大模型、配置可用且确实检索到了原文，
# 就把正文证据、图谱路径、图表和多模态读图结果交给大模型生成带引用的综合回答（llm 模式）；
# 否则（没开大模型、没搜到原文，或调用大模型报错），就自动兜底成直接拼原文摘录的纯检索回答（extractive 模式）并附带说明原因。
    def _synthesize(self, state):
        workspace = state["workspace"]
        opened = list(workspace.opened.values())
        opened_assets = list(workspace.opened_assets.values())
        ledger = state.get("observation_ledger") or {}
        if state["use_llm"] and self.store.settings.generation_available and opened:
            try:
                draft = self._call_generator(
                    self.store.settings, state["question"], opened, list(workspace.paths.values()), opened_assets, ledger
                )
                return {"draft": draft, "generation_mode": "llm"}
            except Exception as error:
                reason = f"生成模型请求未完成（{type(error).__name__}），已返回检索原文。"
        else:
            reason = "当前为原文检索模式；启用并配置生成模型后可输出带引用的综合回答。"
        return {"draft": extractive_draft(state["question"], opened, reason), "generation_mode": "extractive"}
    #_audit 是问答流程的**“质检 + 打包出厂”收尾节点**：先确认语料版本没变，
    # 再用 audit_draft 逐条核查大模型引用的原文和图表是不是真的打开过（全没通过就兜底退回原文摘录），
    # 接着汇总检索缺口、读图警告、条件门控与跨论文等各类边界提示，最后把回答文本、原文链接、图片链接和运行轨迹打包成最终 result 存入历史记录并返回。
    def _audit(self, state):
        #audit:审计
        if self.store.corpus_revision() != state["corpus_revision"]:
            raise ValueError("语料或索引在本次问答期间被其他进程更新，请重新提问以使用一致版本")
        workspace = state["workspace"]
        #audit_draft 是用纯规则写的**“防幻觉来源质检器”**：逐条核对模型初稿里的每条结论、表格和边界说明，
        # 确保引用的 evidence_id、asset_id 确实在本次打开过且引文 quote 能原样对上原文（不合格的主张/假图号直接剔除，
        # 漏填图的结论顺便自动补挂关联图，并把冰冷的论文编号替换成《论文名》），最后输出清洗后的结果和一份审计报告。
        audited = audit_draft(state["draft"], workspace.opened, workspace.opened_assets)#这个是做质检的
        generation_mode = state["generation_mode"]
        #claims 就是把最终回答拆成的一条条“带出处的结论/主张”列表（最多 7 条）。
        if not audited["claims"] and state["draft"].get("claims") and workspace.opened and generation_mode == "llm":
            failures = audited["citation_audit"]["rejected_claims"]
            audited = audit_draft(
                extractive_draft(state["question"], list(workspace.opened.values()),
                                 "模型综合未通过来源校验，已返回原文摘录；这不表示语料中没有相关信息。"),
                workspace.opened, workspace.opened_assets,
            )
            audited["citation_audit"]["generation_rejected_claims"] = failures
            generation_mode = "extractive"
        audited["boundary"].extend(state["retrieval_gaps"])
        #vlm_warning 是记录“多模态读图失败时的降级警告文字”的状态字段（默认空字符串 ""）。
        if state.get("vlm_warning"):
            audited["boundary"].append(state["vlm_warning"])
        ledger = state.get("observation_ledger") or {}
        for chk in ledger.get("condition_checks") or []:
            if not chk.get("compatible"):
                audited["boundary"].append(f"条件门控提示（{chk['left_sample']} vs. {chk['right_sample']}）：{chk['reason']}")
        cited_ids = {citation["evidence_id"] for claim in audited["claims"] for citation in claim["citations"]}
        if any(item["paper_kind"] == "research_plan" for eid, item in workspace.opened.items() if eid in cited_ids):
            audited["boundary"].append("研究计划中的相关工作是转述，拟议方案与假设尚不能当作已验证成果。")
        physical_topics = {"conditions", "cnt", "rgo", "egain", "fr_paei", "piezoelectric", "strain_sensor", "touch_sensor", "ecg",
                           "battery", "catalysis", "photovoltaic", "membrane", "actuation", "biomedical"}
        if workspace.alignments and physical_topics.intersection(item[0] for item in matching_concepts(state["question"])):
            audited["boundary"].append("跨论文联系是主题对齐候选，尚未验证实验条件兼容或器件可集成。")
        audited["boundary"] = list(dict.fromkeys(audited["boundary"]))
        evidence = [{**item, "source_url": f"/api/papers/{item['paper_id']}/file#page={item['page']}"}
                    for item in workspace.opened.values()]
        assets = [{
            **asset,
            "image_url": f"/api/papers/{asset['paper_id']}/assets/{asset['id']}/image",
            "source_url": f"/api/papers/{asset['paper_id']}/file#page={asset['page']}",
        } for asset in workspace.opened_assets.values()]
        answer_lines = [claim["text"] + " " + " ".join(f"[{cid}]" for cid in dict.fromkeys(c["evidence_id"] for c in claim["citations"]))
                        for claim in audited["claims"]]
        result = {
            **audited, "run_id": state["run_id"], "question": state["question"], "mode": state["mode"],
            "paper_scope": workspace.paper_ids, "domain_id": state.get("domain_id"),
            "generation_mode": generation_mode, "answer": "\n\n".join(answer_lines),
            "evidence": evidence, "assets": assets, "observation_ledger": ledger,
            "paths": list(workspace.paths.values()), "candidate_alignments": workspace.alignments,
            "tool_trace": workspace.calls, "tool_calls": len(workspace.calls), "tool_budget": workspace.budget,
            "elapsed_ms": round((perf_counter() - state["start"]) * 1000, 2),
        }
        self.store.record_run(result)
        return {"result": result}
#它不是“打字机式”逐字吐出大模型回答，而是按节点流式输出“工作流执行进度 + 最终完整结果”。
    def stream(self, question, paper_ids=None, mode="hybrid", use_llm=True, use_vlm=True, domain_id=None):
        state = {"question": question, "paper_ids": paper_ids, "domain_id": domain_id, "mode": mode,
                 "use_llm": use_llm, "use_vlm": use_vlm,
                 "run_id": "run_" + uuid.uuid4().hex, "start": perf_counter()}
        labels = {"plan": "建立问题与 MARS 论文范围", "search": "向量、全文与图谱混合检索", "trace": "追踪 MARS 功能路径",
                  "inspect": "打开原文证据与关联原图", "assess": "检查覆盖与证据缺口", "expand": "针对缺口补充检索",
                  "observe": "Qwen 多模态读图与条件门控", "synthesize": "整理回答、图表与证据边界",
                  "audit": "校验引用编号、原图与原文摘录"}
        with self.store.corpus_lock:
            for update in self.graph.stream(state, config={"recursion_limit": 20}, stream_mode="updates"):
                for name, changes in update.items():
                    yield {"event": "progress", "data": {"step": name, "label": labels[name]}}
                    if changes and "result" in changes:
                        yield {"event": "final", "data": changes["result"]}

    def run(self, question, paper_ids=None, mode="hybrid", use_llm=True, use_vlm=True, domain_id=None):
        for event in self.stream(question, paper_ids, mode, use_llm, use_vlm, domain_id):
            if event["event"] == "final":
                return event["data"]
        raise RuntimeError("问答工作流没有产生结果")
