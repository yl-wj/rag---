from collections import defaultdict
from time import perf_counter

from .store import ScienceStore
from .text import excerpt, matching_concepts, normalized, tokenize

#这是一个标准的 RRF 融合函数：忽略各通道原始分数的量纲差异，统一用"排名"作为信号，
# 按通道权重加权累加倒数排名，再按总分降序返回 top-N，同时附带每个结果命中的通道信息。
def reciprocal_rank_fusion(sources, limit=24, k=60):
    """Sum weighted reciprocal ranks; raw scores from different indexes do not mix."""
    scores, channels = defaultdict(float), defaultdict(list)
    for name, rows, weight in sources:
        seen = set()
        for rank, item in enumerate(rows, 1):
            key = item["id"]
            if key in seen:
                continue
            seen.add(key)
            scores[key] += weight / (k + rank)
            channels[key].append(name)
    return [{"id": key, "score": scores[key], "channels": channels[key]}
            for key in sorted(scores, key=lambda key: (-scores[key], key))[:limit]]


class ScientificRetriever:
    def __init__(self, store: ScienceStore):
        self.store = store

    def graph_search(self, query, paper_ids=None, limit=18):
        # [
        #     ("cnt", "碳纳米管 / CNT", "Material", ["carbon nanotube", "cnt", "cnts", "swcnt", "碳纳米管"]),
        #     ("strain_sensor", "应变传感器 / Strain sensor", "Sensor", ["strain sensor", "strain sensing", "应变传感"]),
        #     ("resistance", "电阻响应 / Resistance", "Signal", ["resistance", "resistive", "r/r0", "电阻"]),
        # ]
        concepts = {item[0] for item in matching_concepts(query)}
        #{"cnt", "strain_sensor", "resistance"}

        # graph 就是这样一个字典 {
#     "nodes": [...],        # 节点列表
#     "edges": [...],        # 边列表
#     "trajectories": [...], # 功能路径列表
#     "truncated": bool,     # 是否被截断
#     "total_nodes": int,
#     "total_trajectories": int,
# }
        graph = self.store.graph(paper_ids, limit=2500, trajectory_limit=800)
        node_ids = {n["id"] for n in graph["nodes"] if n["concept_key"] in concepts}
        evidence_ids = set()
        for edge in graph["edges"]:
            #edge["target"] 是边的目标节点 id（一个字符串，如 "entity:P_xxx:cnt:Material"）。
            if edge["target"] in node_ids:
                evidence_ids.update(edge["evidence_ids"])
        #tokenize:tokenize 用的是自研的、基于正则的规则分词：
        # 英文：正则提取单词 → 去停用词、去单字母；
        # 中文：正则提取连续中文段 → 逐字二元组（bigram）滑动切分 → 去中文停用词。
        # 没有用到任何第三方分词模型，是纯规则方法，产出一个 list[str]（通常再被 set() 化后用于词汇交集/覆盖率计算）。
        query_words = set(tokenize(query))
        for path in graph["trajectories"]:
            if query_words.intersection(tokenize(path["statement"] + " " + " ".join(path["roles"].values()))):
                evidence_ids.update(path["evidence_ids"])
        #rows = self.store.get_evidence(sorted(evidence_ids)) 的意思是：把之前从图谱边/路径里收集到的证据 id 集合先排序，
        # 再按这些 id 去数据库查回完整的证据记录（连同所属论文信息），结果按 id 顺序返回一个字典列表，供后续逐条打分使用。
        rows = self.store.get_evidence(sorted(evidence_ids))
        scores = []
        for row in rows:
            #概念重叠（matched）
            matched = {item[0] for item in matching_concepts(row["content"])} & concepts
            #词汇重叠（overlap）
            overlap = len(query_words.intersection(tokenize(row["content"])))
            score = 3 * len(matched) + overlap
            if score:
                scores.append({"id": row["id"], "score": score, "channel": "graph"})
        return sorted(scores, key=lambda row: (-row["score"], row["id"]))[:limit]

    def search(self, query, paper_ids=None, mode="hybrid", limit=8):
        channels = []
        if mode in {"hybrid", "vector"}:
            channels.append(("vector", self.store.vector_search(query, paper_ids), 1.0))
        if mode == "hybrid":
            #lexical：词汇检索
            channels.append(("lexical", self.store.lexical_search(query, paper_ids), 1.0))
        if mode in {"hybrid", "graph"}:
            channels.append(("graph", self.graph_search(query, paper_ids), .75))
        if mode not in {"hybrid", "vector", "graph"}:
            raise ValueError("未知检索模式")
        fused = reciprocal_rank_fusion(channels, limit=40)
        records = {item["id"]: item for item in self.store.get_evidence([item["id"] for item in fused])}
        # A question about several sources should not be monopolized by one long paper.
        query_concepts = {item[0] for item in matching_concepts(query)}
        query_words = set(tokenize(query))
        # A named framework/dataset is an identity constraint. Generic words
        # such as "tools" must not stand in for evidence about that named work.

        #如果用户的问题里提到了某个具名的框架/数据集，但检索回来的所有证据里没有一条也提到这些具名概念，就直接返回空结果。
        named = {key for key, _label, kind, _aliases in matching_concepts(query) if kind in {"Framework", "Dataset"}}
        if named and not any(named.intersection(concept[0] for concept in matching_concepts(row["content"]))
                             for row in records.values()):
            return []
        # A lone incidental bigram must not turn an unrelated long question into
        # apparent evidence. Known bilingual domain terms provide the other signal.
        #：先过滤掉词面重叠不足的证据，再按"关键概念覆盖得全不全"对剩余结果做排序加权。
        if not query_concepts and len(query_words) >= 4:
            fused = [item for item in fused if len(query_words.intersection(tokenize(records[item["id"]]["content"]))) / len(query_words) >= .30]
        #这是一个"需要重点对待（specific）的概念 key 集合"。这些概念在判断证据是否"覆盖问题"时，权重更高（计 3 分，普通概念计 1 分）。
        specific = {"benchmark_construction", "agent_tools", "tool_budget", "conditions", "clinical"}
        def coverage(item):
            present = {concept[0] for concept in matching_concepts(records[item["id"]]["content"])}
            weight = sum(3 if key in specific else 1 for key in query_concepts)
            matched = sum(3 if key in specific else 1 for key in query_concepts & present)
            return matched / max(1, weight)
        fused.sort(key=lambda item: (-item["score"] * (1 + 1.5 * coverage(item)), item["id"]))
        #selected ： 优先入选列表。按重排分数从高到低挑选，但每篇论文最多先占 cap 个名额。
        #deferred：延后/候补列表。某篇论文选满 cap 条后，该论文剩下的高分结果不会直接丢掉，而是暂存到这里排队。
        #counts：每篇论文的已选计数器（
        selected, deferred, counts = [], [], defaultdict(int)
        #cap = max(3, limit // 2)：单篇论文的优先名额上限。
        cap = max(3, limit // 2)
        for item in fused:
            paper_id = records[item["id"]]["paper_id"]
            if counts[paper_id] >= cap:
                deferred.append(item)
            else:
                selected.append(item)
                counts[paper_id] += 1
        selected = (selected + deferred)[:limit]
        #这行代码是给每个最终选中的证据，找出它"同页相邻的证据"作为上下文，供后续展示/引用时提供更完整的语境。
        context = self.store.context_ids([item["id"] for item in selected])
        #context 是一个字典，结构是：证据 id → 该证据同页相邻证据的 id 列表。
        return [{**item, "paper_id": records[item["id"]]["paper_id"], "page": records[item["id"]]["page"],
                 "paper_title": records[item["id"]]["paper_title"], "section": records[item["id"]]["section"],
                 "context_ids": context.get(item["id"], []),
                 "preview": excerpt(records[item["id"]]["content"], query, 220)} for item in selected]
    #1. visible_papers：本次会话已暴露的论文 id 集合
    #2. query：当前查询文本
    #3. cross_paper：是否生成"跨论文候选对齐"
    def trace(self, visible_papers, query, cross_paper=False):
        if not visible_papers:
            return {"paths": [], "candidate_alignments": []}
        graph = self.store.graph(sorted(visible_papers), limit=1000)
        query_words = set(tokenize(query))
        #把路径的总结句子（statement）和各个角色的值（Material/Architecture/Response/System 对应的名称）拼成一整段文本。只取最相关的前 6 条路径。
        paths = sorted(graph["trajectories"], key=lambda path: (
            -len(query_words.intersection(tokenize(path["statement"] + " " + " ".join(path["roles"].values())))), path["id"]))[:6]
        alignments = []
        #这段代码把不同论文中命中同一提问概念的图谱节点两两配对，
        #附上对应证据 ID 和“仅共享主题、未证明兼容”的边界说明，生成供后续对比验证的跨论文候选对齐线索。
        if cross_paper:
            concepts = {item[0] for item in matching_concepts(query)}
            grouped = defaultdict(list)
            for node in graph["nodes"]:
                if node["concept_key"] in concepts:
                    grouped[node["concept_key"]].append(node)
            for concept, nodes in grouped.items():
                for index, left in enumerate(nodes):
                    for right in nodes[index + 1:]:
                        if left["paper_id"] == right["paper_id"]:
                            continue
                        ids = []
                        for edge in graph["edges"]:
                            if edge["target"] in {left["id"], right["id"]}:
                                ids.extend(edge["evidence_ids"][:1])
                        alignments.append({"topic": left["label"], "paper_ids": [left["paper_id"], right["paper_id"]],
                                           "node_ids": [left["id"], right["id"]], "evidence_ids": ids,
                                           "status": "candidate_alignment", "requires_validation": True,
                                           "boundary": "仅共享检索主题；未合并实验体系，未证明器件可集成或条件兼容"})
        return {"paths": paths, "candidate_alignments": alignments[:6]}


class EvidenceWorkspace:
    """Per-run capability boundary: exposed -> opened -> citable (text + figure assets), within six calls."""

    def __init__(self, retriever, budget=6, paper_ids=None, mode="hybrid"):
        self.retriever = retriever
        self.budget = budget
        self.paper_ids = paper_ids
        self.mode = mode
        self.visible_papers = set()
        self.exposed_ids = set()
        self.exposed_asset_ids = set()
        self.opened = {}
        self.opened_assets = {}
        self.candidates = []
        self.paths = {}
        self.alignments = []
        self.calls = []

    @property
    def remaining(self):
        return self.budget - len(self.calls)

    def _call(self, name, arguments, action):
        if self.remaining <= 0:
            raise ValueError("工具调用预算已用完")
        start = perf_counter()
        log = {"step": len(self.calls) + 1, "tool": name, "arguments": arguments}
        self.calls.append(log)
        try:
            result = action()
            log["status"] = "completed"
            return result
        except Exception:
            log["status"] = "failed"
            raise
        finally:
            log["elapsed_ms"] = round((perf_counter() - start) * 1000, 2)

    def search_mars(self, query):
        def action():
            #retriever -> ScientificRetriever
            results = self.retriever.search(query, self.paper_ids, self.mode)
            self.visible_papers.update(item["paper_id"] for item in results)
            self.exposed_ids.update(item["id"] for item in results)
            self.exposed_ids.update(eid for item in results for eid in item.get("context_ids", []))
            by_id = {item["id"]: item for item in self.candidates}
            by_id.update({item["id"]: item for item in results})
            self.candidates = list(by_id.values())
            # Also expose caption-matched figure assets from visible papers.
            if self.visible_papers:
                #在本次文本检索已经命中的论文范围内，顺带搜出与用户问题最相关的前 6 张论文图片/图表资产
                matched_assets = self.retriever.store.search_assets(query, sorted(self.visible_papers), limit=6)
                self.exposed_asset_ids.update(a["id"] for a in matched_assets)
            self.calls[-1]["result_count"] = len(results)
            return results
        return self._call("search_mars", {"query": query, "mode": self.mode}, action)

    # Backward-compatible alias for legacy callers and tests.
    search_ms3 = search_mars

    def trace_paths(self, paper_ids, query, cross_paper=False):
        def action():
            if not set(paper_ids).issubset(self.visible_papers):
                raise ValueError("只能追踪本次检索已暴露的论文")
            result = self.retriever.trace(set(paper_ids), query, cross_paper)
            self.paths.update({path["id"]: path for path in result["paths"]})
            self.alignments = result["candidate_alignments"]
            for item in [*result["paths"], *self.alignments]:
                self.exposed_ids.update(item["evidence_ids"])
            self.calls[-1]["result_count"] = len(result["paths"])
            return result
        return self._call("trace_paths", {"paper_ids": sorted(paper_ids), "cross_paper": cross_paper}, action)
    #inspect_evidence 在校验数量（最多 12 条）与“必须已暴露”权限后，
    # 从数据库拉取指定证据的完整原文及其直接关联（或同论文兜底最多 4 张）图片资产，
    # 登记进 opened / opened_assets 使其成为后续可引用的正式证据。
    def inspect_evidence(self, identifiers):
        #identifiers 就是准备打开阅读完整原文的“证据 ID 列表”（list[str]，即 evidence_ids，对应数据库 evidence 表的主键 id）。
        def action():
            if len(identifiers) > 12:
                raise ValueError("每次最多打开 12 条证据")
            if not set(identifiers).issubset(self.exposed_ids):
                raise ValueError("禁止打开本次工作区尚未暴露的证据编号")
            #records 里的 content 是完整未截断的原文，就是后面交给 LLM 写回答、逐条加引用的真正材料。
            records = self.retriever.store.get_evidence(identifiers)
            if len(records) != len(set(identifiers)):
                raise ValueError("证据记录不存在")
            #按证据 ID 分组的图片字典，格式是 evidence_id -> [该条证据关联的图片列表]。
            #linked_assets（list[dict]）：所有关联图片去重后的扁平列表（因为多条正文证据可能同时引用同一张图）。
            #直接读数据库拉取关联图片，避免重复查询
            by_ev, linked_assets = self.retriever.store.get_assets_for_evidence(identifiers)
            for asset in linked_assets:
                self.exposed_asset_ids.add(asset["id"])
                self.opened_assets[asset["id"]] = asset
            for record in records:
                record["asset_ids"] = [a["id"] for a in by_ev.get(record["id"], [])]
                self.opened[record["id"]] = record
            # If opened evidence had no direct image_ref links, attach up to 4 top exposed figure assets from the opened papers.
            if not self.opened_assets and self.exposed_asset_ids:
                opened_papers = {r["paper_id"] for r in records}
                extra = [a for a in self.retriever.store.get_assets(sorted(self.exposed_asset_ids)) if a["paper_id"] in opened_papers][:4]
                for asset in extra:
                    self.opened_assets[asset["id"]] = asset
            self.calls[-1]["result_count"] = len(records)
            self.calls[-1]["assets_opened"] = len(self.opened_assets)
            return records
        return self._call("inspect_evidence", {"evidence_ids": identifiers}, action)
