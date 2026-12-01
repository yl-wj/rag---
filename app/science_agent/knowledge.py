"""Conservative graph construction: mentions plus source-checked path annotations."""

import hashlib

from .text import matching_concepts, normalized


SCHEMAS = {
    "MS3": ["Material", "Sensor", "Signal", "System"],
    "MARS": ["Material", "Structure", "Response", "Application"],
}
PATH_STATUSES = {"framework", "illustrative", "proposal", "reported", "partial"}

#它被用来给图谱里的所有元素起 ID（实体节点 L39、路径 L60、角色节点 L67、各类边 L44/L72/L81），
def identifier(prefix, *parts):
    return prefix + hashlib.sha256("|".join(parts).encode()).hexdigest()[:16]


#anchor分成证据，再分成证据，再把证据细化为窗口，anchor就是指定的窗口，
# 并标记为第几页第几个证据的第几个引用
def _resolve(evidence, page, anchor):
    if not anchor or len(normalized(anchor)) < 8:
        raise ValueError("图谱标注必须提供至少 8 个字符的原文锚点")
    matches = [item["id"] for item in evidence if item["page"] == page and normalized(anchor) in normalized(item["content"])]
    if not matches:
        raise ValueError(f"图谱标注在第 {page} 页找不到原文锚点：{anchor[:70]}")
    return matches[:1]


def build_knowledge(paper, evidence, annotations=None):
    #paper["kind"]一共只有 3 种：research_paper	研究论文
    #research_plan	研究计划
    #review	综述

    paper_id = paper["id"]
    nodes, edges, paths = {}, [], []
    paper_node = "paper:" + paper_id
    nodes[paper_node] = {"id": paper_node, "paper_id": paper_id, "label": paper["title"], "node_type": "Paper", "concept_key": "",
                         "properties": {"kind": paper["kind"]}}
    mentions = {}
    for item in evidence:
        #item["role"] ：article	正文内容（普通论文）
        #proposal	提案内容（研究计划）
        #reference	参考文献列表
        if item["role"] == "reference":
            continue
        #key	"cnt"	概念的标准化英文 ID，全局唯一，用于跨语言/跨写法对齐（存进图谱节点 concept_key，做检索匹配、对齐都用它）
        #label	"碳纳米管 / CNT"	给人看的双语显示名，用在图谱节点 label、缺口提示、前端展示等 UI 文案里
        #kind	"Material"	概念的类别，取值如 Framework / Method / Concept / Constraint / Material / Sensor / Signal / System / Dataset / Metric，用于分类过滤（比如"Framework/Dataset 是身份约束"）
        #_aliases	["carbon nanotube", ...]	这个概念的所有别名（同义词）列表，中英文缩写/全称都在里面，是匹配的依据
        for key, label, kind, _aliases in matching_concepts(item["content"]):

            node_id = identifier("entity:", paper_id, key, kind)
            nodes[node_id] = {"id": node_id, "paper_id": paper_id, "label": label, "node_type": kind,
                              "concept_key": key, "properties": {"extraction": "vocabulary_mention", "experimental_identity": False}}
            mentions.setdefault(node_id, []).append(item["id"])
    #它做的是反向索引：同一个概念（比如"碳纳米管"）可能在很多个切片里被提到，而同一个切片也可能命中多个概念。mentions 最终长这样：
    # {
    #     "entity:abc123...": ["P_xxx:E0001", "P_xxx:E0007", "P_xxx:E0012"],  # 碳纳米管节点 → 提到它的证据
    #     "entity:def456...": ["P_xxx:E0003"],  # RGO 节点 → 提到它的证据
    # }
    for node_id, ids in mentions.items():
        edges.append({"id": identifier("edge:", paper_node, node_id), "paper_id": paper_id,
                      "source": paper_node, "target": node_id, "relation": "DISCUSSES", "evidence_ids": ids,
                      "status": "mention", "properties": {"meaning": "原文出现该术语；不代表因果或实验验证"}})
    #annotation：单条路径标注。
    #这一行是遍历"功能路径标注"的循环起点：
    # 用 or [] 兜底空值、用 enumerate 拿到序号。
    # 整个循环负责把每条标注校验后转成图谱里的角色节点、定向边和路径记录——和前面"概念提及"那半段相比，
    # 它构建的是有方向、有证据支撑的功能链条，是知识图谱里最有价值的骨干结构。
    #今天先到这里了
    for index, annotation in enumerate(annotations or []):
        #两种：1 annotation["schema"] 是 "MS3" 2 annotation["schema"] 是 "MARS"
        schema = annotation["schema"]
        expected = SCHEMAS.get(schema)
        if expected is None:
            raise ValueError(f"未知功能路径 schema: {schema}")
        # PATH_STATUSES = {"framework", "illustrative", "proposal", "reported", "partial"}
        status = annotation["status"]
        if status not in PATH_STATUSES:
            raise ValueError("未知路径证据状态")
        if paper["kind"] == "research_plan" and status == "reported":
            raise ValueError("研究计划中的路线不能标为已报道实验")
        role_data = annotation["roles"]
        if not role_data or not set(role_data).issubset(expected):
            raise ValueError("路径角色不符合 schema")
        path_id = identifier("path:", paper_id, str(index), annotation["statement"])
        role_nodes, all_evidence, path_edges = {}, [], []
        for role in expected:
            if role not in role_data:
                continue
            item = role_data[role]
            ids = _resolve(evidence, item.get("page", annotation["page"]), item["anchor"])
            node_id = identifier("role:", path_id, role, item["label"])
            role_nodes[role] = node_id
            all_evidence.extend(ids)
            nodes[node_id] = {"id": node_id, "paper_id": paper_id, "label": item["label"], "node_type": role,
                              "concept_key": "", "properties": {"schema": schema, "path_id": path_id, "status": status, "evidence_ids": ids}}
            edges.append({"id": identifier("edge:", paper_node, node_id), "paper_id": paper_id,
                          "source": paper_node, "target": node_id, "relation": "DESCRIBES", "evidence_ids": ids,
                          "status": status, "properties": {"schema": schema}})
        supported_pairs = set()
        for transition in annotation.get("transitions", []):
            first, second = transition["from"], transition["to"]
            if first not in role_nodes or second not in role_nodes or expected.index(second) - expected.index(first) != 1:
                raise ValueError("路径只允许有证据支持的相邻角色定向连接")
            ids = _resolve(evidence, transition.get("page", annotation["page"]), transition["anchor"])
            edge_id = identifier("edge:", path_id, first, second)
            edges.append({"id": edge_id, "paper_id": paper_id, "source": role_nodes[first], "target": role_nodes[second],
                          "relation": first.upper() + "_TO_" + second.upper(), "evidence_ids": ids,
                          "status": status, "properties": {"schema": schema, "anchor": transition["anchor"]}})
            supported_pairs.add((first, second))
            path_edges.append(edge_id)
            all_evidence.extend(ids)
        gaps = [f"缺失角色: {role}" for role in expected if role not in role_nodes]
        gaps.extend(f"缺失关系证据: {first} → {second}" for first, second in zip(expected, expected[1:]) if (first, second) not in supported_pairs)
        gaps.extend(annotation.get("extraction_warnings", []))
        conditions = []
        for condition in annotation.get("conditions", []):
            if isinstance(condition, dict):
                ids = _resolve(evidence, condition.get("page", annotation["page"]), condition["anchor"])
                all_evidence.extend(ids)
                conditions.append({"text": condition["text"], "evidence_ids": ids, "source_quote": condition["anchor"]})
            else:
                conditions.append(condition)
        paths.append({"id": path_id, "paper_id": paper_id, "schema_name": schema, "statement": annotation["statement"], "status": status,
                      "roles": {role: item["label"] for role, item in role_data.items()}, "node_ids": list(role_nodes.values()),
                      "edge_ids": path_edges, "evidence_ids": list(dict.fromkeys(all_evidence)), "gaps": gaps,
                      "conditions": conditions})
    return list(nodes.values()), edges, paths
