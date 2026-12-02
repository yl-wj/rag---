"""Text normalization and a small, inspectable bilingual domain vocabulary."""

from collections import Counter
import re
import unicodedata

#CONCEPTS 是项目内置的一张手工维护的双语领域词典（中英文同义词表），专门把中文提问、英文缩写、全称统一映射到同一个标准概念。
# A mention is an indexing hint. It never establishes a functional relation.
CONCEPTS = [
    ("pathanchor", "PathAnchor", "Framework", ["pathanchor"]),
    ("ms3", "MS³", "Framework", ["ms3", "ms³", "material–sensor–signal–system", "material-sensor-signal-system"]),
    ("mars", "MARS Graph", "Framework", ["mars graph", "mars 功能", "mars 的", "mars 新", "mars 没有", "mars 不能"]),
    ("paper2agent", "Paper2Agent", "Method", ["paper2agent"]),
    ("scholarstack", "ScholarStack", "Method", ["scholarstack"]),
    ("graphagents", "GraphAgents", "Method", ["graphagents"]),
    ("evidence", "来源证据 / Evidence", "Concept", ["evidence", "证据", "原文"]),
    ("trajectory", "功能路径 / Trajectory", "Concept", ["trajectory", "trajectories", "functional path", "功能路线", "功能关系", "路径", "功能轨迹"]),
    ("provenance", "来源追溯 / Provenance", "Concept", ["provenance", "source-linked", "来源", "追溯"]),
    ("boundary", "证据边界 / Boundary", "Constraint", ["boundary", "boundaries", "unsupported", "insufficient", "证据边界", "缺口", "尚未验证"]),
    ("conditions", "实验条件 / Conditions", "Constraint", ["condition", "conditions", "条件", "strain range", "temperature"]),
    ("citation", "引用审计 / Citation", "Method", ["citation", "citations", "claim-cited", "引用", "逐主张"]),
    ("retrieval", "检索 / Retrieval", "Method", ["retrieval", "retrieve", "retrieved", "检索", "bm25", "fts5"]),
    ("tool_budget", "工具预算 / Tool budget", "Constraint", ["six-call", "six calls", "budget", "预算", "工具调用"]),
    ("evaluation", "评测 / Evaluation", "Method", ["evaluation", "benchmark", "benchmarks", "评测", "盲审", "消融"]),
    ("benchmark_construction", "评测构建 / Benchmark construction", "Method", ["model-generated", "expert-authored", "benchmark construction", "experts selected", "expert defined", "构建方式", "构建差异", "题集", "专家编写", "模型生成"]),
    ("agent_tools", "只读工具 / Read-only tools", "Method", ["search ms3", "trace paths", "inspect evidence", "read-only tools", "只读工具", "工具"]),
    ("fs_evidenceqa", "FS EvidenceQA", "Dataset", ["fs evidenceqa", "flexible-sensor evidenceqa"]),
    ("expert_review", "专家审查 / Expert review", "Method", ["expert", "human validation", "human review", "专家", "人工"]),
    ("cost", "查询成本 / Query cost", "Metric", ["token", "tokens", "cost", "成本", "耗时"]),
    ("cnt", "碳纳米管 / CNT", "Material", ["carbon nanotube", "cnt", "cnts", "swcnt", "碳纳米管"]),
    ("rgo", "还原氧化石墨烯 / RGO", "Material", ["rgo", "reduced graphene", "graphene", "石墨烯"]),
    ("egain", "EGaIn", "Material", ["egain", "gallium", "液态金属"]),
    ("fr_paei", "Fr-PAEI", "Material", ["fr-paei", "polyampholyte"]),
    ("piezoelectric", "压电复合材料 / Piezoelectric composite", "Material", ["piezoelectric", "压电"]),
    ("strain_sensor", "应变传感器 / Strain sensor", "Sensor", ["strain sensor", "strain sensing", "应变传感"]),
    ("touch_sensor", "触觉传感器 / Touch sensor", "Sensor", ["touch sensor", "触觉", "触摸"]),
    ("humidity_sensor", "湿度传感 / Humidity", "Sensor", ["humidity", "湿度"]),
    ("resistance", "电阻响应 / Resistance", "Signal", ["resistance", "resistive", "r/r0", "电阻"]),
    ("capacitance", "电容响应 / Capacitance", "Signal", ["capacitance", "capacitive", "电容"]),
    ("voltage", "电压响应 / Voltage", "Signal", ["voltage", "电压"]),
    ("ecg", "心电记录 / ECG", "System", ["ecg", "electrocardio", "心电"]),
    ("motion", "运动监测 / Motion monitoring", "System", ["motion monitor", "body motion", "运动监测"]),
    ("clinical", "临床验证 / Clinical validation", "Constraint", ["clinical", "临床"]),
    ("pvdf", "聚偏氟乙烯 / PVDF", "Material", ["pvdf", "polyvinylidene fluoride", "聚偏氟乙烯"]),
    ("mxene", "MXene", "Material", ["mxene", "ti3c2tx", "二维碳化物"]),
    ("agnw", "银纳米线 / AgNW", "Material", ["agnw", "agnws", "silver nanowire", "银纳米线"]),
    ("pdms", "PDMS", "Material", ["pdms", "polydimethylsiloxane", "聚二甲基硅氧烷"]),
    ("tpu", "聚氨酯 / TPU", "Material", ["tpu", "polyurethane", "waterborne polyurethane", "聚氨酯"]),
    ("hydrogel", "水凝胶 / Hydrogel", "Material", ["hydrogel", "hydrogels", "水凝胶"]),
    ("pva", "聚乙烯醇 / PVA", "Material", ["pva", "poly(vinyl alcohol)", "聚乙烯醇"]),
    ("gnr", "石墨烯纳米带 / GNR", "Material", ["gnr", "gnrs", "graphene nanoribbon", "石墨烯纳米带"]),
    ("respiration", "呼吸监测 / Respiration", "System", ["respiration", "breathing", "breath", "respiratory", "呼吸"]),
    ("pulse", "脉搏监测 / Pulse", "System", ["pulse", "pulses", "脉搏"]),
    ("thermal_management", "热管理 / Thermal management", "System", ["thermal management", "thermal conductive", "热管理", "导热"]),
    ("triboelectric", "摩擦电传感 / Triboelectric", "Sensor", ["triboelectric", "摩擦电"]),
    ("piezoelectric_sensor", "压电传感 / Piezoelectric sensing", "Sensor", ["piezoelectric", "压电"]),
    ("sweat", "汗液通透性 / Sweat permeability", "Constraint", ["sweat", "breathable", "汗液", "透气"]),
    ("human_motion", "人体运动 / Human motion", "System", ["human motion", "human activity", "finger", "wrist", "joint", "手指", "关节", "人体运动"]),
    # MARS-MM 13-domain functional materials concepts & multimodal characterization terms
    ("mars_mm", "MARS-MM", "Framework", ["mars-mm", "mars_mm", "observation ledger", "condition-compatibility"]),
    ("architecture", "微观架构 / Architecture", "Architecture", ["architecture", "microstructure", "morphology", "nanofiber", "nanosheet", "core-shell", "porous", "hierarchical", "微观结构", "形貌", "架构", "多孔", "核壳"]),
    ("battery", "电化学储能 / Battery & Storage", "System", ["lithium-ion", "lib", "sodium-ion", "zinc-ion", "supercapacitor", "battery", "anode", "cathode", "electrolyte", "锂离子电池", "钠离子电池", "超级电容器", "储能", "电池", "正极", "负极", "电解液"]),
    ("catalysis", "催化转化 / Catalysis", "System", ["catalyst", "catalysis", "electrocatalyst", "photocatalyst", "her", "oer", "orr", "co2rr", "overpotential", "催化", "催化剂", "电催化", "光催化", "析氢", "析氧", "过电位"]),
    ("photovoltaic", "光伏光电 / Photovoltaics", "System", ["solar cell", "dssc", "perovskite", "photovoltaic", "pce", "ipce", "photodetector", "optoelectronic", "太阳能电池", "钙钛矿", "光伏", "光电", "光电转换效率"]),
    ("membrane", "分离传输 / Separation & Membrane", "System", ["membrane", "filtration", "adsorption", "desalination", "permeability", "selectivity", "separation", "膜分离", "吸附", "过滤", "渗透率", "选择性"]),
    ("actuation", "驱动自适应 / Actuation", "System", ["actuator", "actuation", "soft robot", "shape memory", "artificial muscle", "驱动器", "形状记忆", "软体机器人", "人工肌肉"]),
    ("biomedical", "生物医用 / Biomedical", "System", ["biomedical", "drug delivery", "tissue engineering", "antibacterial", "biocompatib", "wound healing", "scaffold", "生物医用", "药物递送", "组织工程", "抗菌", "生物相容"]),
    ("energy_harvesting", "能量收集 / Energy Harvesting", "System", ["teng", "peng", "nanogenerator", "energy harvesting", "thermoelectric", "纳米发电机", "能量收集", "热电"]),
    ("protective", "防护表面 / Protective Coating", "System", ["anticorrosion", "anti-corrosion", "superhydrophobic", "coating", "flame retardant", "wear resistance", "防腐", "超疏水", "防护涂层", "阻燃"]),
    ("sem_microscopy", "显微表征 / SEM & TEM", "Method", ["sem", "tem", "afm", "xrd", "xps", "raman", "ftir", "eis", "microscopy", "micrograph", "电镜", "扫描电镜", "透射电镜", "微观形貌", "表征"]),
    ("response_curve", "响应曲线 / Response Curve", "Response", ["curve", "plot", "spectrum", "spectra", "cyclic voltammetry", "j-v", "i-v", "nyquist", "stress-strain", "曲线", "光谱", "循环伏安", "极化曲线", "阻抗谱"]),
]
#STOP_WORDS 是英文停用词集合（set[str]），用来在分词时把“到处都出现、但没有信息量”的高频词直接过滤掉。
STOP_WORDS = set("a an and are as at be been being by can could did do does for from had has have how i if in into is it its may more most not of on one only or our per so than that the their these they this those through to under use used using was we were what when where which while who why will with without would you your paper papers study studies scientific system systems method methods answer question new results based also between".split())
# QUERY_STOP_ZH 是对应的中文停用词集合，如 "什么"、"如何"、"论文"、"研究"。）
QUERY_STOP_ZH = {"什么", "如何", "哪些", "为什么", "怎么", "是否", "可以", "这个", "一种", "论文", "研究", "介绍", "请问", "之间", "以及", "它们", "分别"}


def normalized(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).casefold()
    return re.sub(r"\s+", " ", text).strip()


def contains_alias(text: str, alias: str) -> bool:
    haystack, needle = normalized(text), normalized(alias)
    if re.fullmatch(r"[a-z0-9_]+", needle):
        return re.search(r"(?<![a-z0-9_])" + re.escape(needle) + r"(?![a-z0-9_])", haystack) is not None
    return needle in haystack

#matching_concepts 是一张手工维护的双语领域词典（CONCEPTS）的查询器：
# 把中文提问、英文缩写、英文全称都通过 contains_alias 归一化后做匹配，
# 最终统一映射到一个个标准概念 key（如 cnt、strain_sensor），供下游做概念重叠计算、身份约束判断等。它不做任何排序或打分，
# 只负责"这段文本提到了哪些已知概念"。
def matching_concepts(text: str):
    return [item for item in CONCEPTS if any(contains_alias(text, alias) for alias in item[3])]


def tokenize(text: str) -> list[str]:
    text = normalized(text)
    words = [w for w in re.findall(r"[a-z][a-z0-9_]*(?:-[a-z0-9]+)*", text) if len(w) > 1 and w not in STOP_WORDS]
    for run in re.findall(r"[\u4e00-\u9fff]+", text):
        words.extend(run[i:i + 2] for i in range(len(run) - 1) if run[i:i + 2] not in QUERY_STOP_ZH)
    return words


def index_tokens(text: str) -> list[str]:
    tokens = tokenize(text)
    for key, _label, _kind, _aliases in matching_concepts(text):
        tokens.extend([f"concept_{key}"] * 3)
    return tokens


def query_terms(text: str) -> list[str]:
    return list(dict.fromkeys(index_tokens(text)))[:48]


def clean_page(text: str, line_numbered: bool = False) -> str:
    text = unicodedata.normalize("NFKC", text).replace("\x00", "")
    lines = text.splitlines()
    # Margin line numbers are removed by PDF coordinates, never by value: figure
    # axes and experimental measurements can also occupy a numeric-only line.
    text = "\n".join(lines)
    text = re.sub(r"([A-Za-z])-\n(?=[a-z])", r"\1", text)
    text = re.sub(r"[ \t]+", " ", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def split_page(text: str, size: int, overlap: int) -> list[str]:
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            floor = start + size // 2
            boundary = max(text.rfind(mark, floor, end) for mark in ["\n\n", ". ", "。", "\n"])
            if boundary >= floor:
                end = boundary + 1
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end == len(text):
            break
        start = max(start + 1, end - overlap)
    return chunks

#从一段长文本里，截取一个包含"查询关键词最密集区域"的连续片段，用于展示/引用时突出相关上下文。
def excerpt(text: str, query: str, limit: int = 460) -> str:
    """Return an exact contiguous excerpt, including the neighborhood of matching terms."""
    if len(text) <= limit:
        return text
    terms = tokenize(query)
    positions = [m.start() for term in terms for m in re.finditer(re.escape(term), text, re.IGNORECASE)]
    for _key, _label, _kind, aliases in matching_concepts(query):
        positions.extend(m.start() for alias in aliases for m in re.finditer(re.escape(alias), text, re.IGNORECASE))
    if positions:
        # Prefer the densest window instead of always quoting a page's first sentence.
        center = max(positions, key=lambda pos: sum(abs(pos - other) < limit // 2 for other in positions))
        start = min(max(0, center - limit // 3), len(text) - limit)
    else:
        start = 0
    return text[start:start + limit]
