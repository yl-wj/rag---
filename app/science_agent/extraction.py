"""Evidence-first, source-aligned MARS extraction for research papers."""

import hashlib
import json
import re

from .config import PROJECT_ROOT
from .knowledge import MARS_ROLE_ALIASES, build_knowledge
from .text import split_page, tokenize


def _strip_thinking_and_fences(content: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", content or "", flags=re.S).strip()
    return re.sub(r"^```(?:json)?\s*|\s*```$", "", text).strip()


#role 三种取值很重要：
# article —— 正文（可检索、可引用）
# reference —— 参考文献（检索时一律排除）
# proposal —— 研究计划
def extraction_windows(evidence):
    """evidence 被 extraction_windows 转成带 quote_id 的窗口，方便大模型精确锚定原文："""
    eligible = [item for item in evidence if item["role"] != "reference"]
    selected = eligible[:5]
    patterns = re.compile(
        r"architecture|microstructure|morphology|catalyst|electrode|battery|supercapacitor|solar|photovoltaic|"
        r"membrane|separation|efficiency|capacity|conductivity|thermal|biomedical|actuat|sensor|strain|cycle|"
        r"stability|demonstrat|device|performance|application|monitor",
        re.I,
    )
    remaining = sorted(eligible[5:], key=lambda item: (-len(patterns.findall(item["content"])), item["ordinal"]))
    selected += remaining[:9]
    selected = sorted({item["id"]: item for item in selected}.values(), key=lambda item: item["ordinal"])
    payload, lookup = [], {}
    for record in selected:
        windows = []
        for index, quote in enumerate(split_page(record["content"], 420, 60), 1):
            if len(quote) < 8:
                continue
            quote_id = f"Q{index}"
            windows.append({"quote_id": quote_id, "text": quote})
            lookup[(record["id"], quote_id)] = {"page": record["page"], "anchor": quote}
        payload.append({"evidence_id": record["id"], "page": record["page"], "section": record["section"], "windows": windows})
    return payload, lookup


def resolve_trajectories(value, lookup):
    """resolve_trajectories 是 LLM 抽取结果的防幻觉校验器与原文回填器（统一 MARS Schema）"""
    if not isinstance(value, dict) or not isinstance(value.get("trajectories"), list) or not value["trajectories"]:
        raise ValueError("抽取没有返回可检查的功能记录")
    result = []
    valid_roles = {"Material", "Architecture", "Response", "System"}
    allowed = {("Material", "Architecture"), ("Architecture", "Response"), ("Response", "System")}
    for raw in value["trajectories"][:1]:
        if raw.get("status") not in {"reported", "partial"}:
            raise ValueError("抽取状态无效")

        def resolve(item):
            key = (item.get("evidence_id"), item.get("quote_id"))
            if key not in lookup:
                raise ValueError("抽取引用了未提供的原文窗口")
            return lookup[key]

        roles, warnings = {}, []
        for raw_role, item in raw.get("roles", {}).items():
            role = MARS_ROLE_ALIASES.get(raw_role, raw_role)
            if role not in valid_roles or not isinstance(item, dict):
                warnings.append("未纳入无效角色: " + str(raw_role))
                continue
            try:
                source = resolve(item)
            except (ValueError, TypeError):
                warnings.append("未纳入缺少有效来源窗口的角色: " + role)
                continue
            label = str(item.get("label", "")).strip()
            if not label or len(label) > 180:
                warnings.append("未纳入术语无效的角色: " + role)
                continue
            if re.search(r"[\u4e00-\u9fff]", label) and not re.search(r"[\u4e00-\u9fff]", source["anchor"]):
                warnings.append("未纳入未对齐原文术语的角色: " + role)
                continue
            words = set(tokenize(label))
            if words and len(words.intersection(tokenize(source["anchor"]))) / len(words) < .6:
                warnings.append("未纳入未对齐原文术语的角色: " + role)
                continue
            roles[role] = {"label": label, **source}
        transitions, accepted_pairs = [], set()
        for item in raw.get("transitions", [])[:6]:
            pair = (MARS_ROLE_ALIASES.get(item.get("from"), item.get("from")),
                    MARS_ROLE_ALIASES.get(item.get("to"), item.get("to")))
            if pair not in allowed or any(role not in roles for role in pair):
                warnings.append("未纳入缺少端点或方向无效的关系: " + str(pair))
                continue
            if pair in accepted_pairs:
                continue
            try:
                source = resolve(item)
            except (ValueError, TypeError):
                warnings.append("未纳入缺少来源窗口的关系: " + str(pair))
                continue
            transitions.append({"from": pair[0], "to": pair[1], **source})
            accepted_pairs.add(pair)
        conditions = []
        for item in raw.get("conditions", [])[:6]:
            try:
                conditions.append({"text": str(item["text"])[:600], **resolve(item)})
            except (ValueError, KeyError, TypeError):
                warnings.append("未纳入缺少来源窗口的实验条件")
        if not roles:
            raise ValueError("未抽取到有来源的角色")
        complete = len(roles) == 4 and accepted_pairs == allowed
        statement = str(raw.get("statement", ""))[:1000]
        if warnings:
            statement = "已定位 MARS 角色：" + "；".join(f"{role}={item['label']}" for role, item in roles.items()) + "。缺少支持的连接保持缺失。"
        result.append({"schema": "MARS", "page": next(iter(roles.values()))["page"],
                       "statement": statement, "status": "reported" if complete else "partial",
                       "roles": roles, "transitions": transitions, "conditions": conditions,
                       "extraction_warnings": warnings})
    return result
#大模型抽取结果的标准示例
# {
#   "trajectories": [
#     {
#       "statement": "基于 PVDF 压电纳米纱线构建柔性压电传感器，将机械形变转化为电压信号，用于监测人体呼吸。",
#       "status": "reported",
#       "roles": {
#         "Material": {
#           "label": "PVDF piezoelectric nanoyarns",
#           "evidence_id": "paper_01_p1",
#           "quote_id": "Q2"
#         },
#         "Sensor": {
#           "label": "wearable piezoelectric strain sensor",
#           "evidence_id": "paper_01_p2",
#           "quote_id": "Q1"
#         },
#         "Signal": {
#           "label": "output voltage",
#           "evidence_id": "paper_01_p5",
#           "quote_id": "Q4"
#         },
#         "System": {
#           "label": "respiration monitoring",
#           "evidence_id": "paper_01_p7",
#           "quote_id": "Q3"
#         }
#       },
#       "transitions": [
#         {
#           "from": "Material",
#           "to": "Sensor",
#           "evidence_id": "paper_01_p2",
#           "quote_id": "Q1"
#         },
#         {
#           "from": "Sensor",
#           "to": "Signal",
#           "evidence_id": "paper_01_p5",
#           "quote_id": "Q4"
#         },
#         {
#           "from": "Signal",
#           "to": "System",
#           "evidence_id": "paper_01_p7",
#           "quote_id": "Q3"
#         }
#       ],
#       "conditions": [
#         {
#           "text": "在 0–50% 应变范围内测试 1000 次循环",
#           "evidence_id": "paper_01_p5",
#           "quote_id": "Q2"
#         }
#       ]
#     }
#   ]
# }
def extract_trajectories(settings, paper, evidence):
    from langchain_openai import ChatOpenAI
    from langchain_core.messages import HumanMessage, SystemMessage

    prompt = (PROJECT_ROOT / "prompts/science_extract.prompt").read_text(encoding="utf-8")
    windows, lookup = extraction_windows(evidence)
    payload = {"paper_title": paper["title"], "doi": paper["metadata"].get("doi"), "evidence": windows}
    signature = hashlib.sha256((prompt + settings.llm_model + json.dumps(payload, sort_keys=True, ensure_ascii=False)).encode()).hexdigest()
    directory = settings.data_dir / "extraction"
    directory.mkdir(parents=True, exist_ok=True)
    cache = directory / (paper["id"] + ".json")
    if cache.is_file():
        stored = json.loads(cache.read_text(encoding="utf-8"))
        if stored.get("signature") == signature:
            build_knowledge(paper, evidence, stored["annotations"])
            return stored["annotations"]
    if "dashscope" in settings.llm_base_url:
        options = {"extra_body": {"enable_thinking": settings.llm_enable_thinking}}
    elif settings._is_local_url(settings.llm_base_url):
        options = {"extra_body": {"chat_template_kwargs": {"enable_thinking": settings.llm_enable_thinking}}}
    else:
        options = {}
    client = ChatOpenAI(model=settings.llm_model, base_url=settings.llm_base_url, api_key=settings.llm_api_key or "EMPTY",
                        temperature=0, max_tokens=2100, timeout=max(60, settings.llm_timeout), max_retries=0,
                        model_kwargs={"response_format": {"type": "json_object"}}, **options)
    messages = [SystemMessage(content=prompt), HumanMessage(content=json.dumps(payload, ensure_ascii=False))]
    for attempt in range(2):
        response = client.invoke(messages)
        try:
            value = json.loads(_strip_thinking_and_fences(response.content))
            annotations = resolve_trajectories(value, lookup)
            build_knowledge(paper, evidence, annotations)
            cache.write_text(json.dumps({"signature": signature, "paper_id": paper["id"], "model": settings.llm_model,
                                         "review_status": "source_aligned_not_expert_reviewed", "annotations": annotations},
                                        ensure_ascii=False, indent=2), encoding="utf-8")
            return annotations
        except (ValueError, KeyError, TypeError) as error:
            (directory / (paper["id"] + ".failed.json")).write_text(json.dumps({
                "paper_id": paper["id"], "validation_error": str(error), "response": response.content,
                "review_status": "rejected_not_imported"}, ensure_ascii=False, indent=2), encoding="utf-8")
            if attempt:
                raise ValueError(f"{paper['source_name']} 的功能记录未通过原文与 schema 检查，请核对抽取结果") from error
            messages.extend([response, HumanMessage(content="Validation failed: " + str(error) + ". Correct the JSON using only supplied source windows. Omit unsupported roles or relations.")])
    raise RuntimeError("抽取未完成")
