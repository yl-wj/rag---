import json
import re

from .config import PROJECT_ROOT
from .multimodal import strip_thinking_and_fences
from .text import excerpt, normalized, split_page


def generate_draft(settings, question, opened, paths, opened_assets=None, observation_ledger=None):
    from langchain_openai import ChatOpenAI
    from langchain_core.messages import HumanMessage, SystemMessage

    options = {}
    if "dashscope" in settings.llm_base_url:
        options["extra_body"] = {"enable_thinking": settings.llm_enable_thinking}
    elif settings._is_local_url(settings.llm_base_url):
        options["extra_body"] = {"chat_template_kwargs": {"enable_thinking": settings.llm_enable_thinking}}
    client = ChatOpenAI(model=settings.llm_model, api_key=settings.llm_api_key or "EMPTY",
                        base_url=settings.llm_base_url, temperature=0, max_tokens=2400,
                        timeout=settings.llm_timeout, max_retries=0,
                        model_kwargs={"response_format": {"type": "json_object"}}, **options)
    quote_lookup = {}
    evidence_payload = []
    for item in opened:
        windows = []
        for index, quote in enumerate(split_page(item["content"], 420, 60), 1):
            if len(quote) < 8:
                continue
            quote_id = f"Q{index}"
            quote_lookup[(item["id"], quote_id)] = quote
            windows.append({"quote_id": quote_id, "source_text": quote})
        evidence_payload.append({
            "evidence_id": item["id"], "paper_title": item["paper_title"],
            "paper_label": item.get("paper_metadata", {}).get("short_name") or item["paper_title"],
            "paper_kind": item["paper_kind"], "page": item["page"], "section": item["section"],
            "linked_asset_ids": item.get("asset_ids", []), "source_windows": windows,
        })
    assets_payload = [
        {
            "asset_id": a["id"], "kind": a.get("kind", "figure"),
            "paper_label": a.get("paper_metadata", {}).get("short_name") or a.get("paper_title", ""),
            "label": a["label"], "page": a["page"], "image_function": a.get("image_function", ""),
            "contains_microscopy": bool(a.get("contains_microscopy")),
            "caption": (a.get("caption") or "")[:400],
            #vlm_summary：单张图的持久化静态摘要
            "vlm_summary": (a.get("vlm_summary") or "")[:400],
            **({"table_markdown": (a.get("metadata") or {}).get("table_markdown", "")[:1600]} if a.get("kind") == "table" else {}),
        }
        for a in (opened_assets or [])[:12]
    ]
    payload = {
        "question": question,
        "evidence": evidence_payload,
        "paths": [{"statement": path["statement"], "schema": path["schema_name"], "status": path["status"],
                   "roles": path.get("roles", {}), "gaps": path["gaps"], "conditions": path["conditions"]} for path in paths],
        "assets": assets_payload,
    # observation_ledger（多模态观察台账）是上一节点_observe调build_observation_ledger
    # 让Qwen多模态看完本次打开的原图（最多4张）后，整理出来的一份结构化读图笔记字典
        "observation_ledger": observation_ledger or {"enabled": False, "observations": [], "sample_links": [], "condition_checks": []},
    }
    response = client.invoke([
        SystemMessage(content=(PROJECT_ROOT / "prompts/science_answer.prompt").read_text(encoding="utf-8")),
        HumanMessage(content=json.dumps(payload, ensure_ascii=False)),
    ])
    content = response.content
    if not isinstance(content, str):
        raise ValueError("模型未返回文本 JSON")
    content = strip_thinking_and_fences(content)
    value = json.loads(content)
    if not isinstance(value, dict) or not isinstance(value.get("claims"), list):
        raise ValueError("模型输出不符合科学问答 JSON 约定")
    #：逐条遍历大模型输出的每条结论 claim 和里面的每条引用 citation，
    # 看到 quote_id 就去 quote_lookup 里把对应的真实原文查出来，填进 citation["quote"]：
    for claim in value["claims"]:
        if not isinstance(claim, dict) or not isinstance(claim.get("citations"), list):
            continue
        for citation in claim["citations"]:
            if isinstance(citation, dict) and "quote_id" in citation:
                citation["quote"] = quote_lookup.get((citation.get("evidence_id"), citation.get("quote_id")))
    return value


def extractive_draft(question, opened, reason):
    if not opened:
        return {"status": "insufficient", "claims": [], "boundary": ["当前语料与检索范围内没有找到可打开的相关证据。"]}
    return {
        "status": "evidence_only",
        "claims": [{"text": "原文摘录：" + (quote := excerpt(item["content"], question, 400)),
                    "citations": [{"evidence_id": item["id"], "quote": quote}],
                    "asset_ids": list(item.get("asset_ids", []))[:2]}
                   for item in opened[:5]],
        "boundary": [reason, "以下内容为检索原文，尚未形成对问题的生成式综合判断。"],
    }

#raw_table 就是大模型在回答初稿里“还没经过质检的原始对比表”
#_audit_comparison_table 用来清洗和逐格质检大模型生成的跨样本/跨论文对比表：
# 检查表头、行数、长度和条件状态是否合法，并核对每个单元格绑定的 evidence_id 是否真在本次打开的原文里（通过标 verified: True，
# 没通过则清空假编号并累计未验证单元格数 unverified_cells），防止模型在表格里夹带无来源数字。
def _audit_comparison_table(raw_table, opened):
    if not isinstance(raw_table, dict):
        return None
    columns = raw_table.get("columns")
    rows = raw_table.get("rows")
    if not isinstance(columns, list) or not columns or not isinstance(rows, list) or not rows:
        return None
    clean_cols = [str(c).strip()[:80] for c in columns[:8]]
    clean_rows = []
    unverified_cells = 0
    for row in rows[:10]:
        if not isinstance(row, list):
            continue
        clean_row = []
        for cell in row[:len(clean_cols)]:
            if isinstance(cell, dict):
                val = str(cell.get("value", "")).strip()[:200]
                eid = cell.get("evidence_id")
                verified = isinstance(eid, str) and eid in opened
                if not verified and val:
                    unverified_cells += 1
                clean_row.append({"value": val, "evidence_id": eid if verified else None, "verified": verified})
            else:
                val = str(cell).strip()[:200]
                if val:
                    unverified_cells += 1
                clean_row.append({"value": val, "evidence_id": None, "verified": False})
        if clean_row:
            clean_rows.append(clean_row)
    if not clean_rows:
        return None
    cond_status = raw_table.get("condition_status")
    if cond_status not in {"compatible", "condition-mismatch", "insufficient-evidence"}:
        cond_status = "insufficient-evidence"
    return {
        "title": str(raw_table.get("title") or "跨样本/跨论文结构化对比")[:160],
        "columns": clean_cols,
        "rows": clean_rows,
        "condition_status": cond_status,
        "unverified_cells": unverified_cells,
    }

#audit_draft 是对回答初稿做全量来源质检与清洗的纯规则函数：
# 逐条核对结论（claims）、对比表和边界说明中引用的原文编号、原句摘录和图表 ID 是否真实属于本次已打开的证据
# （剔除不合格主张和假图号、自动补挂关联图，并把内部编号替换成《论文名》），最终输出合规回答结果与审计统
def audit_draft(draft, opened, opened_assets=None):
    """Check provenance, exact quotes, opened asset_ids, and table cell citations without claiming semantic entailment."""
    valid, rejected = [], []
    opened_assets = opened_assets or {}
    source_labels = {eid.split(":")[0]: item.get("paper_metadata", {}).get("short_name") or item.get("paper_title", "所引文献")
                     for eid, item in opened.items()}
    # 匹配内部论文/证据编号（带 :E 编号的 P_*，或真实结构化 ID），避免误伤论文正文里的物理变量如 P_on / P_0 / P_c
    id_pattern = re.compile(
        r"\b(?:P_[a-zA-Z0-9_]+:E\d+|(?:P_(?:[0-9a-f]{12}|\d{4,}|MS3T_\d+)|FD_EXP_[a-zA-Z0-9]+|DL\d+_[a-zA-Z0-9._-]+|HI_LOCAL_\d+)(?::E\d+)?)\b"
    )

    # 替换前：P_1a2b3c: E0005报道该材料灵敏度达到12.5
    # 替换后：《某CNT应变传感器论文》 报道该材料灵敏度达到12.5
    def display_sources(text):
        return id_pattern.sub(lambda match: "《" + source_labels.get(match[0].split(":")[0], "所引文献") + "》", text)

    dropped_assets = 0
    for index, claim in enumerate(draft.get("claims", [])[:7]):
        reason = ""
        if not isinstance(claim, dict) or not isinstance(claim.get("text"), str) or not claim["text"].strip():
            rejected.append({"claim_index": index, "reason": "主张格式无效"})
            continue
        citations = claim.get("citations", [])
        if not isinstance(citations, list) or not 1 <= len(citations) <= 4:
            reason = "主张缺少有效引用"
        else:
            for citation in citations:
                if not isinstance(citation, dict):
                    reason = "引用格式无效"
                    break
                identifier = citation.get("evidence_id")
                record = opened.get(identifier) if isinstance(identifier, str) else None
                quote = citation.get("quote")
                if record is None:
                    reason = "引用了本次未打开的证据"
                    break
                if not isinstance(quote, str) or not 8 <= len(quote) <= 500 or normalized(quote) not in normalized(record["content"]):
                    reason = "支持摘录无法对齐已打开原文"
                    break
        #1.大模型模式（llm）：大模型根据检索到的正文和图表总结出的一条中文结论
        if len(claim["text"]) > 1800:
            reason = "主张超过长度上限"
        referenced = set(id_pattern.findall(claim["text"]))
        bound = {c.get("evidence_id") for c in citations if isinstance(c, dict) and isinstance(c.get("evidence_id"), str)} if isinstance(citations, list) else set()
        bound.update(identifier.split(":")[0] for identifier in list(bound))
        if referenced - bound or re.search(r"(?:path|entity|role):[a-f0-9]+", claim["text"]):
            reason = "主张正文包含未经程序绑定的来源编号"
        if reason:
            rejected.append({"claim_index": index, "reason": reason})
        else:
            text = display_sources(claim["text"].strip())
            raw_aids = claim.get("asset_ids") if isinstance(claim.get("asset_ids"), list) else []
            valid_aids = []
            for aid in raw_aids[:3]:
                if isinstance(aid, str) and aid in opened_assets:
                    if aid not in valid_aids:
                        valid_aids.append(aid)
                #统计“大模型瞎编或未打开过、被审计踢掉的图表引用数量”
                elif aid:
                    dropped_assets += 1
            # If the claim cites evidence directly linked to opened figures and no asset_ids were explicitly picked, attach up to 2.
            #即使大模型写结论时忘了标图号，只要它引用的正文段落本来就关联着原图，系统也会自动帮这条结论补挂最多 2 张图。
            if not valid_aids and opened_assets:
                for c in citations:
                    rec = opened.get(c["evidence_id"], {})
                    for aid in rec.get("asset_ids", []):
                        if aid in opened_assets and aid not in valid_aids:
                            valid_aids.append(aid)
                        if len(valid_aids) >= 2:
                            break
                    if len(valid_aids) >= 2:
                        break
            valid.append({
                "text": text,
                "citations": [{"evidence_id": c["evidence_id"], "quote": c["quote"]} for c in citations],
                "asset_ids": valid_aids,
            })

    comparison_table = _audit_comparison_table(draft.get("comparison_table"), opened)
    raw_boundary = draft.get("boundary", [])
    #对大模型输出的 boundary（证据边界/警告提示）做格式容错和长度兜底，防止模型不按约定格式输出把程序弄崩：
    if isinstance(raw_boundary, str):
        raw_boundary = [raw_boundary]
    boundary = [str(value)[:900] for value in raw_boundary[:8]] if isinstance(raw_boundary, list) else []
    #boundary 里放的不是原文，而是大模型自己写的“证据缺口、条件冲突或待验证说明”
    checked_boundary = []
    for text in boundary:
        referenced = set(id_pattern.findall(text))
        if referenced - (set(opened) | set(source_labels)) or re.search(r"(?:path|entity|role):[a-f0-9]+", text):
            checked_boundary.append("一条边界说明含有未打开的来源编号，已移除。")
            continue
        checked_boundary.append(display_sources(text))
    boundary = checked_boundary
    status = draft.get("status", "partial")
    if status not in {"supported", "partial", "insufficient", "evidence_only"}:
        status = "partial"
    if rejected:
        boundary.append(f"{len(rejected)} 条主张因引用或摘录未通过来源校验而被移除。")
        if status == "supported":
            status = "partial"
    if dropped_assets:
        boundary.append(f"{dropped_assets} 个未在本次工作区打开的图像引用已被审计移除。")
    if not valid:
        status = "insufficient"
        boundary.append("没有可通过来源校验的回答主张。")
    return {
        "status": status, "claims": valid, "comparison_table": comparison_table,
        "boundary": list(dict.fromkeys(boundary)),
        "citation_audit": {
            "passed": not rejected, "rejected_claims": rejected,
            "cited_evidence_count": len({c["evidence_id"] for claim in valid for c in claim["citations"]}),
            "cited_asset_count": len({aid for claim in valid for aid in claim.get("asset_ids", [])}),
            "checks": ["opened_evidence_id", "source_quote_alignment", "opened_asset_id"],
            "semantic_entailment_checked": False,
        },
    }
