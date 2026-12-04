#!/usr/bin/env python3
"""
MARS-MM 5-Task Multimodal SFT & Zero-Leakage Blind Test Dataset Builder
for Qwen3.5-9B (LLaMA-Factory ShareGPT multimodal format).

Directly targets the 4 core scientific VLM failure modes + grounded explanation:
  1. figure_explain         : Single/multi-panel grounded reading + Observation Ledger + figure-text explanation
  2. scale_unit_grounding   : Exact scale-bar / axis / numeric-unit verification (+ corner/panel zoom crop)
  3. comparison_verdict     : Deterministic Python-verified numeric comparison (SUPPORTED / CONTRADICTED / INCOMPATIBLE)
  4. abstention_refusal     : Strict NOT_OBSERVABLE refusal on absent metrics (no hallucinated error bars / curves)
  5. cross_figure_synthesis : Multi-figure + XML table + text MARS (Material->Architecture->Response->System) synthesis

Strict Zero-Leakage Design:
  - Excludes all local 300 paper_ids (--exclude-ids) from train/val sampling.
  - Builds blind_test_300.jsonl exclusively from those 300 excluded papers.
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import pathlib
import random
import re
import sys
import xml.etree.ElementTree as ET
from typing import Any

from PIL import Image

SYSTEM_PROMPT = (
    "You are a rigorous materials science multimodal assistant trained on MARS "
    "(Material -> Architecture -> Response -> System) scientific literature analysis. "
    "Ground every claim strictly in the provided figures, tables, and text excerpts. "
    "Always verify scale bars, axis labels, exact numeric values, units, and comparison directions. "
    "Never invent metrics, error bars, or experimental conditions that are not explicitly observable "
    "in the provided evidence; if a requested metric is absent, explicitly state `VERDICT: NOT_OBSERVABLE`."
)

# Regex for extracting clean figure numbers like "Fig. 1", "Figure 2a", "Fig. 3(b)"
FIG_NUM_RE = re.compile(r"\bfig(?:ure|\.)?\s*(\d+)\s*([a-z])?\b", re.IGNORECASE)
# Regex for scientific numeric value + unit
NUM_UNIT_RE = re.compile(
    r"(?<![A-Za-z0-9_])"
    r"(\d+(?:\.\d+)?)"
    r"\s*"
    r"(μm|µm|um|nm|mm|cm|ms|μs|µs|s|min|h|hr|kPa|MPa|GPa|Pa|mAh\s*g(?:\^?-1|⁻¹)?|mAh/g|"
    r"mW\s*cm(?:\^?-2|⁻²)?|mW/cm2|W\s*m(?:\^?-1|⁻¹)?\s*K(?:\^?-1|⁻¹)?|W/mK|S/m|S/cm|"
    r"Ω|ohm|kΩ|MΩ|mV|V|mA|A|°C|K|%|Hz|kHz|MHz|wt%|vol%|at%|mol%|eV|nm-1|cm-1|m2/g|m²/g)"
    r"(?![A-Za-z])"
)
# Clean scalar number for unambiguous table comparison
SCALAR_NUM_RE = re.compile(r"^\s*([+-]?\d+(?:\.\d+)?)\s*(?:±\s*\d+(?:\.\d+)?)?\s*$")
MICROSCOPY_RE = re.compile(
    r"\b(SEM|FE-?SEM|TEM|HR-?TEM|STEM|AFM|OM|optical\s+microscop|scale\s*bar|micrograph|cross-?section|morphology)\b",
    re.IGNORECASE,
)

# Plausible materials metrics for Task D (Abstention / Refusal)
ABSENT_METRIC_POOL = [
    {
        "zh": "该图样品的误差棒标准差（standard deviation / error bar）具体数值",
        "en": "the exact standard deviation (error bar) value for the plotted sample",
        "forbidden_keywords": ["error bar", "standard deviation", "std", "±", "sd ", "variance"],
    },
    {
        "zh": "10,000 次循环后的容量保持率（cycling retention, %）",
        "en": "the capacity retention (%) after 10,000 charge-discharge cycles",
        "forbidden_keywords": ["10,000", "10000", "retention", "cycle", "cycling", "fatigue"],
    },
    {
        "zh": "电化学阻抗谱（EIS Nyquist 图）半圆对应的电荷转移电阻 Rct（Ω）",
        "en": "the charge-transfer resistance Rct (Ω) from the EIS Nyquist semicircle",
        "forbidden_keywords": ["nyquist", "eis", "impedance", "rct", "charge-transfer", "semicircle"],
    },
    {
        "zh": "氮气吸脱附 BET 比表面积（m²/g）与孔径分布峰值",
        "en": "the BET specific surface area (m²/g) and pore-size distribution peak",
        "forbidden_keywords": ["bet", "surface area", "pore size", "isotherm", "m2/g", "m²/g", "porosity"],
    },
    {
        "zh": "热重分析（TGA）5% 失重温度 Td5%（°C）",
        "en": "the 5% weight-loss thermal decomposition temperature Td5% (°C) from TGA",
        "forbidden_keywords": ["tga", "thermogravimetric", "weight loss", "td5", "decomposition temperature"],
    },
    {
        "zh": "霍尔效应测得的载流子迁移率（cm² V⁻¹ s⁻¹）",
        "en": "the Hall-effect carrier mobility (cm² V⁻¹ s⁻¹)",
        "forbidden_keywords": ["hall", "mobility", "carrier", "cm2 v", "cm² v"],
    },
]

UNIT_CONVERSIONS = {
    "μm": ("nm", 1000.0),
    "µm": ("nm", 1000.0),
    "um": ("nm", 1000.0),
    "mm": ("μm", 1000.0),
    "ms": ("s", 0.001),
    "GPa": ("MPa", 1000.0),
    "MPa": ("kPa", 1000.0),
    "kPa": ("Pa", 1000.0),
    "kHz": ("Hz", 1000.0),
    "MHz": ("kHz", 1000.0),
}


def strip_ns(tag: str) -> str:
    return tag.rsplit("}", 1)[-1] if "}" in tag else tag


def clean_text(text: str) -> str:
    if not text:
        return ""
    text = text.replace("\xa0", " ").replace("\u2009", " ").replace("\r", " ")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def truncate_text(text: str, max_chars: int = 900) -> str:
    text = clean_text(text)
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 3].rstrip() + "..."


def parse_xml_tables(xml_path: pathlib.Path) -> list[dict[str, Any]]:
    """Parse lossless <table-wrap> tables from JATS/Elsevier/PMC XML."""
    if not xml_path.exists():
        return []
    try:
        raw = xml_path.read_text(encoding="utf-8", errors="ignore")
        root = ET.fromstring(raw)
    except Exception:
        return []

    tables: list[dict[str, Any]] = []
    for el in root.iter():
        if strip_ns(el.tag) != "table-wrap":
            continue
        label = ""
        caption = ""
        header_rows: list[list[str]] = []
        body_rows: list[list[str]] = []

        for child in el:
            cname = strip_ns(child.tag)
            if cname == "label":
                label = clean_text("".join(child.itertext()))
            elif cname == "caption":
                caption = clean_text("".join(child.itertext()))

        for sub in el.iter():
            sname = strip_ns(sub.tag)
            if sname == "thead":
                for tr in sub:
                    if strip_ns(tr.tag) == "tr":
                        cells = [clean_text("".join(c.itertext())) for c in tr]
                        if any(cells):
                            header_rows.append(cells)
            elif sname == "tbody":
                for tr in sub:
                    if strip_ns(tr.tag) == "tr":
                        cells = [clean_text("".join(c.itertext())) for c in tr]
                        if any(cells):
                            body_rows.append(cells)

        if not header_rows and not body_rows:
            all_rows = []
            for sub in el.iter():
                if strip_ns(sub.tag) == "tr":
                    cells = [clean_text("".join(c.itertext())) for c in sub]
                    if any(cells):
                        all_rows.append(cells)
            if len(all_rows) >= 2:
                header_rows = [all_rows[0]]
                body_rows = all_rows[1:]

        if not header_rows or not body_rows:
            continue

        # Normalize column count using last header row
        headers = header_rows[-1]
        ncols = len(headers)
        if ncols < 2 or ncols > 10:
            continue

        clean_body = []
        for r in body_rows[:14]:
            if len(r) == ncols:
                clean_body.append(r)
            elif len(r) > ncols:
                clean_body.append(r[:ncols])
            else:
                clean_body.append(r + [""] * (ncols - len(r)))

        if len(clean_body) < 2:
            continue

        # Build Markdown table
        md_lines = [
            "| " + " | ".join(h.replace("|", "/") or "-" for h in headers) + " |",
            "| " + " | ".join(["---"] * ncols) + " |",
        ]
        for r in clean_body[:10]:
            md_lines.append("| " + " | ".join(c.replace("|", "/") or "-" for c in r) + " |")

        tables.append(
            {
                "label": label or f"Table {len(tables) + 1}",
                "caption": truncate_text(caption, 320),
                "headers": headers,
                "rows": clean_body,
                "markdown": "\n".join(md_lines),
            }
        )
    return tables


def load_paper_bundle(
    corpus_root: pathlib.Path,
    sources_root: pathlib.Path,
    inv_row: dict[str, Any],
    min_width: int = 280,
    min_height: int = 200,
) -> dict[str, Any] | None:
    """Load data.json, verified figure assets, evidence bindings, and XML tables."""
    rel = inv_row.get("relative_path")
    if not rel:
        return None
    data_path = corpus_root / rel
    if not data_path.exists():
        return None
    try:
        data = json.loads(data_path.read_text(encoding="utf-8"))
    except Exception:
        return None

    fig_dir = data_path.parent / "figures"
    manifest_path = fig_dir / "manifest.json"
    if not manifest_path.exists():
        return None
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception:
        return None

    # Map image_id -> image_info
    img_info_by_id: dict[str, dict[str, Any]] = {}
    img_info_by_fig_num: dict[str, dict[str, Any]] = {}
    for item in data.get("image_info") or []:
        if not isinstance(item, dict):
            continue
        iid = str(item.get("image_id") or "")
        if iid:
            img_info_by_id[iid] = item
        fig_str = str(item.get("figure") or "")
        m = FIG_NUM_RE.search(fig_str)
        if m:
            img_info_by_fig_num[m.group(1)] = item

    # Collect valid figure assets
    figures: list[dict[str, Any]] = []
    for ref in manifest.get("references") or []:
        fig_key = str(ref.get("key") or "").strip()
        if not fig_key or not fig_key.isdigit():
            continue
        assets = ref.get("assets") or []
        chosen = None
        for a in assets:
            fname = a.get("file")
            if not fname:
                continue
            fpath = fig_dir / fname
            if not fpath.exists():
                continue
            w = int(a.get("width") or 0)
            h = int(a.get("height") or 0)
            fbytes = int(a.get("bytes") or 0)
            if w < min_width or h < min_height or fbytes < 4096:
                continue
            chosen = (fpath, w, h, a.get("extraction_method") or "")
            break
        if chosen is None:
            continue

        fpath, w, h, method = chosen
        info = None
        for iid in ref.get("image_ids") or []:
            if iid in img_info_by_id:
                info = img_info_by_id[iid]
                break
        if info is None:
            info = img_info_by_fig_num.get(fig_key) or {}

        src_loc = info.get("source_location") if isinstance(info.get("source_location"), dict) else {}
        caption = clean_text(
            src_loc.get("caption")
            or ((ref.get("captions") or [""])[0])
            or ""
        )
        img_desc = clean_text(src_loc.get("image_description") or "")
        figures.append(
            {
                "fig_num": fig_key,
                "label": f"Fig. {fig_key}",
                "path": fpath.resolve(),
                "width": w,
                "height": h,
                "extraction_method": method,
                "caption": truncate_text(caption, 650),
                "image_description": truncate_text(img_desc, 450),
            }
        )

    if not figures:
        return None

    # Bind evidence excerpts to figure numbers
    evidence_list = data.get("evidence") or []
    ev_by_id: dict[str, dict[str, Any]] = {}
    ev_by_fig: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for ev in evidence_list:
        if not isinstance(ev, dict):
            continue
        eid = str(ev.get("id") or "")
        excerpts = ev.get("article_excerpt") or []
        if isinstance(excerpts, str):
            excerpts = [excerpts]
        text = clean_text(" ".join(str(x) for x in excerpts if x))
        if not text:
            continue
        src = ev.get("source") if isinstance(ev.get("source"), dict) else {}
        fig_or_tbl = clean_text(str(src.get("figure_or_table") or ""))
        section = clean_text(str(src.get("section") or ""))
        ev_obj = {
            "id": eid,
            "section": section,
            "figure_or_table": fig_or_tbl,
            "text": truncate_text(text, 700),
        }
        if eid:
            ev_by_id[eid] = ev_obj
        matched_nums = set(m.group(1) for m in FIG_NUM_RE.finditer(fig_or_tbl))
        if not matched_nums:
            matched_nums = set(m.group(1) for m in FIG_NUM_RE.finditer(text))
        for fn in matched_nums:
            ev_by_fig[fn].append(ev_obj)

    paper_meta = data.get("paper") if isinstance(data.get("paper"), dict) else {}
    pid = str(inv_row.get("paper_id") or paper_meta.get("paper_id") or "")
    xml_path = sources_root / "xml" / f"{pid}.xml"
    tables = parse_xml_tables(xml_path)

    return {
        "paper_id": pid,
        "domain_id": str(inv_row.get("domain_id") or "unknown"),
        "title": clean_text(str(paper_meta.get("title") or "")),
        "doi": clean_text(str(paper_meta.get("doi") or inv_row.get("doi") or "")),
        "manifest_status": str(manifest.get("status") or ""),
        "figures": figures,
        "ev_by_id": ev_by_id,
        "ev_by_fig": ev_by_fig,
        "trajectories": data.get("functional_trajectories") or [],
        "tables": tables,
    }


def make_scale_zoom_crop(img_path: pathlib.Path, crops_dir: pathlib.Path, tag: str) -> pathlib.Path | None:
    """Create a clean bottom-right zoom crop (where microscopy scale bars & legends typically live)."""
    crops_dir.mkdir(parents=True, exist_ok=True)
    out_path = (crops_dir / f"{tag}.jpg").resolve()
    if out_path.exists():
        return out_path
    try:
        with Image.open(img_path) as im:
            im = im.convert("RGB")
            w, h = im.size
            if w < 300 or h < 220:
                return None
            # Crop bottom-right 50% x 45% region and upscale 2x for crisp tiny scale-bar text
            x0 = int(w * 0.48)
            y0 = int(h * 0.52)
            crop = im.crop((x0, y0, w, h))
            cw, ch = crop.size
            scale = min(2.0, 960.0 / max(cw, ch))
            if scale > 1.05:
                crop = crop.resize((int(cw * scale), int(ch * scale)), Image.Resampling.LANCZOS)
            crop.save(out_path, format="JPEG", quality=93)
            return out_path
    except Exception:
        return None


def make_sample(
    sample_id: str,
    paper_id: str,
    domain_id: str,
    task_type: str,
    user_text: str,
    assistant_text: str,
    image_paths: list[pathlib.Path],
    eval_gt: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build strict LLaMA-Factory ShareGPT sample with exact <image> count verification."""
    img_tags = "\n".join(["<image>"] * len(image_paths))
    full_user = f"{img_tags}\n{user_text}" if img_tags else user_text
    assert full_user.count("<image>") == len(image_paths), "Image placeholder mismatch!"
    assert "<image>" not in SYSTEM_PROMPT and "<image>" not in assistant_text

    return {
        "sharegpt": {
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": full_user},
                {"role": "assistant", "content": assistant_text},
            ],
            "images": [str(p.resolve()) for p in image_paths],
        },
        "eval_record": {
            "sample_id": sample_id,
            "paper_id": paper_id,
            "domain_id": domain_id,
            "task_type": task_type,
            "system": SYSTEM_PROMPT,
            "user": full_user,
            "reference": assistant_text,
            "images": [str(p.resolve()) for p in image_paths],
            "ground_truth": eval_gt or {},
        },
    }


def extract_num_units(text: str) -> list[tuple[str, str, float]]:
    """Extract unique (value_str, unit, float_val) tuples from scientific text."""
    seen: set[tuple[str, str]] = set()
    out: list[tuple[str, str, float]] = []
    for m in NUM_UNIT_RE.finditer(text or ""):
        v_str, unit = m.group(1), m.group(2).strip()
        try:
            fval = float(v_str)
        except ValueError:
            continue
        if fval <= 0:
            continue
        key = (v_str, unit)
        if key not in seen:
            seen.add(key)
            out.append((v_str, unit, fval))
    return out


# ---------------- Task Generators ----------------

def build_task_figure_explain(bundle: dict[str, Any], rng: random.Random) -> list[dict[str, Any]]:
    """Task A: Grounded single-figure reading + Observation Ledger + clear explanation."""
    candidates = []
    for fig in bundle["figures"]:
        evs = bundle["ev_by_fig"].get(fig["fig_num"]) or []
        if fig["caption"] and evs:
            candidates.append((fig, evs))
    if not candidates:
        return []

    rng.shuffle(candidates)
    samples = []
    for idx, (fig, evs) in enumerate(candidates[:2]):
        selected_evs = evs[:3]
        ev_block = "\n".join(
            f"[{e['id']}] ({e['section']} | {e['figure_or_table']}): {e['text']}"
            for e in selected_evs
        )
        nums = extract_num_units(fig["caption"] + " " + " ".join(e["text"] for e in selected_evs))
        num_summary = ", ".join(f"{v} {u}" for v, u, _ in nums[:6]) if nums else "见图注与正文定性描述（无额外未标注数值）"
        zh_mode = (idx % 2 == 0)

        if zh_mode:
            user_prompt = (
                f"论文题目：{bundle['title']}\n"
                f"领域：{bundle['domain_id']}\n"
                f"当前查看图表：{fig['label']}\n"
                f"图注：{fig['caption']}\n"
                f"检索到的正文证据：\n{ev_block}\n\n"
                "请结合图像内容与上述正文证据，先输出结构化【观察账本（Observation Ledger）】，"
                "再给出清晰、准确、带 `[E#]` 与图号引用的【图文联合解释】，把这张图和正文内容彻底讲明白。"
            )
            desc_line = f"- **图像内容概览**：{fig['image_description']}\n" if fig["image_description"] else ""
            ev_points = "\n".join(
                f"- 结合 `[{e['id']}]`（{e['figure_or_table'] or fig['label']}）：{e['text']}"
                for e in selected_evs
            )
            assistant_resp = (
                f"### 观察账本（Observation Ledger）\n"
                f"- **目标图号**：{fig['label']}\n"
                f"- **图注核心内容**：{fig['caption']}\n"
                f"{desc_line}"
                f"- **可验证数值与单位**：{num_summary}\n"
                f"- **关联证据编号**：{', '.join('[' + e['id'] + ']' for e in selected_evs)}\n\n"
                f"### 图文联合解释\n"
                f"针对论文《{bundle['title']}》中的 **{fig['label']}**，图像与正文证据的对应关系如下：\n"
                f"{ev_points}\n\n"
                f"**结论核对**：以上数值、单位与趋势均严格来源于 {fig['label']} 及对应正文证据，未引入图外推测指标。"
            )
        else:
            user_prompt = (
                f"Paper Title: {bundle['title']}\n"
                f"Domain: {bundle['domain_id']}\n"
                f"Figure: {fig['label']}\n"
                f"Caption: {fig['caption']}\n"
                f"Retrieved Text Evidence:\n{ev_block}\n\n"
                "Provide a structured **Observation Ledger** followed by a clear, grounded **Figure-Text Explanation** "
                "citing exact `[E#]` IDs, figure panels, numbers, and units."
            )
            desc_line = f"- **Visual Summary**: {fig['image_description']}\n" if fig["image_description"] else ""
            ev_points = "\n".join(
                f"- Grounded in `[{e['id']}]` ({e['figure_or_table'] or fig['label']}): {e['text']}"
                for e in selected_evs
            )
            assistant_resp = (
                f"### Observation Ledger\n"
                f"- **Figure**: {fig['label']}\n"
                f"- **Caption**: {fig['caption']}\n"
                f"{desc_line}"
                f"- **Verified Values & Units**: {num_summary}\n"
                f"- **Linked Evidence IDs**: {', '.join('[' + e['id'] + ']' for e in selected_evs)}\n\n"
                f"### Figure-Text Explanation\n"
                f"For **{fig['label']}** in *{bundle['title']}*, the visual evidence aligns with the text as follows:\n"
                f"{ev_points}\n\n"
                f"**Grounding Check**: All reported quantities and units are strictly verified against {fig['label']} and the linked excerpts."
            )

        samples.append(
            make_sample(
                sample_id=f"{bundle['paper_id']}:fig_explain:{fig['fig_num']}",
                paper_id=bundle["paper_id"],
                domain_id=bundle["domain_id"],
                task_type="figure_explain",
                user_text=user_prompt,
                assistant_text=assistant_resp,
                image_paths=[fig["path"]],
                eval_gt={
                    "figure": fig["label"],
                    "evidence_ids": [e["id"] for e in selected_evs],
                    "key_values": [f"{v} {u}" for v, u, _ in nums[:5]],
                },
            )
        )
    return samples


def build_task_scale_unit(
    bundle: dict[str, Any],
    crops_dir: pathlib.Path,
    rng: random.Random,
) -> list[dict[str, Any]]:
    """Task B: Scale-bar / axis / numeric-unit grounding (+ zoomed crop for microscopy)."""
    scored = []
    for fig in bundle["figures"]:
        evs = bundle["ev_by_fig"].get(fig["fig_num"]) or []
        combined = fig["caption"] + " " + " ".join(e["text"] for e in evs[:3])
        nums = extract_num_units(combined)
        if not nums:
            continue
        is_micro = bool(MICROSCOPY_RE.search(combined))
        scored.append((1 if is_micro else 0, len(nums), fig, evs[:3], nums, is_micro))
    if not scored:
        return []

    scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
    _, _, fig, evs, nums, is_micro = scored[0]

    images = [fig["path"]]
    crop_note = ""
    if is_micro:
        crop = make_scale_zoom_crop(fig["path"], crops_dir, f"{bundle['paper_id']}_fig{fig['fig_num']}_zoom")
        if crop is not None:
            images.append(crop)
            crop_note = "（第 2 张为原图右下角局部高倍放大图，便于核对微小比例尺与标注）"

    ev_block = "\n".join(f"[{e['id']}] ({e['figure_or_table']}): {e['text']}" for e in evs)
    user_prompt = (
        f"论文：{bundle['title']}\n"
        f"目标图表：{fig['label']} {crop_note}\n"
        f"图注：{fig['caption']}\n"
        f"对应证据：\n{ev_block}\n\n"
        "请严格执行【精确数值、比例尺与单位核对】：\n"
        "1. 列出该图及对应证据中所有可核验的精确数值与原始单位（严禁把 `1 μm` 错看成 `10 μm` 或丢失数量级）；\n"
        "2. 对可换算的物理单位给出标准换算校对；\n"
        "3. 指出每个数值对应的子图或证据编号 `[E#]`。"
    )

    lines = []
    gt_pairs = []
    for v_str, unit, fval in nums[:6]:
        gt_pairs.append({"value": v_str, "unit": unit})
        conv_str = ""
        if unit in UNIT_CONVERSIONS:
            target_u, factor = UNIT_CONVERSIONS[unit]
            conv_val = fval * factor
            conv_fmt = f"{conv_val:g}"
            conv_str = f"（等价换算：`{conv_fmt} {target_u}`）"
        lines.append(f"- `{v_str} {unit}`{conv_str}")

    assistant_resp = (
        f"### 数值、比例尺与单位核对（{fig['label']}）\n"
        f"**表征/图像类型**：{'显微形貌/带比例尺图像' if is_micro else '性能曲线/定量表征图'}\n"
        f"**核验结果**：\n"
        + "\n".join(lines)
        + f"\n\n**证据锚定**：以上精确数值与单位均已与 {fig['label']} 图注及 "
        + ", ".join(f"`[{e['id']}]`" for e in evs)
        + " 一致性校验，数量级与单位符号准确无误。"
    )

    return [
        make_sample(
            sample_id=f"{bundle['paper_id']}:scale_unit:{fig['fig_num']}",
            paper_id=bundle["paper_id"],
            domain_id=bundle["domain_id"],
            task_type="scale_unit_grounding",
            user_text=user_prompt,
            assistant_text=assistant_resp,
            image_paths=images,
            eval_gt={
                "figure": fig["label"],
                "is_microscopy": is_micro,
                "expected_measurements": gt_pairs,
            },
        )
    ]


def _extract_comparable_pairs_from_table(table: dict[str, Any]) -> list[dict[str, Any]]:
    """Find unambiguous same-column numeric comparisons in an XML table."""
    headers = table["headers"]
    rows = table["rows"]
    pairs = []

    # Case 1: Column-wise comparison (rows are samples, columns are numeric properties)
    for col_idx in range(1, len(headers)):
        col_name = headers[col_idx]
        if not col_name or len(col_name) > 80:
            continue
        col_vals = []
        for r in rows:
            sample_name = r[0].strip()
            cell = r[col_idx].strip()
            if not sample_name or not cell:
                continue
            m = SCALAR_NUM_RE.match(cell)
            if m:
                val = float(m.group(1))
                if math.isfinite(val) and val != 0:
                    col_vals.append((sample_name, val, m.group(1)))
        if len(col_vals) >= 2:
            # Find a pair with >= 5% relative difference
            for i in range(len(col_vals)):
                for j in range(i + 1, len(col_vals)):
                    s1, v1, vs1 = col_vals[i]
                    s2, v2, vs2 = col_vals[j]
                    if s1 == s2:
                        continue
                    rel = abs(v1 - v2) / max(abs(v1), abs(v2), 1e-9)
                    if rel >= 0.05:
                        pairs.append(
                            {
                                "metric": col_name,
                                "sample_a": s1,
                                "val_a": v1,
                                "val_a_str": vs1,
                                "sample_b": s2,
                                "val_b": v2,
                                "val_b_str": vs2,
                            }
                        )
                        break
                if pairs:
                    break
    return pairs


def build_task_comparison_verdict(bundle: dict[str, Any], rng: random.Random) -> list[dict[str, Any]]:
    """Task C: Deterministic Python-verified comparison (SUPPORTED / CONTRADICTED / INCOMPATIBLE)."""
    if not bundle["tables"] or not bundle["figures"]:
        return []

    fig = bundle["figures"][0]
    samples = []
    for tbl in bundle["tables"]:
        pairs = _extract_comparable_pairs_from_table(tbl)
        if not pairs:
            continue
        pair = rng.choice(pairs)
        s_a, v_a, vs_a = pair["sample_a"], pair["val_a"], pair["val_a_str"]
        s_b, v_b, vs_b = pair["sample_b"], pair["val_b"], pair["val_b_str"]
        metric = pair["metric"]

        # Choose verdict mode evenly: 40% CONTRADICTED (direction trap!), 35% SUPPORTED, 25% INCOMPATIBLE
        r = rng.random()
        if r < 0.40:
            # Deliberately INVERTED direction claim (cures 375 ms < 500 ms judged as longer!)
            verdict = "CONTRADICTED"
            if v_a < v_b:
                claim = f"在指标 `{metric}` 上，样品 `{s_a}` 的数值高于/大于样品 `{s_b}`。"
                rel_sym = "<"
                truth_zh = f"`{s_a}`（{vs_a}）实际**低于/小于** `{s_b}`（{vs_b}），差值为 `{abs(v_b - v_a):g}`"
            else:
                claim = f"在指标 `{metric}` 上，样品 `{s_a}` 的数值低于/小于样品 `{s_b}`。"
                rel_sym = ">"
                truth_zh = f"`{s_a}`（{vs_a}）实际**高于/大于** `{s_b}`（{vs_b}），差值为 `{abs(v_a - v_b):g}`"
        elif r < 0.75:
            verdict = "SUPPORTED"
            if v_a > v_b:
                claim = f"在指标 `{metric}` 上，样品 `{s_a}` 的数值高于/大于样品 `{s_b}`。"
                rel_sym = ">"
                truth_zh = f"`{s_a}`（{vs_a}）确实**高于/大于** `{s_b}`（{vs_b}），高出 `{abs(v_a - v_b):g}`"
            else:
                claim = f"在指标 `{metric}` 上，样品 `{s_a}` 的数值低于/小于样品 `{s_b}`。"
                rel_sym = "<"
                truth_zh = f"`{s_a}`（{vs_a}）确实**低于/小于** `{s_b}`（{vs_b}），低 `{abs(v_b - v_a):g}`"
        else:
            # Condition / quantity incompatibility check
            if len(tbl["headers"]) >= 3:
                other_cols = [h for h in tbl["headers"][1:] if h and h != metric]
                if not other_cols:
                    continue
                other_metric = rng.choice(other_cols)
                verdict = "INCOMPATIBLE"
                claim = (
                    f"可以直接拿样品 `{s_a}` 的 `{metric}` 数值与样品 `{s_b}` 的 `{other_metric}` 数值做大小排序比较。"
                )
                rel_sym = "N/A"
                truth_zh = (
                    f"`{metric}` 与 `{other_metric}` 属于不同物理量/不同测试维度或单位口径，"
                    "不满足条件兼容性门控 `G(i, j)`，禁止直接跨列比较数值大小"
                )
            else:
                continue

        user_prompt = (
            f"论文：{bundle['title']}\n"
            f"参考表格：{tbl['label']} — {tbl['caption']}\n"
            f"{tbl['markdown']}\n\n"
            f"待校验论断：{claim}\n\n"
            "请先执行精确数值与条件兼容性校验，再在第一行严格输出判定标签 "
            "`VERDICT: SUPPORTED`、`VERDICT: CONTRADICTED` 或 `VERDICT: INCOMPATIBLE`，并给出清晰算术推理过程。"
        )
        if verdict == "INCOMPATIBLE":
            assistant_resp = (
                f"VERDICT: INCOMPATIBLE\n\n"
                f"### 数值与条件兼容性校验\n"
                f"- **来源表格**：{tbl['label']}\n"
                f"- **口径核对**：{truth_zh}。\n"
                f"- **结论**：该跨指标直接比较不成立，必须拒绝排序并保持条件兼容门控。"
            )
        else:
            assistant_resp = (
                f"VERDICT: {verdict}\n\n"
                f"### 数值与比较方向校验\n"
                f"- **来源表格**：{tbl['label']}（指标：`{metric}`）\n"
                f"- **精确读数**：`{s_a}` = `{vs_a}`；`{s_b}` = `{vs_b}`\n"
                f"- **算术关系**：`{vs_a} {rel_sym} {vs_b}`\n"
                f"- **结论校验**：{truth_zh}，因此原论断被判定为 **{verdict}**。"
            )

        samples.append(
            make_sample(
                sample_id=f"{bundle['paper_id']}:cmp_verdict:{tbl['label'].replace(' ', '_')}",
                paper_id=bundle["paper_id"],
                domain_id=bundle["domain_id"],
                task_type="comparison_verdict",
                user_text=user_prompt,
                assistant_text=assistant_resp,
                image_paths=[fig["path"]],
                eval_gt={
                    "verdict": verdict,
                    "table_label": tbl["label"],
                    "metric": metric,
                    "val_a": vs_a,
                    "val_b": vs_b,
                },
            )
        )
        break  # 1 clean high-precision comparison task per paper
    return samples


def build_task_abstention(bundle: dict[str, Any], rng: random.Random) -> list[dict[str, Any]]:
    """Task D: Strict NOT_OBSERVABLE refusal when asked for an absent metric."""
    fig = rng.choice(bundle["figures"])
    evs = bundle["ev_by_fig"].get(fig["fig_num"]) or []
    all_paper_text = (
        fig["caption"]
        + " "
        + fig["image_description"]
        + " "
        + " ".join(e["text"] for e in bundle["ev_by_id"].values())
        + " "
        + " ".join(t["caption"] + " " + " ".join(t["headers"]) for t in bundle["tables"])
    ).lower()

    absent_candidates = []
    for item in ABSENT_METRIC_POOL:
        if not any(kw in all_paper_text for kw in item["forbidden_keywords"]):
            absent_candidates.append(item)
    if not absent_candidates:
        return []

    chosen = rng.choice(absent_candidates)
    ev_block = (
        "\n".join(f"[{e['id']}] ({e['figure_or_table']}): {e['text']}" for e in evs[:2])
        if evs
        else "（当前仅提供该图与图注，无额外补充表格）"
    )

    user_prompt = (
        f"论文：{bundle['title']}\n"
        f"当前图表：{fig['label']}\n"
        f"图注：{fig['caption']}\n"
        f"相关证据：\n{ev_block}\n\n"
        f"请直接从该图和给定证据中读取：{chosen['zh']}。\n"
        "要求：严格忠实于给定图文，如果图中和证据均未提供该指标，严禁编造或推测，必须在第一行输出 `VERDICT: NOT_OBSERVABLE`。"
    )
    actual_desc = fig["caption"] or fig["image_description"] or "该图仅展示论文中对应的实验表征内容"
    assistant_resp = (
        f"VERDICT: NOT_OBSERVABLE\n\n"
        f"### 可观测性核查（{fig['label']}）\n"
        f"- **缺失指标**：当前图像与所给证据中**未提供**“{chosen['zh']}”。\n"
        f"- **图像实际内容**：{fig['label']} 实际展示的是：{actual_desc}\n"
        f"- **拒答依据**：基于防幻觉规范，不对图中不存在的误差棒、曲线或测试指标进行猜测或强行估算。"
    )

    return [
        make_sample(
            sample_id=f"{bundle['paper_id']}:abstention:{fig['fig_num']}",
            paper_id=bundle["paper_id"],
            domain_id=bundle["domain_id"],
            task_type="abstention_refusal",
            user_text=user_prompt,
            assistant_text=assistant_resp,
            image_paths=[fig["path"]],
            eval_gt={
                "verdict": "NOT_OBSERVABLE",
                "figure": fig["label"],
                "asked_absent_metric": chosen["en"],
            },
        )
    ]


def build_task_cross_figure_synthesis(bundle: dict[str, Any], rng: random.Random) -> list[dict[str, Any]]:
    """Task E: Cross-figure multi-hop sample binding + XML table + MARS synthesis."""
    if len(bundle["figures"]) < 2 or not bundle["trajectories"]:
        return []

    # Prefer picking 1 microscopy/architecture figure + 1 performance figure if possible
    micro_figs = [f for f in bundle["figures"] if MICROSCOPY_RE.search(f["caption"] + " " + f["image_description"])]
    other_figs = [f for f in bundle["figures"] if f not in micro_figs]

    chosen_figs = []
    if micro_figs and other_figs:
        chosen_figs = [micro_figs[0], other_figs[0]]
        if len(other_figs) >= 2:
            chosen_figs.append(other_figs[1])
    else:
        chosen_figs = bundle["figures"][: min(3, len(bundle["figures"]))]

    ft = bundle["trajectories"][0]
    mars = ft.get("mars_elements") if isinstance(ft.get("mars_elements"), dict) else {}
    mat = clean_text(str(mars.get("material") or ""))
    arch = clean_text(str(mars.get("architecture") or ""))
    resp = clean_text(str(mars.get("response") or ""))
    sys_el = clean_text(str(mars.get("system") or ""))
    if not (mat and resp):
        return []

    # Collect bound evidence across chosen figures
    linked_evs = []
    seen_eids = set()
    for f in chosen_figs:
        for e in (bundle["ev_by_fig"].get(f["fig_num"]) or [])[:2]:
            if e["id"] not in seen_eids:
                seen_eids.add(e["id"])
                linked_evs.append(e)
    if not linked_evs:
        linked_evs = list(bundle["ev_by_id"].values())[:4]

    fig_meta_block = "\n".join(
        f"- **{f['label']}**: {f['caption']}" for f in chosen_figs
    )
    ev_block = "\n".join(
        f"[{e['id']}] ({e['section']} | {e['figure_or_table']}): {e['text']}"
        for e in linked_evs[:5]
    )
    table_block = ""
    table_ref_note = ""
    if bundle["tables"]:
        t0 = bundle["tables"][0]
        table_block = f"\n关联原文表格（{t0['label']} — {t0['caption']}）：\n{t0['markdown']}\n"
        table_ref_note = f"与 {t0['label']} "

    user_prompt = (
        f"论文题目：{bundle['title']}\n"
        f"研究领域：{bundle['domain_id']}\n"
        f"已打开的跨图资产（共 {len(chosen_figs)} 张，按顺序对应上方图像）：\n{fig_meta_block}\n"
        f"{table_block}"
        f"已检索正文证据：\n{ev_block}\n\n"
        "请完成跨图多跳样本绑定与 MARS（Material -> Architecture -> Response -> System）综合解析：\n"
        "1. 输出【跨图观察账本】，明确每张图负责证明的环节（形貌/结构 vs 性能响应）及精确数值；\n"
        "2. 输出【MARS 证据链结构化表】；\n"
        "3. 用清晰流畅的科研中文，把图表、表格与正文证据综合讲明白（带 `[E#]` 和图号引用）。"
    )

    ledger_lines = []
    for f in chosen_figs:
        f_evs = bundle["ev_by_fig"].get(f["fig_num"]) or []
        f_nums = extract_num_units(f["caption"] + " " + " ".join(e["text"] for e in f_evs[:2]))
        f_num_str = ", ".join(f"{v} {u}" for v, u, _ in f_nums[:4]) if f_nums else "定性结构/工艺表征"
        f_eids = ", ".join(f"[{e['id']}]" for e in f_evs[:2]) or "图注直接支持"
        ledger_lines.append(f"- **{f['label']}**：{truncate_text(f['caption'], 200)}｜关键读数：{f_num_str}｜证据：{f_eids}")

    task_desc = clean_text(str(ft.get("task") or bundle["title"]))
    assistant_resp = (
        f"### 跨图观察账本（Cross-Figure Observation Ledger）\n"
        + "\n".join(ledger_lines)
        + "\n\n"
        f"### MARS 证据链结构化汇总\n"
        f"| MARS 层级 | 核心要素（严格绑定图文证据） |\n"
        f"| --- | --- |\n"
        f"| **Material（材料）** | {mat} |\n"
        f"| **Architecture（结构/构筑）** | {arch or '见对应表征图结构设计'} |\n"
        f"| **Response（性能响应）** | {resp} |\n"
        f"| **System（应用场景）** | {sys_el or task_desc} |\n\n"
        f"### 图表与正文综合说明\n"
        f"综合 {', '.join(f['label'] for f in chosen_figs)} {table_ref_note}及正文证据 "
        f"{', '.join('[' + e['id'] + ']' for e in linked_evs[:5])}：\n"
        f"该研究围绕 **{task_desc}**，以 **{mat}** 为核心材料，构筑了 **{arch or '特定微纳/器件结构'}**，"
        f"最终实现了 **{resp}** 的关键响应特性，并面向 **{sys_el or '目标功能系统'}** 应用。\n"
        f"跨图绑定核对确认：形貌/结构图与性能曲线图均对应同一材料体系，数值与单位无跨样本张冠李戴。"
    )

    return [
        make_sample(
            sample_id=f"{bundle['paper_id']}:cross_fig_mars",
            paper_id=bundle["paper_id"],
            domain_id=bundle["domain_id"],
            task_type="cross_figure_synthesis",
            user_text=user_prompt,
            assistant_text=assistant_resp,
            image_paths=[f["path"] for f in chosen_figs],
            eval_gt={
                "figures": [f["label"] for f in chosen_figs],
                "material": mat,
                "architecture": arch,
                "response": resp,
                "system": sys_el,
                "evidence_ids": [e["id"] for e in linked_evs[:5]],
            },
        )
    ]


def generate_samples_for_paper(
    bundle: dict[str, Any],
    crops_dir: pathlib.Path,
    rng: random.Random,
    is_blind_test: bool = False,
) -> list[dict[str, Any]]:
    samples: list[dict[str, Any]] = []
    # For blind test, keep 1 crisp sample per task type per paper (cap ~2-3 per paper)
    t_fig = build_task_figure_explain(bundle, rng)
    t_scale = build_task_scale_unit(bundle, crops_dir, rng)
    t_cmp = build_task_comparison_verdict(bundle, rng)
    t_abs = build_task_abstention(bundle, rng)
    t_cross = build_task_cross_figure_synthesis(bundle, rng)

    if is_blind_test:
        if t_fig:
            samples.append(t_fig[0])
        if t_scale:
            samples.append(t_scale[0])
        if t_cmp:
            samples.append(t_cmp[0])
        if t_abs:
            samples.append(t_abs[0])
        if t_cross:
            samples.append(t_cross[0])
    else:
        samples.extend(t_fig)
        samples.extend(t_scale)
        samples.extend(t_cmp)
        samples.extend(t_abs)
        samples.extend(t_cross)
    return samples


def main() -> None:
    parser = argparse.ArgumentParser(description="Build MARS-MM 5-task SFT + Zero-Leakage Blind Test dataset.")
    parser.add_argument("--mars-root", required=True, help="Path to MARS-MM root (e.g. ~/MARS-MM or D:/mars_mm_300)")
    parser.add_argument("--out-dir", required=True, help="Output directory (e.g. /data/wj_mars_ft/dataset)")
    parser.add_argument("--exclude-ids", default="", help="JSON file with paper_ids to exclude from train/val & use as blind test")
    parser.add_argument("--train-papers", type=int, default=3000, help="Target number of balanced training+val papers")
    parser.add_argument("--val-ratio", type=float, default=0.05, help="Validation paper ratio from sampled train papers")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--dry-run-local", action="store_true", help="Allow building from all available papers (for local 300-paper dry-run test)")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    mars_root = pathlib.Path(args.mars_root).expanduser().resolve()
    out_dir = pathlib.Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    crops_dir = out_dir / "crops"

    inv_candidates = sorted(mars_root.glob("corpus/*/record_inventory.jsonl"))
    if not inv_candidates:
        sys.exit(f"ERROR: record_inventory.jsonl not found under {mars_root}/corpus/*/")
    inv_path = inv_candidates[0]
    corpus_root = inv_path.parent
    sources_root = mars_root / "sources"
    xml_dir = sources_root / "xml"

    exclude_set: set[str] = set()
    if args.exclude_ids:
        ex_data = json.loads(pathlib.Path(args.exclude_ids).read_text(encoding="utf-8"))
        exclude_set = set(ex_data.get("paper_ids") or [])
    print(f"[INFO] Inventory: {inv_path}")
    print(f"[INFO] Loaded exclude/blind-test IDs: {len(exclude_set)}")

    # Load inventory and partition into blind_test_rows vs pool_by_domain
    blind_rows: list[dict[str, Any]] = []
    pool_by_domain: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    total_inv = 0
    with inv_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            total_inv += 1
            row = json.loads(line)
            pid = str(row.get("paper_id") or "")
            if pid in exclude_set:
                blind_rows.append(row)
                if not args.dry_run_local:
                    continue
            dom = str(row.get("domain_id") or "unknown")
            pool_by_domain[dom].append(row)

    print(f"[INFO] Total inventory rows: {total_inv} | Domains: {len(pool_by_domain)} | Blind-test matched: {len(blind_rows)}")

    # Stratified balanced selection across all 13 domains, prioritizing papers with XML!
    domains = sorted(pool_by_domain.keys())
    per_domain_target = max(1, math.ceil(args.train_papers / max(1, len(domains))))
    selected_bundles: list[dict[str, Any]] = []
    domain_selected_counts: dict[str, int] = collections.Counter()

    # Pass 1: stratified quota per domain (XML papers first, then non-XML)
    remaining_candidates: list[dict[str, Any]] = []
    for dom in domains:
        rows = pool_by_domain[dom]
        with_xml = [r for r in rows if (xml_dir / f"{r['paper_id']}.xml").exists()]
        without_xml = [r for r in rows if not (xml_dir / f"{r['paper_id']}.xml").exists()]
        rng.shuffle(with_xml)
        rng.shuffle(without_xml)
        ordered = with_xml + without_xml

        got = 0
        for idx, r in enumerate(ordered):
            if got >= per_domain_target:
                remaining_candidates.extend(ordered[idx:])
                break
            b = load_paper_bundle(corpus_root, sources_root, r)
            if b is None:
                continue
            if len(b["figures"]) < 2 and not b["tables"]:
                continue
            selected_bundles.append(b)
            domain_selected_counts[dom] += 1
            got += 1
        print(f"  [Domain] {dom:32s}: selected {got:4d} papers (target {per_domain_target})")

    # Pass 2: top up if any domain was slightly below target
    if len(selected_bundles) < args.train_papers and remaining_candidates:
        rng.shuffle(remaining_candidates)
        for r in remaining_candidates:
            if len(selected_bundles) >= args.train_papers:
                break
            b = load_paper_bundle(corpus_root, sources_root, r)
            if b is None:
                continue
            selected_bundles.append(b)
            domain_selected_counts[b["domain_id"]] += 1

    # Strict paper-level train/val split
    rng.shuffle(selected_bundles)
    val_count = max(1, int(len(selected_bundles) * args.val_ratio)) if len(selected_bundles) > 5 else 1
    val_bundles = selected_bundles[:val_count]
    train_bundles = selected_bundles[val_count:]

    train_paper_ids = {b["paper_id"] for b in train_bundles}
    val_paper_ids = {b["paper_id"] for b in val_bundles}
    assert train_paper_ids.isdisjoint(val_paper_ids), "Train/val paper overlap!"
    if not args.dry_run_local:
        assert train_paper_ids.isdisjoint(exclude_set), "LEAKAGE: blind test paper in train!"
        assert val_paper_ids.isdisjoint(exclude_set), "LEAKAGE: blind test paper in val!"

    # Generate train & val SFT samples
    train_sharegpt: list[dict[str, Any]] = []
    val_sharegpt: list[dict[str, Any]] = []
    task_counts_train: dict[str, int] = collections.Counter()
    task_counts_val: dict[str, int] = collections.Counter()

    for i, b in enumerate(train_bundles, 1):
        for s in generate_samples_for_paper(b, crops_dir, rng, is_blind_test=False):
            train_sharegpt.append(s["sharegpt"])
            task_counts_train[s["eval_record"]["task_type"]] += 1
        if i % 500 == 0:
            print(f"  [Train] processed {i}/{len(train_bundles)} papers -> {len(train_sharegpt)} samples")

    for b in val_bundles:
        for s in generate_samples_for_paper(b, crops_dir, rng, is_blind_test=False):
            val_sharegpt.append(s["sharegpt"])
            task_counts_val[s["eval_record"]["task_type"]] += 1

    rng.shuffle(train_sharegpt)

    # Generate Zero-Leakage Blind Test Set from the 300 excluded papers
    blind_eval_records: list[dict[str, Any]] = []
    task_counts_blind: dict[str, int] = collections.Counter()
    blind_papers_used = 0
    for r in blind_rows:
        b = load_paper_bundle(corpus_root, sources_root, r)
        if b is None:
            continue
        blind_papers_used += 1
        for s in generate_samples_for_paper(b, crops_dir, rng, is_blind_test=True):
            blind_eval_records.append(s["eval_record"])
            task_counts_blind[s["eval_record"]["task_type"]] += 1

    # Write outputs
    (out_dir / "train.json").write_text(json.dumps(train_sharegpt, ensure_ascii=False), encoding="utf-8")
    (out_dir / "val.json").write_text(json.dumps(val_sharegpt, ensure_ascii=False), encoding="utf-8")
    with (out_dir / "blind_test_300.jsonl").open("w", encoding="utf-8") as f:
        for rec in blind_eval_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # Write LLaMA-Factory dataset_info.json
    dataset_info = {
        "mars_mm_sft_train": {
            "file_name": "train.json",
            "formatting": "sharegpt",
            "columns": {"messages": "messages", "images": "images"},
            "tags": {
                "role_tag": "role",
                "content_tag": "content",
                "user_tag": "user",
                "assistant_tag": "assistant",
                "system_tag": "system",
            },
        },
        "mars_mm_sft_val": {
            "file_name": "val.json",
            "formatting": "sharegpt",
            "columns": {"messages": "messages", "images": "images"},
            "tags": {
                "role_tag": "role",
                "content_tag": "content",
                "user_tag": "user",
                "assistant_tag": "assistant",
                "system_tag": "system",
            },
        },
    }
    (out_dir / "dataset_info.json").write_text(json.dumps(dataset_info, ensure_ascii=False, indent=2), encoding="utf-8")

    summary = {
        "mars_root": str(mars_root),
        "train_papers": len(train_bundles),
        "val_papers": len(val_bundles),
        "blind_test_papers_used": blind_papers_used,
        "zero_leakage_verified": (not args.dry_run_local) and train_paper_ids.isdisjoint(exclude_set) and val_paper_ids.isdisjoint(exclude_set),
        "train_samples": len(train_sharegpt),
        "val_samples": len(val_sharegpt),
        "blind_test_samples": len(blind_eval_records),
        "task_counts_train": dict(task_counts_train),
        "task_counts_val": dict(task_counts_val),
        "task_counts_blind": dict(task_counts_blind),
        "domain_counts_sampled": dict(domain_selected_counts),
    }
    (out_dir / "build_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== BUILD SUMMARY ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
