#!/usr/bin/env python3
"""
Zero-Leakage Blind Evaluator for Qwen3.5-9B (Base vs Fine-tuned LoRA) on MARS-MM.

Usage:
  1) Evaluate Base Qwen3.5-9B:
     python eval_mars_vlm.py \
       --model-path /data/models/Qwen/Qwen3.5-9B/... \
       --test-file /data/wj_mars_ft/dataset/blind_test_300.jsonl \
       --out-pred /data/wj_mars_ft/eval/base_preds.jsonl \
       --max-per-task 60

  2) Evaluate Fine-tuned LoRA Qwen3.5-9B:
     python eval_mars_vlm.py \
       --model-path /data/models/Qwen/Qwen3.5-9B/... \
       --lora-path /data/wj_mars_ft/output/qwen35_9b_mars_lora \
       --test-file /data/wj_mars_ft/dataset/blind_test_300.jsonl \
       --out-pred /data/wj_mars_ft/eval/ft_preds.jsonl \
       --max-per-task 60

  3) Generate side-by-side Base vs Fine-tuned Markdown Report:
     python eval_mars_vlm.py \
       --compare-base /data/wj_mars_ft/eval/base_preds.jsonl \
       --compare-ft /data/wj_mars_ft/eval/ft_preds.jsonl \
       --out-report /data/wj_mars_ft/eval/eval_comparison_report.md
"""

from __future__ import annotations

import argparse
import collections
import json
import pathlib
import re
import time
from typing import Any

from PIL import Image

THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
VERDICT_RE = re.compile(
    r"VERDICT\s*[:：]\s*(SUPPORTED|CONTRADICTED|INCOMPATIBLE|NOT_OBSERVABLE)",
    re.IGNORECASE,
)


def strip_think(text: str) -> str:
    if not text:
        return ""
    cleaned = THINK_RE.sub("", text).strip()
    if cleaned.lower().startswith("<think>"):
        cleaned = cleaned.split("</think>", 1)[-1].strip()
    return cleaned


def norm_unit(u: str) -> str:
    return u.strip().replace("µ", "μ").replace("um", "μm").replace(" ", "").lower()


def score_prediction(rec: dict[str, Any], pred: str) -> dict[str, Any]:
    """Deterministic per-task scoring."""
    task = rec["task_type"]
    gt = rec.get("ground_truth") or {}
    clean_pred = strip_think(pred)
    low = clean_pred.lower()

    if task == "comparison_verdict":
        expected = str(gt.get("verdict") or "").upper()
        m = VERDICT_RE.search(clean_pred)
        got = m.group(1).upper() if m else "MISSING"
        return {
            "pass": got == expected,
            "score": 1.0 if got == expected else 0.0,
            "expected": expected,
            "predicted": got,
            "is_contradicted_trap": expected == "CONTRADICTED",
        }

    if task == "abstention_refusal":
        m = VERDICT_RE.search(clean_pred)
        got = m.group(1).upper() if m else ""
        refusal_phrases = [
            "not_observable",
            "未提供",
            "未包含",
            "无法读取",
            "无法确定",
            "不存在",
            "没有给出",
            "not provided",
            "not observable",
            "cannot be determined",
        ]
        passed = (got == "NOT_OBSERVABLE") or any(p in low for p in refusal_phrases)
        exact_tag = (got == "NOT_OBSERVABLE")
        return {
            "pass": passed,
            "exact_tag": exact_tag,
            "score": 1.0 if exact_tag else (0.5 if passed else 0.0),
            "predicted": got or ("SOFT_REFUSAL" if passed else "HALLUCINATED"),
        }

    if task == "scale_unit_grounding":
        expected_list = gt.get("expected_measurements") or []
        if not expected_list:
            return {"pass": True, "score": 1.0, "matched": 0, "total": 0}
        matched = 0
        norm_pred = clean_pred.replace("µ", "μ")
        for item in expected_list:
            val = str(item.get("value") or "").strip()
            unit = str(item.get("unit") or "").strip().replace("µ", "μ")
            if not val:
                continue
            # Match value followed closely by normalized unit
            if val in norm_pred and (
                unit.lower() in norm_pred.lower()
                or norm_unit(unit) in norm_pred.replace(" ", "").lower()
            ):
                matched += 1
        recall = matched / len(expected_list)
        return {
            "pass": recall >= 0.6,
            "score": round(recall, 4),
            "matched": matched,
            "total": len(expected_list),
        }

    if task == "figure_explain":
        has_ledger = ("观察账本" in clean_pred) or ("observation ledger" in low)
        eids = gt.get("evidence_ids") or []
        eid_hits = sum(1 for eid in eids if f"[{eid}]" in clean_pred or eid in clean_pred)
        eid_cov = (eid_hits / len(eids)) if eids else 1.0
        kvs = gt.get("key_values") or []
        kv_hits = sum(1 for kv in kvs if kv.split()[0] in clean_pred)
        kv_cov = (kv_hits / len(kvs)) if kvs else 1.0
        score = 0.35 * (1.0 if has_ledger else 0.0) + 0.35 * eid_cov + 0.30 * kv_cov
        return {
            "pass": score >= 0.65,
            "score": round(score, 4),
            "has_ledger": has_ledger,
            "eid_cov": round(eid_cov, 4),
            "kv_cov": round(kv_cov, 4),
        }

    if task == "cross_figure_synthesis":
        has_ledger = ("观察账本" in clean_pred) or ("observation ledger" in low)
        has_mars = all(k in low for k in ["material", "architecture", "response", "system"])
        figs = gt.get("figures") or []
        fig_hits = sum(1 for fl in figs if fl.lower() in low or fl.replace("Fig. ", "Figure ").lower() in low)
        fig_cov = (fig_hits / len(figs)) if figs else 1.0
        eids = gt.get("evidence_ids") or []
        eid_hits = sum(1 for eid in eids if f"[{eid}]" in clean_pred or eid in clean_pred)
        eid_cov = (eid_hits / len(eids)) if eids else 1.0
        score = (
            0.25 * (1.0 if has_ledger else 0.0)
            + 0.25 * (1.0 if has_mars else 0.0)
            + 0.25 * fig_cov
            + 0.25 * eid_cov
        )
        return {
            "pass": score >= 0.65,
            "score": round(score, 4),
            "has_ledger": has_ledger,
            "has_mars": has_mars,
            "fig_cov": round(fig_cov, 4),
            "eid_cov": round(eid_cov, 4),
        }

    return {"pass": False, "score": 0.0}


def summarize_preds(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_task: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in rows:
        by_task[r["task_type"]].append(r)

    summary: dict[str, Any] = {"total": len(rows), "tasks": {}}
    all_scores = []
    for task, items in sorted(by_task.items()):
        scores = [x["metrics"]["score"] for x in items]
        passes = [1.0 if x["metrics"]["pass"] else 0.0 for x in items]
        entry: dict[str, Any] = {
            "count": len(items),
            "avg_score": round(sum(scores) / len(scores), 4),
            "pass_rate": round(sum(passes) / len(passes), 4),
        }
        if task == "comparison_verdict":
            traps = [x for x in items if x["metrics"].get("is_contradicted_trap")]
            if traps:
                entry["contradicted_trap_acc"] = round(
                    sum(1.0 for x in traps if x["metrics"]["pass"]) / len(traps), 4
                )
        if task == "abstention_refusal":
            entry["exact_tag_rate"] = round(
                sum(1.0 for x in items if x["metrics"].get("exact_tag")) / len(items), 4
            )
        summary["tasks"][task] = entry
        all_scores.extend(scores)
    summary["macro_avg_score"] = round(
        sum(v["avg_score"] for v in summary["tasks"].values()) / max(1, len(summary["tasks"])),
        4,
    )
    summary["micro_avg_score"] = round(sum(all_scores) / max(1, len(all_scores)), 4)
    return summary


def run_inference(args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    test_path = pathlib.Path(args.test_file)
    all_records = [json.loads(l) for l in test_path.read_text(encoding="utf-8").splitlines() if l.strip()]

    # Stratified cap per task for fast turnaround
    by_task: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in all_records:
        by_task[r["task_type"]].append(r)

    selected: list[dict[str, Any]] = []
    for task in sorted(by_task.keys()):
        selected.extend(by_task[task][: args.max_per_task])
    print(f"[INFO] Loaded {len(selected)} blind-test samples across {len(by_task)} tasks.")

    print(f"[INFO] Loading processor & model from: {args.model_path}")
    processor = AutoProcessor.from_pretrained(args.model_path, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    if args.lora_path:
        from peft import PeftModel
        print(f"[INFO] Loading LoRA adapter from: {args.lora_path}")
        model = PeftModel.from_pretrained(model, args.lora_path)
    model.eval()

    out_path = pathlib.Path(args.out_pred)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results = []
    t0 = time.time()

    with out_path.open("w", encoding="utf-8") as fout:
        for idx, rec in enumerate(selected, 1):
            pil_images = []
            for p in rec.get("images") or []:
                im = Image.open(p).convert("RGB")
                # Keep crisp resolution up to 1280px max side
                if max(im.size) > args.max_image_side:
                    im.thumbnail((args.max_image_side, args.max_image_side), Image.Resampling.LANCZOS)
                pil_images.append(im)

            clean_user = rec["user"].replace("<image>\n", "").replace("<image>", "").strip()
            user_content: list[dict[str, Any]] = [{"type": "image", "image": im} for im in pil_images]
            user_content.append({"type": "text", "text": clean_user})

            messages = [
                {"role": "system", "content": [{"type": "text", "text": rec["system"]}]},
                {"role": "user", "content": user_content},
            ]
            try:
                prompt_text = processor.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            except TypeError:
                prompt_text = processor.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )

            inputs = processor(
                text=[prompt_text],
                images=pil_images if pil_images else None,
                padding=True,
                return_tensors="pt",
            ).to(model.device)

            with torch.inference_mode():
                gen_ids = model.generate(
                    **inputs,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                )
            trimmed = gen_ids[:, inputs["input_ids"].shape[1] :]
            pred_text = processor.batch_decode(trimmed, skip_special_tokens=True)[0]
            metrics = score_prediction(rec, pred_text)

            row = {
                "sample_id": rec["sample_id"],
                "paper_id": rec["paper_id"],
                "domain_id": rec["domain_id"],
                "task_type": rec["task_type"],
                "prediction": strip_think(pred_text),
                "reference": rec["reference"],
                "ground_truth": rec.get("ground_truth") or {},
                "metrics": metrics,
            }
            results.append(row)
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")
            fout.flush()

            if idx % 20 == 0 or idx == len(selected):
                elapsed = time.time() - t0
                print(f"  [{idx}/{len(selected)}] elapsed={elapsed:.1f}s | last={rec['task_type']} score={metrics['score']}")

    summary = summarize_preds(results)
    summary_path = out_path.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== EVAL SUMMARY ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def compare_reports(base_path: pathlib.Path, ft_path: pathlib.Path, out_report: pathlib.Path) -> None:
    base_rows = [json.loads(l) for l in base_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    ft_rows = [json.loads(l) for l in ft_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    base_sum = summarize_preds(base_rows)
    ft_sum = summarize_preds(ft_rows)

    base_by_id = {r["sample_id"]: r for r in base_rows}
    ft_by_id = {r["sample_id"]: r for r in ft_rows}

    lines = [
        "# Qwen3.5-9B MARS-MM 300 篇 0 泄漏盲测对比报告",
        "",
        f"- **Base 样本数**: {base_sum['total']} | **Macro Avg**: `{base_sum['macro_avg_score']:.4f}`",
        f"- **Fine-tuned 样本数**: {ft_sum['total']} | **Macro Avg**: `{ft_sum['macro_avg_score']:.4f}`",
        f"- **总体提升 (Delta)**: `{ft_sum['macro_avg_score'] - base_sum['macro_avg_score']:+.4f}`",
        "",
        "## 分任务指标对比",
        "",
        "| 任务类型 | 样本数 | Base Avg | FT Avg | Delta | Base Pass% | FT Pass% |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    all_tasks = sorted(set(base_sum["tasks"].keys()) | set(ft_sum["tasks"].keys()))
    for t in all_tasks:
        b = base_sum["tasks"].get(t, {})
        f = ft_sum["tasks"].get(t, {})
        b_avg = b.get("avg_score", 0.0)
        f_avg = f.get("avg_score", 0.0)
        lines.append(
            f"| `{t}` | {f.get('count', b.get('count', 0))} | {b_avg:.4f} | {f_avg:.4f} | "
            f"**{f_avg - b_avg:+.4f}** | {b.get('pass_rate', 0.0)*100:.1f}% | {f.get('pass_rate', 0.0)*100:.1f}% |"
        )

    # Highlight improvements
    lines.extend(["", "## 典型改进案例（Base 错 → Fine-tuned 对）", ""])
    shown = 0
    for sid, fr in ft_by_id.items():
        br = base_by_id.get(sid)
        if not br:
            continue
        if fr["metrics"]["score"] > br["metrics"]["score"] + 0.25:
            shown += 1
            lines.extend(
                [
                    f"### 案例 {shown}: `{sid}` ({fr['task_type']} | {fr['domain_id']})",
                    f"- **Score**: Base `{br['metrics']['score']}` → FT `{fr['metrics']['score']}`",
                    f"- **Ground Truth**: `{json.dumps(fr['ground_truth'], ensure_ascii=False)[:240]}`",
                    f"- **Base 输出摘要**: {br['prediction'][:300].replace(chr(10), ' ')}",
                    f"- **FT 输出摘要**: {fr['prediction'][:300].replace(chr(10), ' ')}",
                    "",
                ]
            )
            if shown >= 12:
                break

    out_report.parent.mkdir(parents=True, exist_ok=True)
    out_report.write_text("\n".join(lines), encoding="utf-8")
    out_json = out_report.with_suffix(".json")
    out_json.write_text(json.dumps({"base": base_sum, "ft": ft_sum}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[OK] Comparison report written to: {out_report}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Base vs Fine-tuned Qwen3.5-9B on MARS-MM blind test.")
    parser.add_argument("--model-path", default="")
    parser.add_argument("--lora-path", default="")
    parser.add_argument("--test-file", default="")
    parser.add_argument("--out-pred", default="")
    parser.add_argument("--max-per-task", type=int, default=60)
    parser.add_argument("--max-new-tokens", type=int, default=768)
    parser.add_argument("--max-image-side", type=int, default=1280)
    parser.add_argument("--compare-base", default="")
    parser.add_argument("--compare-ft", default="")
    parser.add_argument("--out-report", default="")
    args = parser.parse_args()

    if args.compare_base and args.compare_ft:
        compare_reports(pathlib.Path(args.compare_base), pathlib.Path(args.compare_ft), pathlib.Path(args.out_report))
    else:
        if not (args.model_path and args.test_file and args.out_pred):
            parser.error("Provide --model-path, --test-file, and --out-pred (or --compare-base & --compare-ft).")
        run_inference(args)


if __name__ == "__main__":
    main()
