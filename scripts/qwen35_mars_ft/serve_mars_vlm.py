#!/usr/bin/env python3
"""OpenAI-compatible multimodal VLM server for fine-tuned Qwen3.5-9B MARS-MM LoRA.

Designed for a single 24GB RTX 3090 (e.g. CUDA_VISIBLE_DEVICES=2) and 100% compatible
with `app/science_agent/multimodal.py` (`_invoke_qwen_vlm` & `resolve_vlm_model`).
"""

from __future__ import annotations

import argparse
import base64
import io
import threading
import time
import uuid
from typing import Any

from fastapi import FastAPI, HTTPException
from PIL import Image
import torch
import uvicorn


def _decode_data_url_image(url: str, max_image_side: int = 1280) -> Image.Image:
    if url.startswith("data:"):
        header, b64 = url.split(",", 1)
        raw = base64.b64decode(b64)
        im = Image.open(io.BytesIO(raw)).convert("RGB")
    else:
        im = Image.open(url).convert("RGB")
    if max(im.size) > max_image_side:
        im.thumbnail((max_image_side, max_image_side), Image.Resampling.LANCZOS)
    return im


def _convert_openai_messages(raw_messages: list[dict[str, Any]], max_image_side: int = 1280):
    converted: list[dict[str, Any]] = []
    pil_images: list[Image.Image] = []
    for msg in raw_messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        if role == "system":
            if isinstance(content, list):
                text = "\n".join(str(p.get("text", "")) for p in content if isinstance(p, dict) and p.get("type") == "text")
            else:
                text = str(content or "")
            converted.append({"role": "system", "content": [{"type": "text", "text": text}]})
            continue
        if isinstance(content, str):
            converted.append({"role": role, "content": [{"type": "text", "text": content}]})
            continue
        parts: list[dict[str, Any]] = []
        for item in content or []:
            if not isinstance(item, dict):
                continue
            itype = item.get("type")
            if itype == "text":
                parts.append({"type": "text", "text": str(item.get("text", ""))})
            elif itype == "image_url":
                img_obj = item.get("image_url")
                url = img_obj.get("url", "") if isinstance(img_obj, dict) else str(img_obj or "")
                if url:
                    im = _decode_data_url_image(url, max_image_side=max_image_side)
                    pil_images.append(im)
                    parts.append({"type": "image", "image": im})
        converted.append({"role": role, "content": parts or [{"type": "text", "text": ""}]})
    return converted, pil_images


def create_server(model_path: str, lora_path: str, model_id: str, max_image_side: int = 1280, merge_lora: bool = True) -> FastAPI:
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor

    print(f"[mars-vlm] Loading processor from {model_path} ...", flush=True)
    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    print(f"[mars-vlm] Loading base model (bf16) from {model_path} ...", flush=True)
    model = AutoModelForImageTextToText.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    if lora_path:
        print(f"[mars-vlm] Attaching LoRA adapter from {lora_path} ...", flush=True)
        model = PeftModel.from_pretrained(model, lora_path)
        if merge_lora:
            print("[mars-vlm] Merging LoRA weights into base model for faster inference ...", flush=True)
            model = model.merge_and_unload()
    model.eval()
    print(f"[mars-vlm] Model ready! model_id={model_id}", flush=True)

    infer_lock = threading.Lock()
    app = FastAPI(title="Qwen3.5-9B MARS-MM VLM Server", version="1.0.0")
    req_counter = {"n": 0}

    @app.get("/health")
    def health():
        return {"status": "ok", "model": model_id, "lora": bool(lora_path)}

    @app.get("/v1/models")
    def list_models():
        return {
            "object": "list",
            "data": [{"id": model_id, "object": "model", "created": int(time.time()), "owned_by": "wj-mars-ft"}],
        }

    @app.post("/v1/chat/completions")
    def chat_completions(payload: dict[str, Any]):
        raw_messages = payload.get("messages")
        if not isinstance(raw_messages, list) or not raw_messages:
            raise HTTPException(status_code=400, detail="messages must be a non-empty list")

        max_tokens = int(payload.get("max_tokens") or payload.get("max_completion_tokens") or 1024)
        max_tokens = max(16, min(max_tokens, 2048))
        temperature = float(payload.get("temperature") or 0.0)
        ct_kwargs = payload.get("chat_template_kwargs") or {}
        enable_thinking = bool(ct_kwargs.get("enable_thinking", payload.get("enable_thinking", False)))

        t0 = time.time()
        try:
            messages, pil_images = _convert_openai_messages(raw_messages, max_image_side=max_image_side)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid image or message payload: {exc}") from exc

        try:
            prompt_text = processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )
        except TypeError:
            prompt_text = processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )

        with infer_lock:
            req_counter["n"] += 1
            req_idx = req_counter["n"]
            inputs = processor(
                text=[prompt_text],
                images=pil_images if pil_images else None,
                padding=True,
                return_tensors="pt",
            ).to(model.device)
            prompt_tokens = int(inputs["input_ids"].shape[1])
            gen_kwargs: dict[str, Any] = {"max_new_tokens": max_tokens}
            if temperature > 0.0:
                gen_kwargs.update(do_sample=True, temperature=temperature)
            else:
                gen_kwargs["do_sample"] = False
            with torch.inference_mode():
                gen_ids = model.generate(**inputs, **gen_kwargs)
            trimmed = gen_ids[:, prompt_tokens:]
            completion_tokens = int(trimmed.shape[1])
            reply = processor.batch_decode(trimmed, skip_special_tokens=True)[0]
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        elapsed_ms = (time.time() - t0) * 1000
        print(
            f"[req #{req_idx}] imgs={len(pil_images)} prompt={prompt_tokens} out={completion_tokens} "
            f"{elapsed_ms:.0f}ms -> {reply[:80]!r}",
            flush=True,
        )
        return {
            "id": f"chatcmpl-{uuid.uuid4().hex[:16]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model_id,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": reply},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
        }

    return app


def main():
    parser = argparse.ArgumentParser(description="Serve Qwen3.5-9B MARS-MM LoRA on a single GPU")
    parser.add_argument("--model-path", default="/data/models/Qwen/Qwen3.5-9B/c202236235762e1c871ad0ccb60c8ee5ba337b9a")
    parser.add_argument("--lora-path", default="/data/wj_mars_ft/output/qwen35_9b_mars_lora")
    parser.add_argument("--model-id", default="qwen35-9b-mars-lora")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8015)
    parser.add_argument("--max-image-side", type=int, default=1280)
    parser.add_argument("--no-merge", action="store_true")
    args = parser.parse_args()

    app = create_server(
        model_path=args.model_path,
        lora_path=args.lora_path,
        model_id=args.model_id,
        max_image_side=args.max_image_side,
        merge_lora=not args.no_merge,
    )
    uvicorn.run(app, host=args.host, port=args.port, workers=1)


if __name__ == "__main__":
    main()
