#!/usr/bin/env bash
set -euo pipefail

export WORK_DIR="/data/wj_mars_ft"
export VENV_BIN="/home/chuangxinyuren/wj/llm_customer_service/.venv/bin"
export MODEL_PATH="/data/models/Qwen/Qwen3.5-9B/c202236235762e1c871ad0ccb60c8ee5ba337b9a"
export CUDA_VISIBLE_DEVICES="${GPU_ID:-0}"
export TMPDIR="$WORK_DIR/tmp"
export HF_HOME="$WORK_DIR/cache/hf"
export XDG_CACHE_HOME="$WORK_DIR/cache/xdg"

MAX_PER_TASK="${1:-60}"
echo "[Step 2] Running BASE Qwen3.5-9B zero-leakage blind eval on GPU $CUDA_VISIBLE_DEVICES (max_per_task=$MAX_PER_TASK)..."

"$VENV_BIN/python" "$WORK_DIR/scripts/eval_mars_vlm.py" \
  --model-path "$MODEL_PATH" \
  --test-file "$WORK_DIR/dataset/blind_test_300.jsonl" \
  --out-pred "$WORK_DIR/eval/base_preds.jsonl" \
  --max-per-task "$MAX_PER_TASK" \
  --max-new-tokens 768 \
  --max-image-side 1280

echo "[Step 2] Base eval done! Summary: $WORK_DIR/eval/base_preds.summary.json"
