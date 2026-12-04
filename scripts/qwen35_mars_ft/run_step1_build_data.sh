#!/usr/bin/env bash
set -euo pipefail

export WORK_DIR="/data/wj_mars_ft"
export VENV_BIN="/home/chuangxinyuren/wj/llm_customer_service/.venv/bin"
export TMPDIR="$WORK_DIR/tmp"
export HF_HOME="$WORK_DIR/cache/hf"
export HF_DATASETS_CACHE="$WORK_DIR/cache/hf_datasets"
export TORCH_HOME="$WORK_DIR/cache/torch"
export TRITON_CACHE_DIR="$WORK_DIR/cache/triton"
export TORCH_EXTENSIONS_DIR="$WORK_DIR/cache/torch_ext"
export XDG_CACHE_HOME="$WORK_DIR/cache/xdg"

mkdir -p "$WORK_DIR"/{dataset,output,eval,logs,tmp,cache/{hf,hf_datasets,torch,triton,torch_ext,xdg}}

TRAIN_PAPERS="${1:-3000}"
echo "[Step 1] Building MARS-MM 5-task SFT dataset (${TRAIN_PAPERS} balanced papers, excluding local 300)..."

"$VENV_BIN/python" "$WORK_DIR/scripts/build_mars_sft_dataset.py" \
  --mars-root "$HOME/MARS-MM" \
  --out-dir "$WORK_DIR/dataset" \
  --exclude-ids "$WORK_DIR/scripts/exclude_300_ids.json" \
  --train-papers "$TRAIN_PAPERS" \
  --val-ratio 0.05 \
  --seed 42

echo "[Step 1] Done! Check $WORK_DIR/dataset/build_summary.json"
