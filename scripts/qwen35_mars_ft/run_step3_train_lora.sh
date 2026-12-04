#!/usr/bin/env bash
set -euo pipefail

export WORK_DIR="/data/wj_mars_ft"
export VENV_BIN="/home/chuangxinyuren/wj/llm_customer_service/.venv/bin"
export CUDA_VISIBLE_DEVICES="${GPU_ID:-0}"
export TMPDIR="$WORK_DIR/tmp"
export HF_HOME="$WORK_DIR/cache/hf"
export HF_DATASETS_CACHE="$WORK_DIR/cache/hf_datasets"
export TORCH_HOME="$WORK_DIR/cache/torch"
export TRITON_CACHE_DIR="$WORK_DIR/cache/triton"
export TORCH_EXTENSIONS_DIR="$WORK_DIR/cache/torch_ext"
export XDG_CACHE_HOME="$WORK_DIR/cache/xdg"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

mkdir -p "$WORK_DIR"/{output,logs,tmp,cache/{hf,hf_datasets,torch,triton,torch_ext,xdg}}

# Auto-detect best Qwen3.5 template supported by installed LLaMA-Factory
CHOSEN_TPL=$("$VENV_BIN/python" -c "
from llamafactory.data.template import TEMPLATES
prefs = ['qwen3_5_nothink', 'qwen3_5', 'qwen3_vl_nothink', 'qwen3_vl', 'qwen2_vl']
avail = set(TEMPLATES.keys())
picked = next((p for p in prefs if p in avail), '')
if not picked:
    q = [k for k in sorted(avail) if 'qwen' in k]
    raise SystemExit(f'No suitable Qwen VLM template found! Available: {q}')
print(picked)
")
echo "[Step 3] Selected LLaMA-Factory template: $CHOSEN_TPL | Single GPU: $CUDA_VISIBLE_DEVICES"

RESOLVED_YAML="$WORK_DIR/scripts/qwen35_9b_mars_lora.resolved.yaml"
sed "s/__AUTO_TEMPLATE__/$CHOSEN_TPL/g" "$WORK_DIR/scripts/qwen35_9b_mars_lora.yaml" > "$RESOLVED_YAML"

# Optional smoke-test mode: ./run_step3_train_lora.sh --smoke
if [[ "${1:-}" == "--smoke" ]]; then
  echo "[Step 3] SMOKE TEST MODE (max_samples=128, max_steps=15, eval_steps=15, save_steps=15)..."
  sed -i \
    -e 's/^eval_steps:.*/eval_steps: 15/' \
    -e 's/^save_steps:.*/save_steps: 15/' \
    -e 's|^output_dir:.*|output_dir: /data/wj_mars_ft/output/qwen35_9b_mars_lora_smoke|' \
    "$RESOLVED_YAML"
  printf "max_samples: 128\nmax_steps: 15\n" >> "$RESOLVED_YAML"
fi

"$VENV_BIN/llamafactory-cli" train "$RESOLVED_YAML" 2>&1 | tee "$WORK_DIR/logs/train_$(date +%Y%m%d_%H%M%S).log"
