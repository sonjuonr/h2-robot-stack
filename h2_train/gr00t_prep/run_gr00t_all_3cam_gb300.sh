#!/usr/bin/env bash
set -euo pipefail

# Official N1.7 new-embodiment recipe, applied to all validated H2 demonstrations.
PREP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="${GR00T_REPO_DIR:-$PREP_DIR/vendor/Isaac-GR00T}"
DATASET_DIR="$PREP_DIR/coffee_box_all127_train_3cam_v2"
CONFIG_PATH="$PREP_DIR/h2_sharpa_config.py"
RUN_DIR="${GR00T_RUN_DIR:-$PREP_DIR/../runs/coffee_box_gr00t_n17_all127_3cam_20261204}"
PYTHON="${GR00T_PYTHON:-$REPO_DIR/.venv/bin/python}"

test -f "$REPO_DIR/gr00t/experiment/launch_finetune.py"
test -f "$DATASET_DIR/meta/relative_stats.json"
test -f "$CONFIG_PATH"
test -x "$PYTHON"
if test -d "$RUN_DIR/checkpoint-2000"; then
  echo "Checkpoint already exists: $RUN_DIR/checkpoint-2000" >&2
  exit 1
fi

# The GB300 login environment already sets CUDA_VISIBLE_DEVICES=1,0. Restrict
# the job to physical GPU 1 explicitly so CUDA never probes the smaller GPU 0.
export CUDA_VISIBLE_DEVICES=1
# The bundled PyTorch cu128 NVRTC cannot compile for this GB300's SM 10.3.
# The host's CUDA 12.9 NVRTC supports it; verified with a CUDA reduction.
NVRTC_LIB=/usr/local/cuda-12.9/targets/sbsa-linux/lib/libnvrtc.so.12.9.86
test -f "$NVRTC_LIB"
export LD_PRELOAD="$NVRTC_LIB${LD_PRELOAD:+:$LD_PRELOAD}"
export WANDB_MODE="${WANDB_MODE:-offline}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
mkdir -p "$RUN_DIR"
cd "$REPO_DIR"

exec "$PYTHON" "$PREP_DIR/launch_with_cuda.py" gr00t/experiment/launch_finetune.py \
  --base-model-path nvidia/GR00T-N1.7-3B \
  --dataset-path "$DATASET_DIR" \
  --embodiment-tag NEW_EMBODIMENT \
  --modality-config-path "$CONFIG_PATH" \
  --num-gpus 1 \
  --output-dir "$RUN_DIR" \
  --save-total-limit 5 \
  --save-steps 2000 \
  --max-steps 2000 \
  --use-wandb \
  --global-batch-size 32 \
  --color-jitter-params brightness 0.3 contrast 0.4 saturation 0.5 hue 0.08 \
  --dataloader-num-workers 4
