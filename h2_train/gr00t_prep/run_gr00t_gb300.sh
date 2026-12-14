#!/usr/bin/env bash
set -euo pipefail

# Official N1.7 custom-embodiment example, with only H2 paths and GPU selection changed.
PREP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="${GR00T_REPO_DIR:-$PREP_DIR/vendor/Isaac-GR00T}"
DATASET_DIR="$PREP_DIR/coffee_box_train_2cam_v2"
CONFIG_PATH="$PREP_DIR/h2_sharpa_2cam_config.py"
RUN_DIR="${GR00T_RUN_DIR:-$PREP_DIR/../runs/coffee_box_gr00t_n17_2cam_20261204}"
PYTHON="${GR00T_PYTHON:-$REPO_DIR/.venv/bin/python}"

test -f "$REPO_DIR/gr00t/experiment/launch_finetune.py"
test -f "$DATASET_DIR/meta/relative_stats.json"
test -f "$CONFIG_PATH"
test -x "$PYTHON"
if test -d "$RUN_DIR/checkpoint-2000"; then
  echo "Checkpoint already exists: $RUN_DIR/checkpoint-2000" >&2
  exit 1
fi

# GPU 1 on the shared GB300. W&B records locally without uploading metrics.
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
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
