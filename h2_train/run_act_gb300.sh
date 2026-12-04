#!/usr/bin/env bash
set -euo pipefail

RUN_ROOT=/data/h2_act/runs/coffee_box_act_20261202
PYTHON=/home/parclab/parklab/cosmos-framework/.venv/bin/python
TRAIN_EPISODES="$($PYTHON -c 'import json; print(json.dumps(json.load(open("/data/h2_act/code/split.json"))["train_episode_indices"], separators=(",", ":")))')"

export PYTHONPATH=/data/h2_act/deps
export LD_PRELOAD=/usr/lib/aarch64-linux-gnu/libcudnn.so.9
export CUDA_VISIBLE_DEVICES=1
export ACT_TB_LOGDIR="$RUN_ROOT/tensorboard"

exec "$PYTHON" /data/h2_act/code/train_act_tensorboard.py \
  --dataset.repo_id=parclab/h2_coffee_box_act_v1 \
  --dataset.root=/data/h2_act/datasets/coffee_box_act_v1 \
  --dataset.video_backend=torchcodec \
  "--dataset.episodes=$TRAIN_EPISODES" \
  --policy.type=act \
  --policy.chunk_size=30 \
  --policy.n_action_steps=5 \
  --policy.push_to_hub=false \
  --steps=10000 \
  --batch_size=16 \
  --num_workers=8 \
  --log_freq=50 \
  --save_freq=2000 \
  --eval_freq=0 \
  --output_dir="$RUN_ROOT/train" \
  --wandb.enable=false
