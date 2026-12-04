# H2 coffee into box: GR00T N1.7 first post-training run

The first run uses NVIDIA's [custom embodiment fine-tuning example](https://github.com/NVIDIA/Isaac-GR00T/blob/708617f5716c63fc0a327391492ea2b91977ae90/getting_started/finetune_new_embodiment.md) with its training parameters unchanged. The only substitutions are the H2 dataset, modality config, output directory, and GB300 GPU 1. The script keeps the example's 2,000 steps, global batch 32, 2,000-step checkpoint interval, five-checkpoint retention, four data workers, and color jitter. W&B is in offline mode so the example's `--use-wandb` flag records locally.

## Dataset and robot mapping

- The original LeRobot v3.0 ACT pilot data is preserved in `../datasets/coffee_box_act_v1`.
- `coffee_box_2cam` is an independent GR00T-flavored LeRobot v2.1 copy with the original head-left and wrist-left cameras. The official v3-to-v2 converter produced one surplus final video frame per segment for 38 episodes; `fix_v2_video_lengths.py` removed those frames. All 78 videos now match their parquet row counts.
- `coffee_box_train_2cam_v2` has 32 episodes and 9,376 frames. `coffee_box_val_2cam_v2` has seven disjoint episodes and 1,987 frames. The split exactly matches `../runs/coffee_box_act_20261202/split.json` and keeps source episode IDs in each subset's `meta/source_episodes.jsonl`.
- Both subsets have `meta/modality.json`, `meta/stats.json`, and `meta/relative_stats.json`, generated with the pinned official GR00T code. The val statistics only satisfy the loader's metadata requirement; normalization at inference comes from the training checkpoint.
- `h2_sharpa_2cam_config.py` maps 16D state and action to two 7D arms and two 1D grasp signals. The two arms use relative joint actions and the grasp signals use absolute targets, matching the official SO100 action conventions. It predicts a 16-frame chunk. The language instruction is `Place the coffee bottle into the box.`

## GB300 paths

The prepared training bundle is on the GB300 at `/data/h2_gr00t/gr00t_prep`. The pinned Isaac-GR00T checkout is under its `vendor/Isaac-GR00T` directory at commit `708617f5716c63fc0a327391492ea2b91977ae90`. The two model caches are copied from the authorized local Hugging Face account; the launcher sets `HF_HUB_OFFLINE=1` so no personal token is needed on the shared host.

After the remote Python environment and model cache are ready, launch from the GB300:

```bash
nohup /data/h2_gr00t/gr00t_prep/run_gr00t_gb300.sh \
  > /data/h2_gr00t/runs/coffee_box_gr00t_n17_2cam_20261204.log 2>&1 &
```

The launcher writes checkpoints under `/data/h2_gr00t/runs/coffee_box_gr00t_n17_2cam_20261204/`. It selects physical GPU 1 through `CUDA_VISIBLE_DEVICES=1`. It deliberately refuses to start over an existing `checkpoint-2000`.

After training, evaluate all seven held-out trajectories with:

```bash
REPO=/data/h2_gr00t/gr00t_prep/vendor/Isaac-GR00T
PREP=/data/h2_gr00t/gr00t_prep
CUDA_VISIBLE_DEVICES=1 "$REPO/.venv/bin/python" "$PREP/evaluate_heldout.py" \
  --model-path "$PREP/../runs/coffee_box_gr00t_n17_2cam_20261204/checkpoint-2000" \
  --dataset-path "$PREP/coffee_box_val_2cam_v2" \
  --modality-config-path "$PREP/h2_sharpa_2cam_config.py" \
  --output-dir "$PREP/../runs/coffee_box_gr00t_n17_2cam_20261204/eval_val"
```

The output includes per-episode plots and `metrics.json` with average unnormalized action MSE and MAE. Those offline metrics do not measure closed-loop robot success; a later H2 rollout is needed for that.
