# From H2 demonstrations to a pick-and-place policy

**Task** — Place the coffee bottle into the box. We adapted NVIDIA GR00T N1.7-3B to the Unitree H2 with Sharpa hands and trained a LeRobot ACT baseline on the same trajectories. Each run used a single NVIDIA GB300 GPU.

## 1. Collect demonstrations and align observations

An operator used [PICO teleoperation](WEB_CONSOLE.md#data-collection) to move both arms and command each grasp. The four recording sessions contributed 39 initial demonstrations, 50 additional grasps, 19 varied starting positions and 19 right-hand demonstrations. The [public dataset](https://huggingface.co/datasets/quanlongzhao/h2-coffee-box) covers the first 39. Reproducing the full run requires the remaining 88 lab recordings.

The [converter](../h2_train/convert_to_lerobot.py) selects the nearest recorded control sample on a 30 Hz grid. The result is **127 episodes and 39,454 frames**. The raw recording includes a stereo head view. Training uses one head view and both wrists. Neither checkpoint consumes tactile data.

| Field | Representation per time step |
| --- | --- |
| RGB | `head_left`, `wrist_left`, `wrist_right` resized with aspect ratio preserved and padded to 320 × 320 |
| State | 14 measured arm joint angles and two grasp values estimated from hand joint positions |
| Action | 14 target joint angles and two grasp commands |
| GR00T prompt | `Place the coffee bottle into the box.` for every episode |

For the same four input folders, run from `h2_train/` and point `RAW` at their parent directory. The source folder names below preserve the original spelling.

```bash
uv run convert_to_lerobot.py convert \
  "$RAW/coffee_into_box_20261201" "$RAW/groot_colelction_1" \
  "$RAW/ramdom_pick_and_place" "$RAW/right_hand_pick_and_place" \
  --out datasets/coffee_box_all_3cam_v3.0 \
  --repo-id parclab/h2_coffee_box_all127_3cam_v3 \
  --cameras head_left,wrist_left,wrist_right --image-size 320 \
  --fps 30 --labels success --no-tactile --vcodec h264 \
  --task 'Place the coffee bottle into the box.'
```

ACT reads LeRobot v3.0 directly. For GR00T we converted a copy to v2.1 with the [pinned Isaac-GR00T checkout](https://github.com/NVIDIA/Isaac-GR00T/tree/708617f5716c63fc0a327391492ea2b91977ae90). The [validation script](../h2_train/gr00t_prep/finalize_all_dataset.py) trimmed one surplus frame from 378 clips and verified all 381 decoded clips against the corresponding Parquet rows. One right-hand episode labeled successful lacked a grasp signal. We retained it in training and documented it in the [run report](../h2_train/gr00t_prep/ALL_3CAM_RUN.md).

## 2. Post-train GR00T and train the ACT baseline

| Setting | GR00T N1.7 | ACT |
| --- | --- | --- |
| Initialization | [NVIDIA GR00T-N1.7-3B](https://huggingface.co/nvidia/GR00T-N1.7-3B) | ImageNet ResNet-18 and a randomly initialized ACT policy network |
| Training | 2,000 optimizer steps, global batch 32, color jitter | 30,000 steps, batch 16, learning rate 1e-5 |
| Action chunk | 16 steps, relative arm targets and absolute grasps | 30 steps, absolute targets and grasps |
| Runtime | [GB300 bridge](../h2_train/serve_gr00t_policy.py) starts replanning after 8 steps | [Local server](../h2_train/serve_act_policy.py) uses 5 actions per chunk |
| Training entry point | [GR00T launcher](../h2_train/gr00t_prep/run_gr00t_all_3cam_gb300.sh) | [ACT launcher](../h2_train/run_act_all127_gb300.sh) |

For GR00T we registered an [H2 embodiment](../h2_train/gr00t_prep/h2_sharpa_config.py) with separate left and right arm and grasp channels. We computed normalization statistics for the 16-step relative arm targets. We kept the vision encoder and language model frozen and trained the action head, including its input and output projections and diffusion transformer. The bridge converts predictions back to the absolute targets expected by the robot controller.

The launchers record the lab paths and GPU environment. Adapt them to your installation before training. To run an existing checkpoint, use the [download and setup guide](MODELS.md).

## 3. Check what the models learned

Both final policies trained on **all 127 episodes**. For GR00T we [sampled](../h2_train/gr00t_prep/prepare_all_split.py) 25 of those episodes with seed `20261204` and [replayed](../h2_train/gr00t_prep/evaluate_heldout.py) their observations offline. Averaging the per-trajectory action errors gave **MAE 0.024266** and **MSE 0.003977**. The [per-episode results](gr00t-seen-25.json) measure fit on previously seen demonstrations. ACT ended with training loss 0.066 and returned finite 16-value actions on recorded inputs.

The two metrics use different objectives and cannot rank the policies. This run has no independent test split. A task success rate would require a separate set of counted closed-loop trials. The [demo](../README.md) illustrates the task.

GR00T is Built on NVIDIA Cosmos. See the [model notices and license](MODELS.md#public-inference-checkpoint).
