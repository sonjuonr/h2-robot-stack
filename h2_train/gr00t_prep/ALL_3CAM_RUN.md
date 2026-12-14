# H2 coffee bottle into box: all-data GR00T N1.7 run

The source is 127 successful H2 recordings: 39 `coffee_into_box_20261201`, 50 `groot_colelction_1`, 19 `ramdom_pick_and_place`, and 19 `right_hand_pick_and_place`. The language instruction is `Place the coffee bottle into the box.` for every episode, including right-hand and varied-location grasps. The model receives three 320×320 RGB views (`head_left`, `wrist_left`, `wrist_right`), 14 arm joint angles, and two measured grasp values; its 16-step action chunk contains 14 arm targets and two grasp commands. The 127-episode training dataset contains 39,454 frames at 30 Hz.

We trained on **all 127 episodes** and randomly selected **25 of the same episodes** for monitoring. `../datasets/coffee_box_all_3cam/meta/split.json` records the random seed (`20261204`), indices, and original source names. The 25-episode validation copy contains 8 original coffee, 10 normal, 4 varied-location, and 3 right-hand trajectories, for 8,056 frames. Its episodes overlap the training dataset in full, so its open-loop error measures fit on seen demonstrations, not performance on unseen episodes. All 19 right-hand trajectories are in training.

The source episode `right_hand_pick_and_place/episode_0006` is labeled successful but has no right-hand grasp command or measured closure. Training included it. The monitoring sample did not. Review this label before any later data curation.

The local LeRobot v3.0 dataset is `../datasets/coffee_box_all_3cam_v3.0`; the pinned NVIDIA converter produced the v2.1 dataset `../datasets/coffee_box_all_3cam`. The prepared train and validation copies are `coffee_box_all127_train_3cam_v2` and `coffee_box_all127_val_3cam_v2`. All 381 training camera segments were fully decoded and checked against their parquet episode lengths. NVIDIA's `LeRobotEpisodeLoader` was used to verify the datasets and modality fields on the GB300.

The GB300 checkout is `/data/h2_gr00t/gr00t_prep/vendor/Isaac-GR00T` at official commit `708617f5716c63fc0a327391492ea2b91977ae90`. The launcher is `/data/h2_gr00t/gr00t_prep/run_gr00t_all_3cam_gb300.sh`, and its output directory is `/data/h2_gr00t/runs/coffee_box_gr00t_n17_all127_3cam_20261204`. It uses the official new-embodiment example's 2,000 steps, global batch 32, checkpoint interval 2,000, four data workers, and color jitter. W&B logs locally in offline mode. The launcher selects GPU 1 and preloads the host's CUDA 12.9 NVRTC, which was necessary for PyTorch to run on this GB300.

The 2,000 optimizer steps completed successfully in 744.95 seconds. The final checkpoint is `/data/h2_gr00t/runs/coffee_box_gr00t_n17_all127_3cam_20261204/checkpoint-2000` on the GB300. `evaluate_heldout.py` loaded its three weight shards and evaluated all 25 selected episodes. The remote report is `/data/h2_gr00t/runs/coffee_box_gr00t_n17_all127_3cam_20261204/eval_val25_seen/metrics.json`; a local copy is in `../runs/coffee_box_gr00t_n17_all127_3cam_20261204/eval_val25_seen/metrics.json`.

| Evaluation group | Episodes | Mean action MSE | Mean action MAE |
|---|---:|---:|---:|
| Original coffee | 8 | 0.004867 | 0.027531 |
| Normal grasp | 10 | 0.002990 | 0.021945 |
| Varied-location grasp | 4 | 0.004000 | 0.023411 |
| Right-hand grasp | 3 | 0.004859 | 0.024440 |
| All selected | 25 | 0.003977 | 0.024266 |

These are mean per-trajectory unnormalized action errors from open-loop replay. They do not establish robot success; that requires a supervised closed-loop rollout. Since every evaluation trajectory was used for training, the values do not measure generalization to unseen episodes.
