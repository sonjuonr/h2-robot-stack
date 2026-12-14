# Coffee bottle into box: GR00T data preparation (2026-12-04)

For the current 127-episode model see the [three-camera run](ALL_3CAM_RUN.md) and [GB300 setup](../../docs/MODELS.md#gr00t-on-gb300). This earlier preparation used 39 episodes.

The local dataset is `../datasets/coffee_box_gr00t_3cam/`. It is GR00T-flavored LeRobot v2.1, with `meta/modality.json`, `meta/stats.json`, and `meta/relative_stats.json`. The intermediate LeRobot v3.0 dataset is preserved at `../datasets/coffee_box_gr00t_3cam_v3.0/`. Neither dataset was uploaded.

| Item | Value |
|---|---|
| Source | `/media/quanlong/thinkplus/h2_data/coffee_into_box_20261201` |
| Episodes | 39 formal successes; 14 failures and the `episode_0001` debug recording excluded |
| Frames | 11,363 at 30 Hz |
| Video inputs | `head_left`, `wrist_left`, `wrist_right`; each 320×320 RGB with letterboxing |
| State | 16 floats: 7 left arm angles, 7 right arm angles, 2 measured grasp values |
| Action | 16 floats: 14 absolute arm target angles, 2 grasp commands |
| Language | `Place the coffee bottle into the box.` (one instruction for every episode) |
| Split | Same episode identities as ACT: 32 train / 7 validation, saved in `meta/split.json` |
| Excluded from GR00T inputs | Head-right camera, tactile, hand's 44 raw joint angles, velocities, torques, XR data |

`h2_sharpa_config.py` registers the `NEW_EMBODIMENT` modality configuration for GR00T N1.7. It uses the current RGB/state observation and a 16-step action horizon; arm actions are converted from the stored absolute targets to relative joint actions by GR00T, while grasp actions remain absolute. Change the horizon only together with regeneration of `meta/relative_stats.json`.

## Processing and checks

1. Ran `convert_to_lerobot.py` on the raw recordings with `--cameras head_left,wrist_left,wrist_right --image-size 320 --no-tactile --vcodec h264` to create LeRobot v3.0.
2. Converted v3.0 to v2.1 with NVIDIA's `convert_v3_to_v2.py`, pinned to Isaac-GR00T commit `708617f5716c63fc0a327391492ea2b91977ae90`. The Apache-2.0 source copy is at `vendor/scripts/lerobot_conversion/convert_v3_to_v2.py`.
3. Ran `finalize_dataset.py`: checked episode/task/state/action metadata and all parquet rows, trimmed one extra end frame from each of 114 video segments produced by NVIDIA's stream-copy cut, then fully decoded all 117 segments and checked that every video length equals its parquet length. The results are in `../datasets/coffee_box_gr00t_3cam/PREP_REPORT.json`.
4. Compared the first and last decoded frame of every v2.1 segment against the corresponding concatenated v3.0 video frames: all 234 boundary comparisons were identical.
5. Ran NVIDIA's `gr00t/data/stats.py` from the same pinned commit with `h2_sharpa_config.py`; `relative_stats.json` contains `(16, 7)` arrays for both arms. Its `LeRobotEpisodeLoader` loaded all 39 episodes and read the expected language, state, and action columns from episode 0.

The installed LeRobot 0.4.4 reader rejects v2.1 by design. Use NVIDIA's GR00T loader for this dataset, or the preserved v3.0 copy for LeRobot 0.4.4. Full GR00T video loading requires the training environment's TorchCodec and FFmpeg runtime; local video integrity was checked with OpenCV decoding.

The data is prepared for GR00T training; no GR00T fine-tuning run has been started here.
