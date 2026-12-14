# h2_train

当前三相机版本使用 127 条演示。请先看[克隆与启动说明](../README.md)、[模型加载](../docs/MODELS.md)和[数据位置](../docs/STORAGE.md)。训练脚本分别为 [ACT](run_act_all127_gb300.sh) 和 [GR00T](gr00t_prep/run_gr00t_all_3cam_gb300.sh)。[GR00T 训练报告](gr00t_prep/ALL_3CAM_RUN.md)记录了训练集与监测集重叠的情况。

## 早期数据转换与训练记录

把 H2 + Sharpa 遥操数据转成 LeRobot v3（ACT / Cosmos3 训练用）。**整体进展和规划见 [PROGRESS.md](PROGRESS.md)**。字段说明见 [DATA_SPEC.md](DATA_SPEC.md)，
采集流程见 `Humanoid_VR_Teleop/xr_teleoperate/teleop/h2_real/RUNBOOK.md` 的“采集日”一节。

```bash
uv sync                                   # lerobot 0.4.4，和 GB300 cosmos-framework 一致

# 采完马上检查（帧率、最大间隔、缺图、手服务器掉线、扰动标记、grasp 范围）
uv run convert_to_lerobot.py inspect ~/h2_data/bottle_bowl

# 转换（默认只要 success；--fps 15 可以降一半）
uv run convert_to_lerobot.py convert ~/h2_data/bottle_bowl --out ~/h2_lerobot/bottle_v1 --repo-id parclab/h2_bottle_v1
```

- 原始数据在 PC2 的 `~/h2_data/<task-name>/episode_XXXX/`，用 `rsync -az -e "ssh -J unitree@10.1.100.213" unitree@192.168.123.162:h2_data/ ~/h2_data/` 拉回 parklab。
- 读视频需要 torchcodec + 系统 FFmpeg 动态库（4–8 版本）。parklab 上没有这些库，所以要用 `LeRobotDataset(..., video_backend="pyav")`。训练机（5090 / GB300）上记得确认一下。
- 测试：`~/micromamba/envs/tv/bin/python tests/make_fake_raw.py /tmp/fake/bottle --episodes 4`，生成 4 条假数据，然后对它跑 inspect / convert。

## Coffee into box：ACT 首轮训练（2026-12-02）

训练参数、源码入口和真机运行/键盘 HOLD 操作见 [ACT_RUN_GUIDE.md](ACT_RUN_GUIDE.md)。

- 原始数据：`/media/quanlong/thinkplus/h2_data/coffee_into_box_20261201`。只用正式成功轨迹；排除失败轨迹和 `episode_0001` 调试轨迹，共 39 条。
- 数据集：`datasets/coffee_box_act_v1`，30 Hz，11,363 帧，`head_left` 和 `wrist_left` 两路 320×320 图像，16 维状态和动作。此轮不使用触觉。
- 原始公开版：[quanlongzhao/h2-coffee-box](https://huggingface.co/datasets/quanlongzhao/h2-coffee-box)，首版标签 `v0.1.0`，采用 CC BY 4.0；发布包在 `hf_release/record39_tactile_v0.1.0/`。包含正式 39 条成功原始记录、四路相机和逐帧原始触觉 NPZ；各路相机中可能出现人脸的区域已遮挡。此处的 ACT 两路数据集是另行生成的训练子集。
- 划分：`runs/coffee_box_act_20261202/split.json`，32 条训练、7 条留出验证。
- 训练机：GB300 的 GPU 1。`run_act_gb300.sh` 是远端训练命令，LeRobot 0.4.4 的 ACT，ResNet18 ImageNet 初始化视觉骨干，ACT 主体从随机权重训练。10,000 步，batch 16，action chunk 30 帧，每次执行 5 帧。
- 远端输出：`/data/h2_act/runs/coffee_box_act_20261202/`，包含 `train.log`、`train/checkpoints/` 和 `tensorboard/`。每 2,000 步保存一次检查点。
- 训练已完成，实测约 9 分钟。按实际执行的前 5 帧留出集推理动作 L1 选定 10,000 步；模型在 `runs/coffee_box_act_20261202/best_model/`，各检查点和简单基线指标见 `runs/coffee_box_act_20261202/RUN_REPORT.md`。
- TensorBoard 在远端 `127.0.0.1:6006` 运行，训练机隧道可用时本机打开 `http://127.0.0.1:6006/`。如需重新建立隧道：

```bash
ssh -fN -S /home/quanlong/.ssh/cm-gb300 -o BatchMode=yes -o ExitOnForwardFailure=yes \
  -L 6006:127.0.0.1:6006 parclab@100.68.14.12
```

留出集的离线误差由 `eval_act_offline.py` 计算并写进同一个 TensorBoard。误差只能说明模仿拟合程度；实际 pick-and-place 成功率仍需要机器人回放验证。
