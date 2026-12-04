# Coffee into box ACT：源码、参数与运行

## 黄色盒子

可以换，但当前模型的 39 条成功演示都来自白盒子场景，训练配置的 `dataset.image_transforms.enable=false`。黄色盒子是颜色分布变化，模型成功率未经验证。先在同尺寸、同位置、同光照的黄色盒子上做少量有人看护的测试；若抓取/放置偏差明显，补采黄色盒子示范并重训。不要把离线 L1=0.2407 当成真机成功率。

## 训练源码有几份

只有 **1 套 ACT 训练**：

1. `convert_to_lerobot.py`：原始遥操记录转 LeRobot v3，生成两路 RGB 图像、16 维状态与 16 维动作。
2. `run_act_gb300.sh`：训练启动命令和显式参数；在 GB300 GPU 1 上调用下一文件。
3. `train_act_tensorboard.py`：调用 LeRobot 0.4.4 的 `lerobot_train.main`，把训练指标写到 TensorBoard。ACT 模型/训练循环在本机 `.venv/lib/python3.12/site-packages/lerobot/policies/act/modeling_act.py`、`.venv/lib/python3.12/site-packages/lerobot/scripts/lerobot_train.py`。
4. `eval_act_offline.py`：留出集离线评估，不训练。

该次运行的完整展开参数在 `runs/coffee_box_act_20261202/best_model/train_config.json`；模型结构在同目录 `config.json`；划分在 `runs/coffee_box_act_20261202/split.json`。

关键值：30 Hz；头左目与左腕各 320×320；状态=双臂 14 关节实际角度+两手抓握进度；动作=双臂 14 关节目标+两手抓握目标；ACT chunk 30 帧、每次执行 5 帧；batch 16、10,000 步、AdamW 1e-5、权重衰减 1e-4、梯度裁剪 10、seed 1000。视觉骨干 ResNet18 ImageNet 权重，其余 ACT 权重从随机初始化；Transformer 宽度 512、8 头、编码器 4 层、解码器 1 层，VAE latent 32、KL 权重 10、dropout 0.1。没有图像增强、AMP、训练中环境评估。32 条训练、7 条留出；按实际执行前 5 帧的留出动作 L1 选 10,000 步的 `best_model`。

## 运行文件

- GPU 推理端：`serve_act_policy.py`，加载 `best_model`，用保存的预处理和后处理把动作还原为弧度/抓握值。
- PC2 真机端：`../Humanoid_VR_Teleop/xr_teleoperate/teleop/h2_real/run_act_policy.py`。
- Thor 手部端：`../Humanoid_VR_Teleop/xr_teleoperate/teleop/h2_real/thor_sharpa_hand_server.py`，增加 `hold=true` 测量位置锁存，电机保持使能。

先按 `Humanoid_VR_Teleop/xr_teleoperate/teleop/h2_real/RUNBOOK.md` 的站立模式步骤启动 H2、Thor 相机及手部服务。机器人必须在 FSM 4/703，保护绳和实体急停就位。不要同时运行遥操或其他臂控制程序。`run_act_policy.py` **不会**调用起立或 Damp。

本机 parklab（已用本地 GPU 验证模型加载和通信）：

```bash
cd /home/quanlong/Desktop/robot_cam_shots/h2_train
uv run python -u serve_act_policy.py --bind tcp://127.0.0.1:47020
```

如果 PC2 不能直连 parklab，再在 parklab 的另一个终端建立反向 SSH 隧道（PC2 的端口会指回 parklab）：

```bash
ssh -N -J unitree@10.1.100.213 -R 47020:127.0.0.1:47020 unitree@192.168.123.162
```

机器人网络恢复后，先在 parklab 部署 PC2/Thor 代码（会复制新运行文件和手部服务器）：

```bash
cd /home/quanlong/Desktop/robot_cam_shots/Humanoid_VR_Teleop/xr_teleoperate
THOR=unitree@10.1.100.213 bash teleop/h2_real/deploy.sh
```

PC2 终端：

```bash
cd ~/h2_teleop/xr_teleoperate/teleop
python -u h2_real/run_act_policy.py --server tcp://127.0.0.1:47020
```

启动后自动进入训练时的 A 准备姿态（双臂抬起、手指张开），头固定到 35°/0°。按 `r` 开始策略。默认无运行时长上限，由操作者按 **空格**、`s` 或 `Ctrl-C` 锁存 HOLD；也可用 `--max-run-seconds N` 单独设置时长上限。HOLD 时手臂目标切到当前测量位置，Thor 手部冻结在当前测量关节位置，电机持续使能；不会自动恢复策略。反馈过期、缺图、动作迟到、关节越界或跟踪误差仍会触发 HOLD。HOLD 后按 `x` 才会沿侧边路径停靠并交还 arm_sdk；交还后宇树默认姿态可能使腕部相机接触髋罩。

键盘和网页 HOLD 是软件停止，依赖 PC2 程序、DDS、Thor 手部服务和网络正常运行；实体急停仍由现场人员掌握。
