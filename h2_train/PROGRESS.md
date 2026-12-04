# H2 + Sharpa 训练与采集：进展和规划

最后更新：2026-11-27。操作步骤以 RUNBOOK 为准（`Humanoid_VR_Teleop/xr_teleoperate/teleop/h2_real/RUNBOOK.md` 的“采集日”一节），字段说明见 [DATA_SPEC.md](DATA_SPEC.md)。

## 1. 目标

- 在真机上用遥操采集“把瓶子放进碗里”的演示数据，其中要包含被推之后恢复的条目。
- 用这些数据训练 policy：主线是 **Cosmos3-Edge**（GB300 上 post-train），对照是 **ACT** 基线（5090 或 parklab 上训练）。
- 训练出的 policy 在 GB300 上推理，观测经过 5G 上行。论文要研究的是网络延迟让动作变旧、进而影响任务结果（见数字孪生协议）。所以采集时除了训练要用的字段，**时间戳也要记全**。

## 2. 已经定下来的事

| 项目 | 决定 | 时间 |
|---|---|---|
| 谁执行 twin 实验里的 4 个动作 | 训练出的 policy，不是遥操 | 11-25 |
| 模型 | Cosmos3-Edge 加 ACT 基线；有几台 5090 服务器可以用 | 11-25 |
| 手的动作 | 每只手 1 维 grasp（扳机）；状态里仍然记录 22 个关节角 | 11-25 |
| 数据来源 | 这一批只采真机，不采仿真 | 11-25 |
| 机器人状态 | **站立模式，FSM 4（StandUp）**。下半身交给宇树控制器，上半身（双臂 + 头）走 `rt/arm_sdk` 由我们控制。不用悬空调试模式（悬空时手臂一动身体就晃） | 11-26 |
| 初始姿态 | **A 姿态**：肩前屈 20°、外展 11°、内旋 11°，肘抬起 23°，手腕关节 0°（手在肩下约 9 cm、身前约 28 cm） | 11-26 |
| 头部 | 固定低头 **35°**、不左右转；采集模式下锁定，摇杆调不了 | 11-26 |
| 手腕相机 | `/dev/video3` = **左手**，`/dev/video2` = **右手**（遮挡测试确认） | 11-26 |
| 触觉 | 录：每个指尖的 F6、接触点、分布力场、形变图。RAW 原始图默认不录（USB 2.0 带宽不够） | 11-26 |
| 存储 | 存在你的 thinkplus 1TB 移动硬盘上，挂载到 PC2 的 `/mnt/h2data`，数据放在 `h2_data/<任务>_r<轮次>/` 下。盘上你的其他文件不动 | 11-26 |
| 退出时 | 手臂先移到**停靠姿态**（宇树默认姿态 + 肩外展 25°）并保持，按 Enter 才交还控制权 | 11-26 |
| 分工 | 你戴 PICO 遥操；助手开关机器人、拿急停、按键、复位物体 | 11-26 |

## 3. 进展

### 2026-12-01 16:11 换电池前交还与失联

- 用户请求退出遥操换电池；CMD_STOP 成功，16:10:26 双臂到停靠位，采集写入关闭，PC2 执行 sync 完成。数据截至 episode_0054。
- 用户明确确认已吊起承重后，向 parked 提示对应 FIFO 写入 Enter。16:11:08 日志确认 arm_sdk weight 0.00、DisableArmSDK -> 0、Finally exiting program。
- 随后尝试连接 PC2 执行 Damp 时，SSH 在 banner 阶段超时，没有拿到 SetFsmId 或读回结果。Thor LAN 报 No route to host，Tailscale 连接超时。**Damp 未确认，数据盘未卸载，相机服务未确认停止。** 已询问现场是否提前关机/取下电池，等待答复。
- 手部服务此前 15:48:01 因 right feedback stale for 0.36s 保护退出，15:48:02/03 两手 motors disabled (verified)。16:02 检查手服务未运行，两手 IP 恢复 ping；尚未重新使能。

### 2026-12-01 15:29 采集中断与恢复

- 原 LAN SSH 会话报 `Timeout, server 192.168.123.162 not responding`；PC2 遥操进程和 8012/8090 服务退出。Thor 相机仍在运行，手服务在 15:17:49 记录 command stream lost / holding pose。SSH 断开导致退出是当前推断。
- 通过 Thor Tailscale `100.94.6.9` 可访问 PC2；只读确认 FSM `(0, 4)`，移动盘 `/mnt/h2data` 正常。用户确认站稳、保护绳挂着、助手守急停、双手空。
- 恢复原任务 `coffee_into_box_20261201`，启动时识别已有 26 条，回 A 后状态 home/READY。没有新建任务或覆盖旧 episode；0001 为调试样本，原 sidecar 标记不计入正式目标。
- PC2 当前主进程 PID 14691，脱离 SSH 会话运行；日志 `/tmp/h2_collect_recovery_20261201.log`，PID 文件 `/tmp/h2_collect_recovery_20261201.pid`。stdin 为保持打开的 FIFO `/tmp/h2_collect_20261201.stdin`，正常退出仍须先 CMD_STOP 停靠，再按 RUNBOOK 确认吊起承重后交还；禁止提前写 FIFO 换行，禁止直接杀进程。
- parklab 头显隧道改用 `THOR=unitree@100.94.6.9`，日志 `/tmp/h2_pico_tailscale_20261201.log`。PICO USB reverse 8012，页面仍是 `https://localhost:8012/?ws=wss://localhost:8012`。
- 以上恢复只保证进程不随 SSH 退出；头显网络中断仍会影响画面和遥操，不能因此视为可继续采集。

### 已在真机上验证（11-26）

- **站立模式**：开机时悬空 → Damp（1）→ StandUp（4），没有急停。宇树官方的 arm_sdk 示例在悬空和着地两种情况下都完整跑完。我们改写的 `arm_sdk_check.py`（从两侧落、头不动）也跑通了。
- **相机**：头部双目和左右手腕三路，每个相机单独一条 pipeline、按顺序启动，都在约 30 fps。
- **触觉**：左右手 10 个指尖，每个通道 30 帧/秒，不丢帧。Thor 经 TCP 推到 parklab 实测 6 MB/s，传输后的数据逐位一致。
- **移动硬盘**：持续写入 35 MB/s，约 120 帧/秒；录制只需要 30 帧/秒。
- **环境**：PC2 上 h2tele 环境的依赖都能导入，H2 IK 能正常运行。

### 只在仿真或假机器人上验证过（还没在真机上跑）

- `--collect` 采集流程：对齐门、录制、保存/丢弃、自动回 A、手机遥控网页、语音提示、头显状态叠加。
- 站立模式下的采集程序：权重 1.5 s 平滑交接；腿和腰一条指令都不发；启动时从两侧移到 A；退出时从两侧移到停靠姿态再交还。
- 每帧一个触觉 npz → 转换脚本 → LeRobot v3（`aux.tactile_f6`）。
- 转换脚本 `convert_to_lerobot.py`：用 LeRobot 0.4.4 读回来，ACT 那种 50 步动作块能正常加载。

### 还没做

- **真机试采第一条（r0）**：下一步就做。
- 摆放清单功能：手机念出下一条瓶子和碗放哪、这条要不要推。
- Cosmos 的 H2 数据类和单卡训练配置，以及在 GB300 上跑 dryrun。
- 5090 上的 ACT 训练环境（服务器地址还没给）。
- policy 上真机执行的程序：GB300 推理，通过 5G 下发动作。

## 4. 踩过的坑（以后注意）

1. **起立**：开机后没悬空，就直接用程序发 `SetFsmId(4)`，机器人一直报 "emergency stop triggered, please restart"，只能重启。正确做法是**先悬空**，再 Damp（1）→ StandUp（4）。以后只有在你明确要求、机器人悬空、助手拿着急停时，才用程序切换状态。
2. **手腕相机撞身体**：宇树在状态 4 下的默认手臂姿态是肩后摆 16°、外展 10°、肘 58°。这个姿态**本身就会让两侧相机压在髋关节罩上**，见 `h2_real/camera_contact_pose.json` / `.jpg`。官方示例停在零位后交还控制权，手臂会往后甩撞上身体。我们的做法：
   - 所有回落都从两侧走：先张开肩，再动其他关节，最后收回肩。
   - 退出时停在停靠姿态（肩外展 25°，离髋部约 8.6 cm），按 Enter 才交还。
   - **交还那一下仍然会轻碰**，彻底解决要改相机安装。如果要改，最好在正式采数据之前改，否则前后数据的手腕视角不一致。
3. **相机 pipeline**：头部（Argus）和手腕（V4L2）放在同一个 GStreamer pipeline 里，启动时会卡死，必须分开。
4. **每次断电重启后要重做**（都要输 sudo 密码）：
   - Thor：加载相机驱动、用 NITO 方式重启 nvargus、加两个 `.240` 触觉地址
   - PC2：挂载移动硬盘
5. **Thor 上的 cv2 坏了**（被 `~/.local` 里的 numpy 2.5 弄坏），Thor 上的脚本不要用 cv2。
6. **sudo 和 SSH 是两回事**：PC2 用 SSH 登录不需要密码（密钥），但 sudo 要输 unitree 账户的密码。

## 5. 采集规划

| 轮次 | 数量 | 内容 | 结束后做什么 |
|---|---|---|---|
| **r0 试采** | 3 条 | 随便摆 | 拷回 parklab，inspect + 转换 + ACT 跑几分钟，确认整条链路没问题 |
| **r1 pilot** | 30 条 | 瓶子 3×3 个位置 × 碗 2 个位置 = 18 种摆法，每种至少一条，不推 | 训 ACT，检查数据质量 |
| **r2 正式** | 约 150 条 | 18 种摆法轮流来，约 30% 要推（推的瞬间在手机上点“标记扰动”） | 训 ACT + Cosmos，上真机测 |
| **r3 补数据** | 50–100 条 | 专门补 policy 失败的位置和情况 | — |

- **一条做完到下一条**：成功按右手 A / 失败按右手 B → 自动保存并回到 A → 助手复位物体 → 按右手 A → 对齐后自动开录。
- **进入下一轮**：退出采集程序，把 `--task-name` 改成 `..._r2`，再重新启动。
- 速度：两人配合，一小时约 25–30 条。
- 桌上用胶带贴出 3×3 的瓶子位置和 2 个碗的位置；光照和桌子位置先固定不变。

## 6. 训练规划

| 模型 | 放在哪里训 | 数据 | 备注 |
|---|---|---|---|
| ACT | 5090（地址未给），或者先用 parklab | LeRobot v3：`observation.state`（16）+ `action`（16）+ 4 路图像 | 先用 r0/r1 验证数据能不能学 |
| Cosmos3-Edge | GB300（单卡 256 GB，和 5G broker 共用 GPU 1，要排时间） | 同上，要写 H2 数据类 | 从 Edge-Policy-DROID 热启动，动作头重新初始化；参考 `action_policy_droid_nano` 配方，global batch 从 2048 降到 64–256 |

评估分三层：离线动作误差 → 真机有线链路（不加信道）成功率 → 5G 下各种信道条件（ideal / fixed-SNR / TDL / 射线追踪 twin）对比。

## 7. 文件在哪里

| 文件 | 作用 |
|---|---|
| `Humanoid_VR_Teleop/xr_teleoperate/teleop/teleop_hand_and_arm.py` | 遥操和采集主程序（`--collect --motion --tactile`） |
| `.../teleop/utils/collect_session.py` | 采集状态机、手机遥控网页、语音提示、头显叠加、硬盘检查 |
| `.../teleop/utils/tactile_client.py`、`h2_real/tactile_wire.py` | 触觉：PC2 接收端、传输格式、SDK 帧解析 |
| `.../teleop/robot_control/robot_arm.py` | H2 手臂控制：arm_sdk、从两侧绕的路线、停靠姿态 |
| `.../teleop/h2_real/thor_head_cam_server.py` | Thor 相机服务器（`--wrist`） |
| `.../teleop/h2_real/thor_sharpa_hand_server.py` | Thor 手部服务器（`--tactile`） |
| `.../teleop/h2_real/arm_sdk_check.py` | 站立模式手臂测试（替代官方示例） |
| `.../teleop/h2_real/sharpa_tactile_probe.py` | 只读触觉探测 |
| `.../teleop/h2_real/go_home.py` | 单独让手臂回 home 或零位 |
| `.../teleop/h2_real/camera_contact_pose.{json,jpg}` | 相机碰到髋部时的关节记录 |
| `.../teleop/h2_real/RUNBOOK.md` | 操作步骤 |
| `h2_train/convert_to_lerobot.py` | 原始数据 → LeRobot v3（`inspect` / `convert`） |
| `h2_train/DATA_SPEC.md` | 采集字段和协议 |
| `h2_train/tests/make_fake_raw.py` | 生成假数据，用来测试转换脚本 |

代码改动都在 `Humanoid_VR_Teleop` 的 `h2-sharpa` 分支上，**还没提交**。
