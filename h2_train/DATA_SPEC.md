# H2 + Sharpa 采集数据规格（2026-11-26）

用途：Cosmos3-Edge post-train + ACT 基线。训练好的 policy 在 GB300 上跑，观测从 5G 上行传过去（见 twin 协议）。
因此除了训练要用的字段，还要把**时间信息**记全，后面算延迟要用。

## 任务与采集协议

| 项 | 约定 |
|---|---|
| 任务 | 把瓶子放进碗里（language instruction 固定一句：`put the bottle in the bowl`） |
| 初始姿态 | 每条都从同一个 home 姿态开始（胸前曲臂，`--collect` 自动回位，开录前要求操作者的手和机器人的手对齐） |
| 结束 | 瓶子立在碗里、手已经松开、手臂离开瓶子，按 **A** 存成功；失败按 **B**（也保存，标记为 fail，默认不进训练） |
| 扰动 | 大约 30% 的条目中途推一下瓶子/碗，推的瞬间按 **左手 X** 打标记。必须让 policy 看到“被推之后怎么恢复” |
| 多样性 | 瓶子起点在桌上用胶带标 3×3 个点、碗 2–3 个点，轮换着摆；每 20 条换一次顺序。光照和桌子位置先固定 |
| 头部 | **整套数据的头部角度一致**：低头 35°（`--head-pose 35,0`）。采集模式下头锁定，摇杆调不了 |
| 机器人状态 | 站立模式 FSM 4：下半身由宇树控制器保持站立，双臂和头走 `rt/arm_sdk`。保护绳一直挂着。退出时手臂停在停靠姿态（肩外展 25°），按 Enter 才交还控制权 |
| 时长 | 每条 ≤ 60 s；超过 90 s 的一般是失败 |
| 数量 | pilot 30–50 条 → 用 ACT 检查 → 正式 150–250 条（含扰动） |

## 每一帧记录的字段（30 Hz，`data.json` 里每个 item）

| 字段 | 维度 | 来源 | 用途 |
|---|---|---|---|
| `colors.color_0/1` | 640×360 ×2 | 头部双目左/右眼（Thor Argus） | 训练图像（头部左眼为主视角） |
| `colors.color_2/3` | 640×512 ×2 | 左/右手腕鱼眼（Thor V4L2，`--wrist`） | 训练图像（抓取细节） |
| `states.left_arm/right_arm.qpos` | 7+7 | lowstate 实测 | `observation.state` 前 14 维 |
| `states.*_arm.qvel` / `torque` | 7+7 | lowstate dq / tau_est | 辅助（接触、碰撞分析） |
| `states.left_ee/right_ee.qpos` | 22+22 | Sharpa 实测关节角（Thor 手服务器回传） | 投影成 1 维实测 grasp → `observation.state` 后 2 维 |
| `states.body.qpos` | 2 | 头 pitch/yaw 实测 | 检查头角度一致 |
| `actions.*_arm.qpos` | 7+7 | 发给控制器的目标（IK 解，开头 0.6 s 从 home 平滑过渡） | `action` 前 14 维 |
| `actions.*_ee.qpos` | 1+1 | 扳机 → grasp 指令 [0,1] | `action` 后 2 维 |
| `arm_cmd_sent` | 14 | 经过限速/lead cap 之后真正下发的位置 | 分析跟踪误差 |
| `arm_ik` | 14 | 原始 IK 解 | 同上 |
| `xr` | — | 头显头/双腕位姿、扳机值、ready | 以后要换末端空间的动作时用 |
| `t` | 1 | 控制循环开始时刻（wall clock） | 重采样到固定频率；算延迟 |
| `t_lowstate` | 1 | 最近一条 lowstate 的接收时刻 | 状态的新鲜度 |
| `img_fps` | 3 | 三路相机的接收帧率 | 掉帧检查 |
| `hand_server_alive` | 1 | 手服务器 0.5 s 内有回复 | 掉线检查 |
| `tactile` | — | 每只手最新触觉帧的 Thor 时间、序号、到 PC2 时已过去多久（`--tactile`） | 对齐、掉线检查 |
| `tactile_file` → `tactile/<帧号>.npz` | 10 个指尖 | Sharpa 指尖触觉：每个指尖的六维力 F6（Fx Fy Fz Tx Ty Tz），以及 SDK 给的形变图等；`--tactile-raw` 时还有原始指尖图像。key 形如 `left_ch5_f6` | 后续触觉项目；F6 也会进 LeRobot 的 `aux.tactile_f6` |

## 每条 episode 的 `meta.json`

`label`（success / fail）、`events`（扰动标记：帧号 + 时刻）、`start_time / end_time / duration_s`、`num_frames`、
`align_err`（开录时手对齐的误差）、`forced_start`、`home_q`、`operator`、`station`、`scene`、`camera_config`、`frequency`。
丢弃的条目会直接删掉，编号复用。

## 转成 LeRobot v3 后的布局（`convert_to_lerobot.py`）

| key | shape | 说明 |
|---|---|---|
| `observation.images.head_left/head_right` | 3×360×640 | AV1 视频 |
| `observation.images.wrist_left/wrist_right` | 3×512×640 | AV1 视频 |
| `observation.state` | 16 | 14 个臂关节（rad）+ 左/右实测 grasp |
| `action` | 16 | 14 个臂关节目标（rad，绝对值）+ 左/右 grasp 指令 |
| `aux.*` | — | 关节速度、力矩、44 个手关节、头、实际下发命令。不会被 policy 当作输入 |
| `aux.tactile_f6` | 60 | 10 个指尖 × F6，顺序为左手 ch5–9、右手 ch0–4；没有触觉的帧填 NaN。形变图等触觉图像只保留在原始 npz 里 |
| `meta/h2_episodes.jsonl` | — | 每条的 label、扰动帧号（已经映射到输出帧号）、原始帧号映射 `raw_index`、wall time `t_wall` |

policy 只看到 4 路图像、`observation.state` 和 `action`。LeRobot 会把所有 `observation.*` / `action.*` 开头的 key
都当成输入或输出，所以辅助量统一放在 `aux.*` 下。

## 存储

全部写到 PC2 上挂载的移动硬盘（`--task-dir /mnt/h2data/h2_data`）。目录如果在系统盘上（硬盘没挂好），程序会拒绝开录。

## 已知限制

- 触觉的字段名、尺寸、能跑的频率要等明天 probe 之后才知道。channel 和手指的对应关系没验证（SDK 头文件和 ROS 示例说法不一样），所以先只按 channel 号记录。F6 没有做 tare，可能带偏置。

- 图像没有采集时间戳，只知道控制循环取图的时刻。相机到 PC2 的延迟大约是几十 ms，具体多少没量过。
- 手腕相机：`/dev/video3` 是左手，`/dev/video2` 是右手（2026-11-26 遮挡测试确认，已设为默认）。
- 数据量：4 路 JPEG（质量 95）一帧约 0.2–0.3 MB，30 Hz 下一分钟约 0.4–0.5 GB；200 条 ≈ 60–100 GB，再加上触觉（F6 + 形变图量很小；如果开了 RAW 图像，量可能会翻倍）。
