# H2 Plus 真机摇操 runbook（PICO controller，双臂 + Sharpa 扳机抓握）

> **2026-11-27：采集请直接看文末的“采集日（站立模式）”一节。** 下面前半部分是 11-23/24 写的悬空调试模式遥操说明，留作参考。

- Arms: H2_ArmIK and DDS, as before.
- Hands (optional, `--ee sharpa`): the controller trigger sets a grasp value g in [0, 1] per hand.
  - The Thor-side `thor_sharpa_hand_server.py` maps it to g × the guide's tested conservative close pose.
  - Without `--ee` the program doesn't touch the hands.

```
PICO (USB) --adb reverse 8012--> parklab --ssh -L 8012 (via Thor)--> PC2:8012  televuer (controller pose)
                                                                     PC2       teleop_hand_and_arm.py
                                                                               └─ DDS eth0 -> PC1 rt/lowcmd (arms)
Thor 192.168.123.163:60000/55555  thor_head_cam_server.py (head stereo JPEG) --ZMQ--> PC2 -> televuer -> PICO
Thor 192.168.123.163:47010/udp    thor_sharpa_hand_server.py <--grasp g / joint state-- PC2 Sharpa_Controller_ctrl
```

Code: `~/h2_teleop` on PC2 (conda env `h2tele`) and `~/h2_teleop` on Thor (`venv`).
To redeploy after a change, run `teleop/h2_real/deploy.sh` on parklab.

## ⚠️ Before the first real run

1. **Debug mode drops the locomotion controller.** Without `--motion`, `MotionSwitcher.Enter_Debug_Mode()` releases Unitree's motion mode. The script then holds every joint, legs included, at its current pose (legs kp=300).
   - **The H2 must hang on the gantry with its feet off the ground.** Someone must be at the remote / e-stop.
2. Whether `--motion` (rt/arm_sdk, with the robot standing on its own controller) is supported on H2 is **unverified**.
   - The upstream code puts the arm_sdk weight on motor 31 (kNotUsedJoint0).
   - Don't try it until Unitree's H2 docs confirm it.
   - Only `--motion` enables the controller thumbsticks for walking, the A-button exit, and the both-thumbsticks damping stop.
3. For the first run, use `--arm-vel-limit 3`. The upstream default is 20 rad/s, ramping to 30.
4. Press `p` to pause or `q` to exit. Either way, **the arms return to zero first (hanging straight down)**. Make sure nothing is in the way.

5. Hands: `thor_sharpa_hand_server.py` refuses to start in any of these cases:
   - a hand is already enabled
   - the mode is not POSITION/SDK
   - feedback is stale
   - there is an error-level fault
   Warnings, such as `JOINT_LIMIT_EXCEEDED` when the fingers are relaxed, are only printed.
   - The motors are enabled only when the first command arrives, seeded at the current pose.
   - Each joint is limited to 2 rad/s, with speed 0.3 / current 0.3 and collision protection on.
   - If teleop drops, the hands **hold their pose**.
   - Ctrl-C on the server **disables the motors, so the fingers go limp and drop whatever they hold**.
   - Before the first real run, use `--dry-run` (the motors are never enabled) to check the link.

## Steps (3 terminals + hand server)

**T1 Thor: cameras** (the user types sudo):
```bash
ssh unitree@100.94.6.9
cd /tmp && tar xzf ~/YUSHU_4A_AGTH_G2Y_7.1.tar.gz && cd YUSHU_4A_AGTH_G2Y_7.1 && sudo ./load_modules.sh
sudo systemctl stop nvargus-daemon; sudo env NVCAMERA_NITO_PATH=CONFIG setsid nvargus-daemon &
cd ~/h2_teleop && venv/bin/python thor_head_cam_server.py      # add --swap if the eyes are reversed
```

**T1b Thor: Sharpa hand server** (only with `--ee sharpa`; start it before T3):
```bash
ssh unitree@100.94.6.9
cd ~/sharpa-hands/scripts && bash sharpa-python.sh ~/h2_teleop/thor_sharpa_hand_server.py   # add --dry-run for the first time
```

**T2 parklab: PICO tunnel** (WiFi by default, so the PICO can be away from the PC):
```bash
bash teleop/h2_real/pico_tunnel.sh wifi     # PICO on FCCLab WiFi: https://10.1.100.29:8012/?ws=wss://10.1.100.29:8012
bash teleop/h2_real/pico_tunnel.sh usb      # or USB: https://localhost:8012
```
View-only check (no robot control): on PC2, run `python h2_real/xr_view_test.py`, which shows a synthetic L/R test card. Add `--img-server-ip 192.168.123.163` for the real head cameras.

**T3 PC2: teleop:**
```bash
ssh -J unitree@100.94.6.9 unitree@192.168.123.162
conda activate h2tele && cd ~/h2_teleop/xr_teleoperate/teleop
python teleop_hand_and_arm.py --arm H2 --input-mode controller --network-interface eth0 \
  --img-server-ip 192.168.123.163 --arm-vel-limit 3 \
  --ee sharpa            # optional: trigger grasp; add --record for data collection
```
- Open the URL printed by T2 in the PICO browser, enter VR, and hold both controllers.
- **Head (fixed, looking down):**
  - Use the **right thumbstick** to adjust the head: push up to look up, down to look down, left/right to turn. Speed is `--head-speed`, default 20°/s.
  - The range is clipped to pitch -25°…+43° and yaw ±45°.
  - The head can be adjusted before pressing `r` and whenever you're not recording. **It is locked during recording.**
  - The terminal prints the current angle, e.g. `--head-pose 30,0`. Add that to later runs and the head goes straight there.
  - The head is not controlled with `--motion`.
- With your arms at the H2's zero pose (both hanging), press `r` in T3 to start following. `p` pauses, `q` exits.

## Unverified

- The hand server's real motion. It is verified only in --dry-run, PC2<->Thor UDP at 50 Hz and against a mock SDK. Closing speed, grip force (current 0.3) and the hold behavior must be tested on the robot.

- The real head motors (kp 40, 30°/s) and the real thumbstick direction. Verified only against fake DDS.
- H2_ArmIK and H2_ArmController on the real robot: kp/kd, joint directions, zero pose.
- The televuer latency of the PICO -> parklab -> PC2 tunnel.

## 采集日（站立模式 `--collect --motion`，2026-11-27 更新）

进展、决定和规划见 `~/Desktop/robot_cam_shots/h2_train/PROGRESS.md`，字段见 `h2_train/DATA_SPEC.md`。
人员分工：遥操员戴 PICO；助手开关机器人、拿急停、复位物体、用手机遥控网页。

### 0. 开机和起立（每次断电后）
1. 机器人**悬空**开机。
2. 起立：Damp（1）→ StandUp（4）。可以用遥控器，也可以由 Claude 发命令，但必须你明确要求、机器人悬空、助手拿着急停。
   - 用程序时：`LocoClient.SetFsmId(1)`，等 2 s，再 `SetFsmId(4)`。
   - **不要在没悬空时直接起立**，2026-11-26 这样做触发了 emergency stop。
3. 放低龙门架，让双脚踩稳地面。保护绳一直挂着，留一点松弛。
4. 只读确认 FSM 是 4（arm_sdk 只接受 4 或 703）。

### 1. 断电后要重做的 sudo 设置（不会让机器人动）
**Thor**（输 Thor 的密码）：加载相机驱动 + 用 NITO 方式重启 nvargus + 加两个触觉 `.240` 地址
```bash
ssh -t unitree@10.1.100.213 "cd /tmp && tar xzf ~/YUSHU_4A_AGTH_G2Y_7.1.tar.gz && cd YUSHU_4A_AGTH_G2Y_7.1 && sudo ./load_modules.sh && sudo systemctl stop nvargus-daemon && (sudo setsid -f env NVCAMERA_NITO_PATH=CONFIG nvargus-daemon > /tmp/nvargus.log 2>&1 < /dev/null) && sleep 2 && ls /dev/video* && (ping -c2 -W1 192.168.123.240 > /dev/null && echo 'right .240 IN USE' || sudo ip addr add 192.168.123.240/32 dev eth10) && (ping -c2 -W1 192.168.124.240 > /dev/null && echo 'left .240 IN USE' || sudo ip addr add 192.168.124.240/32 dev eth11) && echo THOR_SUDO_OK"
```
**PC2**（输 PC2 unitree 账户的密码）：挂载移动硬盘
```bash
ssh -t -J unitree@10.1.100.213 unitree@192.168.123.162 "sudo mkdir -p /mnt/h2data && sudo mount -t exfat -o uid=1000,gid=1000,umask=022 /dev/sda2 /mnt/h2data && df -h /mnt/h2data"
```
- 盘是你的 thinkplus 1TB（`/dev/sda2`，exFAT）。我们只写 `h2_data/`，你的其他文件不动。
- 现在插在 USB 2.0 口上，实测 35 MB/s，够用。簇大小 128 KB，小文件占用约为实际大小的 2.2 倍。
- 采集程序会检查：数据目录落在系统盘上（硬盘没挂好），或者剩余空间低于 `--min-free-gb`（默认 20 GB），都会**拒绝开录**。
- 拔盘前：`sync && sudo umount /mnt/h2data`。

### 2. 启动服务（都不会让机器人动）
```bash
# Thor 相机：头部双目 + 手腕（video3 = 左手，video2 = 右手，已设为默认）。每个相机单独一条 pipeline，按顺序启动
ssh -t unitree@10.1.100.213 "cd ~/h2_teleop && venv/bin/python -u thor_head_cam_server.py --wrist"
# Thor 手部服务器 + 触觉（TCP :47011）。手指只有收到采集程序的指令才会使能
ssh -t unitree@10.1.100.213 "cd ~/sharpa-hands/scripts && bash sharpa-python.sh ~/h2_teleop/thor_sharpa_hand_server.py --tactile"
# parklab 隧道：PICO 用 8012，手机遥控网页用 8090
cd ~/Desktop/robot_cam_shots/Humanoid_VR_Teleop/xr_teleoperate/teleop && THOR=unitree@10.1.100.213 bash h2_real/pico_tunnel.sh wifi
```
代码改了以后，先在 parklab 跑 `THOR=unitree@10.1.100.213 bash teleop/h2_real/deploy.sh`。它只复制文件；PC2 上的 `home_pose.json` 不会被覆盖。

### 3. （可选）站立模式手臂测试，约 15 秒，手臂会动
```bash
ssh -t -J unitree@10.1.100.213 unitree@192.168.123.162 "source ~/anaconda3/etc/profile.d/conda.sh && conda activate h2tele && cd ~/h2_teleop/xr_teleoperate/teleop && python -u h2_real/arm_sdk_check.py"
```
测试过程：接管（手臂不动）→ 从两侧抬到测试姿态（头不动）→ 从两侧到停靠姿态 → 保持 3 s → 交还。**不要用宇树官方示例**，它交还时手臂会往后甩撞到手腕相机。

### 4. PC2：采集程序（手臂会动）
```bash
ssh -t -J unitree@10.1.100.213 unitree@192.168.123.162
source ~/anaconda3/etc/profile.d/conda.sh && conda activate h2tele && cd ~/h2_teleop/xr_teleoperate/teleop
python teleop_hand_and_arm.py --arm H2 --ee sharpa --input-mode controller --network-interface eth0 \
  --img-server-ip 192.168.123.163 --arm-vel-limit 3 --head-pose 35,0 --headless --motion \
  --record --collect --task-dir /mnt/h2data/h2_data --task-name bottle_bowl_r0 --task-goal "put the bottle in the bowl" \
  --tactile 192.168.123.163:47011 --operator quanlong --station H --scene "trial"
```
- 启动时程序会检查 FSM 是 4 或 703，然后调用 `EnableArmSDK`；不是就拒绝启动。
- `--head-pose` 必须写，采集期间头锁定在这个角度。
- 启动后在这个终端按 **`r`**：权重 1.5 s 平滑接管 → 头慢慢低到 35° → 手臂**从两侧**移到 A 姿态。
- 没人在终端旁边时，可以加 `--ipc`，由 Claude 发 `r` / `q`。
- PICO：`https://10.1.100.29:8012/?ws=wss://10.1.100.29:8012`，只开一个标签页，点“Virtual Reality”。
- 手机遥控网页：`http://10.1.100.29:8090/?t=<token>`。token 存在 PC2 的 `~/.config/h2_collect/token`，固定不变；打开后先点“开启语音”。

### 5. 每一条的流程
1. 语音说“已就绪” → 助手复位物体 → 你按**右手 A**。
2. 把两只手放到机器人手的位置（头显里会显示 `ALIGN L xx cm R xx cm`，手机也会念）。两边都进 6 cm 并保持 0.3 s，自动开录，机器人从 A 平滑接上你的手。
3. 做任务。要推的那条，助手在推的瞬间点手机上的“标记扰动”（或者你按左手 X）。
4. 成功按**右手 A**，失败按**右手 B**，**长按左手 Y 1 秒**是丢弃。保存后自动回到 A，手指张开，然后回到第 1 步。

手机网页上的按钮和手柄按键效果一样，另外还有“跳过对齐直接录”和“把当前姿态设为初始位置”。键盘对应：`a` 开始、`g` 成功、`f` 失败、`x` 丢弃、`m` 标记、`c` 抓 home、`b` 取消。**这些都不是急停。**

### 6. 退出和交还
1. 在终端按 `q`（或者 `--ipc` 模式下由 Claude 发停止）。手臂从两侧移到**停靠姿态**（宇树姿态 + 肩外展 25°，相机离髋部约 8.6 cm）并保持。
2. 准备吊起或者关机时，在终端按 **Enter**（或 Ctrl-C）：头回到宇树的角度 → 权重降到 0 → `DisableArmSDK`。
3. 交还后宇树会把手臂收回默认姿态，**两侧相机会轻碰髋关节罩**（`camera_contact_pose.jpg`）。这一点只能靠以后调整相机安装解决。

### 7. 每采完一轮
```bash
rsync -az -e "ssh -J unitree@10.1.100.213" unitree@192.168.123.162:/mnt/h2data/h2_data/ ~/h2_data/   # 或者把硬盘插到 parklab
cd ~/Desktop/robot_cam_shots/h2_train && uv run convert_to_lerobot.py inspect ~/h2_data/bottle_bowl_r0
```
进入下一轮：退出程序，把 `--task-name` 改成 `..._r1`、`_r2`，再启动。

### 调整初始姿态
- 默认是 A 姿态（`utils/collect_session.py` 里的 `DEFAULT_HOME_Q`）。
- 要换的话：录制中把手臂遥操到想要的姿态，点“把当前姿态设为初始位置”（或按 `c`）。新姿态写进 `h2_real/home_pose.json`，当前这条会被丢弃。

### 还没在真机上验证（--collect）
- 采集状态机、对齐门、手机网页、头显叠加：只在假机器人上跑过。
- 站立模式下用我们的刚度（肩 140、手腕 50，加手重量补偿；官方示例是 80，不加补偿），身体会不会晃。
- A 姿态在真机上的实际样子；6 cm / 40° 的对齐门槛松紧。
- 触觉读取和手指控制在同一个进程里长时间同时跑，SDK 是否稳定。
