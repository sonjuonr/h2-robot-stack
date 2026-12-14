# Power-on, install, and launch

## Machines and prerequisites

| Role | Current host | Runs |
| --- | --- | --- |
| Operator / ACT GPU | parklab (`10.1.100.29`) | dashboard, ACT inference, SSH tunnels, optional SSD |
| GR00T GPU | GB300 (`100.68.14.12`) | fine-tuned checkpoint and GR00T inference server |
| Robot computer | PC2 (`192.168.123.162`, via Thor) | arm runner or PICO collector, DDS on `eth0` |
| Vision / hands | Thor (`10.1.100.213`, robot side `192.168.123.163`) | cameras, Sharpa hand/tactile service |
| Headset | PICO | Vuer VR page and controller input for collection |

The lab needs working SSH access from parklab to Thor and PC2, Python 3.12 and `uv` on parklab, `adb` for USB PICO, the Sharpa SDK on Thor, and the vendor YUSHU camera driver bundle in Thor's home directory. The bundle, credentials, TLS certificate and ACT weights are not stored in Git. H2 motor control uses `unitree_sdk2_python`; do not substitute an unrelated version without testing.

## One-time installation or code update

[Clone and start the web console](../README.md#clone-and-start) to inspect the dashboard. For a new PC2/Thor deployment or an intentional update, run the following from the clone root while robot controllers are stopped. The deployment uses rsync with `--delete` in the synchronized code directories. Preserve any local PC2 edits first.

```bash
uv sync --project h2_train --frozen
THOR=unitree@10.1.100.213 bash Humanoid_VR_Teleop/xr_teleoperate/teleop/h2_real/deploy.sh
```

`deploy.sh` copies the PC2 teleoperation tree and Thor service scripts; it starts no robot process. It expects the existing local `~/.config/xr_teleoperate/` certificate files for Vuer, and keeps the PC2 `h2_real/home_pose.json` calibration file. On a fresh machine, provision that certificate and the external SDKs before deployment. Run `teleop/h2_real/setup_pc2.sh` on PC2 and `init_act_thor.sh` only after the corresponding dependencies are present. `setup_pc2.sh` creates the `h2tele` Conda environment and imports its libraries; `setup_thor.sh` creates Thor's camera Python environment. Both are installation steps, not motion commands.

## Each H2 power cycle

1. Power on H2, PC2 and Thor. With H2 fully suspended and both feet clear, attach the safety rope under load and station a person at the physical E-stop.
2. On parklab, start the console:

   ```bash
   ./start_dashboard.sh
   ```

   Open the **local URL printed in the terminal**. It contains a per-machine access token; do not paste that URL into source control or share it. The console listens on `127.0.0.1:8092`.
3. In **Shared H2 preparation**, confirm the physical checks. Enter **Damp (FSM 1)**, then **StandUp (FSM 4)** while H2 is still fully suspended. Only after FSM 4 is verified, lower both feet slowly onto the floor, keep the rope attached with slight slack, and confirm grounded status in the console. A page reload or dashboard restart may require the physical confirmation again.
4. If Thor restarted, use the console's **Initialize Thor hardware** command in your own terminal. The source for `~/h2_teleop/init_act_thor.sh` is in this repository. Enter the Thor sudo password in that terminal; wait for `THOR_SUDO_OK`, then click **Recheck status**. That script loads camera modules, restarts `nvargus-daemon`, and configures the tactile network aliases. It does not command robot joints. If the driver bundle is missing or camera devices fail to appear, resolve that before starting cameras.
5. Click **Start cameras** and **Start hand service**. Check the live statuses. If a prior policy HOLD left the hand reset marker, first Park the runner and use **Reset hand service after Park** with fingers clear.
6. If collecting raw data, connect the `thinkplus` exFAT SSD to PC2. Click **Mount USB on PC2**. If PC2 asks for sudo, copy the displayed command, execute it in your parklab terminal, enter the password there, then click **Recheck status**. The console checks the partition label, mountpoint, write access, root-device separation and free space. No data goes into GitHub.
7. Continue in [Model Evaluation](WEB_CONSOLE.md#model-evaluation), [Data Collection](WEB_CONSOLE.md#data-collection) or [Model Correction](WEB_CONSOLE.md#model-correction).

For manual PC2/Thor commands and the original controller details, see [`h2_real/RUNBOOK.md`](../Humanoid_VR_Teleop/xr_teleoperate/teleop/h2_real/RUNBOOK.md). Its early suspended-mode notes are historical; the console above is the current standing workflow.

## Shut down or switch modes

Finish or discard an active data episode before parking. In the Model Evaluation tab, use **HOLD** for a controlled pause, then **Return to A pose** or **Park arms and release control** after the displayed physical checks. In Data Collection, **Park collector** moves the arms to the side while keeping arm control enabled. **Release arm control after suspension** has a separate full-suspension check and is for the end of that workflow. Observe the real robot after every motion. Use the physical E-stop for an unsafe movement.
