# Web console: buttons and state transitions

Start on parklab with `./start_dashboard.sh`, then open the URL printed in that terminal. The English page has shared H2 preparation plus independent **Model Evaluation**, **Data Collection**, and **Model Correction** tabs. Live status refreshes automatically; **Recheck status** requests another read. The strip at the top records H2 motor case/winding temperatures and voltage, and can download that day's JSONL log. An unavailable or stale temperature is not a safe reading.

The dashboard talks to PC2 and Thor through SSH. A button reports that a request was accepted; confirm completion in the state chip and by looking at the real robot. If a command fails, the feedback message explains the rejected prerequisite or unavailable service. Keep the physical E-stop staffed throughout motion.

## Shared preparation

Follow [STARTUP.md](STARTUP.md) for suspension, Damp, StandUp, grounded confirmation, Thor initialization, camera and hand services, and the optional PC2 SSD mount. The physical checkboxes are operator confirmations; the software cannot see whether a rope is bearing load or an arm path is clear.

## Model Evaluation

Choose **ACT** or **GR00T**, then click **Use selected model** before connecting a runner. The choice is saved on parklab; it cannot change while the runner or collector owns arm control. ACT requires the latest three-camera model at `h2_train/runs/coffee_box_act_all127_3cam_20261204/final_model/`. `Start ACT inference` loads that model locally and records trials in its sibling `live_trials/` directory. **Load GB300 inference** starts the selected GR00T checkpoint server on GB300 and the local SSH forward; the page displays its exact checkpoint, training prompt, and recording path. See [MODELS.md](MODELS.md) for the exact commands. The console checks the selected server's model type and recording directory before enabling **Connect tunnels**. `Connect runner` starts `h2_real/run_act_policy.py` on PC2 and holds the arms at the side pose. Only one arm controller may run at a time.

After the physical motion checks, **Move arms to A pose** moves to the training start pose. **Start policy + record** begins autonomous inference and a trial recording. The dashboard launches the runner with no duration limit; it continues until **HOLD** or a fault. **HOLD · Freeze arms and hands** latches measured positions while the runner and hand motors remain enabled. HOLD is not a physical emergency stop.

After a user-initiated HOLD, choose one of these paths:

- **Return to A pose**: Parks to the side, exits the old runner, resets the hand service, reconnects a new runner and moves to A. It does **not** restart inference; press **Start policy + record** when ready.
- **Park arms and release control**: Parks the arms to the side and exits the selected policy runner. Confirm the real arm pose and standing stability. A later run requires a hand reset if the console asks for it, then **Connect runner** and **Move arms to A pose**.

A fault-triggered HOLD requires inspection and Park before retrying. Do not use the recovery button to bypass a motor, camera, hand or tracking fault. `run_act_policy.py` supports keyboard `r` to run, Space/`s`/Ctrl-C to HOLD, and `x` to park when run manually; the web controls provide the same workflow without entering the terminal.

## Data Collection

This tab records raw PICO demonstrations on the PC2 SSD for any later model. It is independent of the ACT checkpoint. Enter a new **Dataset / task folder** and a **Task instruction**; add optional operator, station and scene notes. **Create new dataset folder** creates a separate folder on the mounted `thinkplus` SSD, either on parklab or PC2, and refuses to overwrite a previous folder. Move the SSD to PC2 and mount it before connecting the collector. A task name uses letters, digits, underscores or hyphens, up to 64 characters.

Use **Connect PICO tunnel** to expose PC2's VR service on parklab port 8012. **Connect data collector** starts `teleop_hand_and_arm.py --collect` on PC2; it waits at the side pose and does not record yet. **Open current page + VR on USB PICO** uses ADB reverse, opens the active Vuer page, and enters VR. Confirm that both eyes show fresh moving camera images and that the headset overlay matches the current collector state. Details are in [PICO.md](PICO.md).

With the physical checks satisfied, **Move to collection A pose** moves the arms to the collection home. **Start episode · align wrists** waits for both controller wrists to align before recording begins. The `Skip alignment and record now` button bypasses that alignment gate deliberately. During a recording, use **Save success**, **Save failure**, **Mark perturbation**, or **Discard episode**. The PICO controller also supports right A for start/success, right B for failure, left X for a perturbation mark, and long left Y for discard. Watch the page state after every action; the status is the record of whether the episode actually saved.

**Park collector · keep arms enabled** moves to the side and leaves control active. **Release arm control after suspension** releases it only after H2 is fully off the floor, the rope is taking the load and the E-stop is staffed. Do not use the policy HOLD button while collecting; it controls the policy runner only. If the collector reports a fault, stop collection and inspect the PC2 log and robot before another command.

## Model Correction

This tab starts a single PC2 runner that owns both the selected ACT/GR00T policy and PICO teleoperation. Use shared H2 preparation, choose and load a model, mount the PC2 SSD, create a new dataset in `h2_corrections/<name>`, connect PICO, then connect the correction runner. Verify live video in both eyes and fresh controller tracking before moving to A pose and starting the autonomous policy. The runner records the policy prefix and the human correction with separate `source` tags.

Press **left X on PICO** or **Intervene now** when the policy starts to make a mistake. Policy output freezes immediately. Align both controller wrists to the robot wrists; when each is within 6 cm and 40° for 0.3 seconds, human IK blends in. **Right A** saves success, **right B** saves failure, and holding **left Y** for a second discards the episode. The same labels are available in the web page. After saving, the runner latches HOLD. Confirm the scene, Park, and reset hands before reconnecting. The physical E-stop remains staffed. See [CORRECTION_GUIDE.md](../h2_train/CORRECTION_GUIDE.md) for data conversion and troubleshooting. This is offline imitation learning; the tab does not fine-tune a model during operation.

## Local addresses and logs

| Item | Current location |
| --- | --- |
| Operator console | URL printed by `start_dashboard.sh` on parklab; loopback port 8092 |
| Policy runner web service | PC2 loopback port 8091, token kept on PC2; available only while the runner is active |
| Correction runner web service | PC2 loopback port 8093, token kept on PC2; available only while correction is active |
| Collector web service | PC2 loopback port 8090, token kept on PC2 |
| PICO Vuer | PC2 port 8012 through parklab tunnel; HTTPS/WSS |
| Dashboard/runner logs | `/tmp/h2_act_*dashboard.log`, `/tmp/h2_collect_dashboard.log`, `/tmp/h2_correction_dashboard.log` |
| Temperature log | `h2_train/runs/h2_temperature_logs/YYYY-MM-DD.jsonl` |

Access tokens are generated locally and must not be committed. The browser URL displayed in an active session is a secret.
