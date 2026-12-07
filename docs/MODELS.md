# Model selection, GR00T bridge, and page URLs

All commands below start **software services**. They do not move H2. Motion still requires the console's live prerequisites and on-site checks. Deploy current PC2 code before using the model selector:

```bash
cd /home/quanlong/Desktop/robot_cam_shots/Humanoid_VR_Teleop/xr_teleoperate
THOR=unitree@10.1.100.213 bash teleop/h2_real/deploy.sh
```

If working from a fresh GitHub clone, substitute that clone's `Humanoid_VR_Teleop/xr_teleoperate` path.

## Start the web console on parklab

```bash
cd /home/quanlong/Desktop/robot_cam_shots
./start_dashboard.sh
```

The launcher prints a private tokenized URL on `127.0.0.1:8092`. That **one web server** contains three workflows:

| View | URL after the tokenized base URL | Purpose |
| --- | --- | --- |
| Operator console / model evaluation | `#act` | H2 setup, ACT/GR00T selection, policy start, HOLD, recovery, Park |
| Data collection | `#data` | USB SSD, PICO, independent raw episode collection |
| Direct PC2 runner controls | `http://127.0.0.1:8091/?t=<PC2 token>` | Optional simple page; available only while a runner is active and port 8091 is forwarded |

The `#act` suffix is a historical tab ID; it now contains both ACT and GR00T. The data tab collects raw episodes for any model and does not require either model server. Do not commit or publish the tokenized URLs.

For the optional direct runner page, `Connect tunnels` in the console forwards PC2 port 8091 to parklab. The token lives at `~/.config/h2_act/web_token` **on PC2**. Fetch it over SSH after the runner starts and append it to `http://127.0.0.1:8091/?t=`. The dashboard itself already provides the same runner controls, so port 8091 is optional for normal use.

## ACT

In Model Evaluation, choose **ACT** and click **Use selected model**. Click **Start ACT inference**, wait for the matching server/recording status, then **Connect tunnels** and **Connect runner**. ACT uses parklab port 47020 and the latest local checkpoint under `h2_train/runs/coffee_box_act_all127_3cam_20261204/final_model/`. It was trained on 127 episodes and requires `head_left`, `wrist_left`, and `wrist_right` cameras. The dashboard verifies the exact checkpoint path and camera list before reporting ACT inference ready. Trial recordings go to the sibling `live_trials/` directory. The checkpoint is not in Git.

## GR00T on GB300

The selected GB300 checkpoint is `coffee_box_gr00t_n17_all127_3cam_20261204/checkpoint-2000`, fine-tuned on 127 episodes. It uses `head_left`, `wrist_left`, and `wrist_right`, plus 16 measured arm/grasp values. Its single training task prompt is **`Place the coffee bottle into the box.`** (from the training dataset's `meta/tasks.jsonl`). The H2 action modality predicts 16 frames; the base model's 40-frame capacity is a maximum, not this checkpoint's H2 action length. The bridge returns absolute arm targets and grasp commands to the PC2 runner, which applies joint limits, tracking checks, action age checks, and latched HOLD. GR00T trials record on GB300.

The dashboard's **Load GB300 inference** button starts this checkpoint server and its SSH tunnel automatically after the bridge is present on GB300. To deploy the bridge from parklab:

```bash
scp /home/quanlong/Desktop/robot_cam_shots/h2_train/serve_gr00t_policy.py \
  parclab@100.68.14.12:/data/h2_gr00t/serve_gr00t_policy.py
```

For manual startup on GB300, use the same environment as training. The CUDA 12.9 NVRTC preload is required for the GB300 GPU; without it, the first action prediction fails with `invalid value for --gpu-architecture`:

```bash
REPO=/data/h2_gr00t/gr00t_prep/vendor/Isaac-GR00T
RUN=/data/h2_gr00t/runs/coffee_box_gr00t_n17_all127_3cam_20261204
export LD_PRELOAD=/usr/local/cuda-12.9/targets/sbsa-linux/lib/libnvrtc.so.12.9.86
export HF_HUB_OFFLINE=1
cd "$REPO"
CUDA_VISIBLE_DEVICES=1 "$REPO/.venv/bin/python" -u \
  /data/h2_gr00t/serve_gr00t_policy.py \
  --gr00t-repo "$REPO" \
  --model "$RUN/checkpoint-2000" \
  --device cuda:0 \
  --bind tcp://127.0.0.1:47021 \
  --prompt 'Place the coffee bottle into the box.' \
  --record-dir "$RUN/live_trials"
```

The service stays on GB300 loopback. On parklab, choose **GR00T**, click **Use selected model**, then **Load GB300 inference**. Wait for the console to show the exact checkpoint, prompt, and recording path. **Connect tunnels** then forwards PC2 port 47021 and its runner page. **Connect runner** starts PC2 with `--model gr00t`; its preflight checks the model type and camera list. With no responding checkpoint, the console blocks runner start. The GB300 SSH destination defaults to `parclab@100.68.14.12`; set `H2_GR00T_HOST` before launching the dashboard if the host changes. For a future compatible 3-camera checkpoint, set `H2_GR00T_MODEL` and `H2_GR00T_PROMPT` before starting the dashboard.

The real checkpoint passed a synthetic-image inference preflight on GB300: it returned a finite 16-value action and served 60 dry-run requests at 30 Hz. The server repeats a full action preflight before opening its port after each restart. This is an interface check, not a robot trial or task-success test. If a chunk is late, camera feedback is missing, tracking diverges, or a target exceeds joint limits, PC2 latches HOLD; the on-site physical E-stop remains essential.
