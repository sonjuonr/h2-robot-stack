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

In Model Evaluation, choose **ACT** and click **Use selected model**. Click **Start ACT inference**, wait for the matching server/recording status, then **Connect tunnels** and **Connect runner**. ACT uses parklab port 47020 and the local checkpoint under `h2_train/runs/coffee_box_act_20261202/best_model/`. The checkpoint is not in Git.

## GR00T on GB300

The first upcoming GB300 checkpoint is trained from `head_left` and `wrist_left`. The inference bridge reads the checkpoint modality and can also handle a later `head_left`, `wrist_left`, `wrist_right` checkpoint. It sends 16D measured state and the task instruction, decodes a 16-frame action chunk into absolute arm targets and grasp commands, and supplies the existing PC2 joint limits, tracking checks, action age check and latched HOLD. The GR00T service records its own trials on GB300. A checkpoint directory with `config.json` is required; a base model alone will be rejected.

After the fine-tuned checkpoint exists and offline action outputs have been checked, copy the bridge to GB300 from parklab:

```bash
scp /home/quanlong/Desktop/robot_cam_shots/h2_train/serve_gr00t_policy.py \
  parclab@100.68.14.12:/data/h2_gr00t/serve_gr00t_policy.py
```

On GB300, start the checkpoint server in its GR00T Python environment. The command below uses the first two-camera training run's expected path. It will stop with an error until that checkpoint is present:

```bash
REPO=/data/h2_gr00t/gr00t_prep/vendor/Isaac-GR00T
RUN=/data/h2_gr00t/runs/coffee_box_gr00t_n17_2cam_20261204
CUDA_VISIBLE_DEVICES=1 "$REPO/.venv/bin/python" -u \
  /data/h2_gr00t/serve_gr00t_policy.py \
  --gr00t-repo "$REPO" \
  --model "$RUN/checkpoint-2000" \
  --device cuda:0 \
  --bind tcp://127.0.0.1:47021 \
  --record-dir "$RUN/live_trials"
```

The service stays on GB300 loopback. On parklab, choose **GR00T** and click **Use selected model**, then **Connect GB300 inference**. That starts the SSH forward from parklab port 47021 to GB300 port 47021. Wait for the console to show the actual checkpoint and recording path, then **Connect tunnels** to forward PC2 port 47021 and its runner page. **Connect runner** starts PC2 with `--model gr00t`; its preflight checks the model type and camera list. With no responding checkpoint, the console blocks runner start. The GB300 SSH destination defaults to `parclab@100.68.14.12`; set `H2_GR00T_HOST` before launching the dashboard if the host changes.

The GR00T action bridge has only been checked with a fake policy on parklab. The real checkpoint, its inference timing, and robot motion still need verification after training. If a chunk is late, camera feedback is missing, tracking diverges, or a target exceeds joint limits, PC2 latches HOLD; the on-site physical E-stop remains essential.
