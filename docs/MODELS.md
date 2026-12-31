# Model selection, GR00T bridge, and page URLs

## Start the console

Run the following from the [cloned repository](../README.md) on the operator computer. For hardware use, first check the [PC2 and Thor setup](STARTUP.md).

```bash
./start_dashboard.sh
```

The launcher prints a private tokenized URL on `127.0.0.1:8092`. That **one web server** contains three workflows:

| View | URL after the tokenized base URL | Purpose |
| --- | --- | --- |
| Operator console / model evaluation | `#act` | H2 setup, ACT/GR00T selection, policy start, HOLD, recovery, Park |
| Data collection | `#data` | USB SSD, PICO, independent raw episode collection |
| Model correction | `#correction` | Freeze an attempt, align both wrists and record PICO interventions |

The `#act` tab contains both ACT and GR00T. The data tab collects raw episodes for any model and does not require either model server. Do not commit or publish the tokenized URLs.

For the optional direct runner page, `Connect tunnels` in the console forwards PC2 port 8091 to parklab. The token lives at `~/.config/h2_act/web_token` **on PC2**. Fetch it over SSH after the runner starts and append it to `http://127.0.0.1:8091/?t=`. The dashboard itself already provides the same runner controls, so port 8091 is optional for normal use.

## ACT

From the repository root, use Python 3.12. Public downloads do not require GitHub CLI or login. Run this once per clone.

```bash
./fetch_act.py
```

This installs the [30,000-step checkpoint](https://github.com/sonjuonr/h2-robot-stack/releases/tag/act-127-3cam-30000) and the saved processors. The script checks every file against the [SHA-256 list](../h2_train/act_127.sha256) before installing. Repeat runs verify the existing copy. With lab SSH access and rsync, `./fetch_act.py --gb300` installs the same files from the training machine. The local service requires a CUDA GPU.

In Model Evaluation, choose **ACT** and click **Use selected model**. Click **Start ACT inference**, wait for the matching server/recording status, then **Connect tunnels** and **Connect runner**. ACT uses parklab port 47020 and the latest local checkpoint under `h2_train/runs/coffee_box_act_all127_3cam_20261204/final_model/`. It was trained on 127 episodes and requires `head_left`, `wrist_left`, and `wrist_right` cameras. The dashboard verifies the exact checkpoint path and camera list before reporting ACT inference ready. Trial recordings go to the sibling `live_trials/` directory. The release files live outside Git history.

## GR00T on GB300

### Public inference checkpoint

On the inference host, clone this repository and run the following with Python 3.11+ and at least 13 GiB free.

```bash
./fetch_gr00t.py
```

The [release](https://github.com/sonjuonr/h2-robot-stack/releases/tag/gr00t-n17-127-3cam-2000) contains 19 standard Safetensors shards, their index, model and processor configuration, embodiment IDs, normalization statistics and NVIDIA notices. The original GB300 checkpoint has three larger shards. All 1,030 tensors retain their exact values and dtypes. Keep the two layouts in separate directories. The release omits training state and optimizer files.

The script checks [SHA-256 hashes](../h2_train/gr00t_127.sha256) and installs under `h2_train/runs/coffee_box_gr00t_n17_all127_3cam_20261204/checkpoint-2000/`. Use `--dest /new/path/checkpoint-2000` to override it. After an interruption, rerun the same command to reuse completed files. Set `H2_GR00T_MODEL` on the operator PC to the **absolute path on the inference host** before starting the console. The script only downloads weights. You still need the pinned [Isaac-GR00T environment](../h2_train/gr00t_prep/ALL_3CAM_RUN.md), its Cosmos-Reason2-2B dependencies and the bridge. The lab host already has these and the original checkpoint.

Derived from [NVIDIA GR00T-N1.7-3B](https://huggingface.co/nvidia/GR00T-N1.7-3B). Built on NVIDIA Cosmos. See the [NVIDIA Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/) and the LICENSE and NOTICE files included in the release.

### Lab deployment

The selected GB300 checkpoint is `coffee_box_gr00t_n17_all127_3cam_20261204/checkpoint-2000`, fine-tuned on 127 episodes. It uses `head_left`, `wrist_left`, and `wrist_right`, plus 16 measured arm/grasp values. Its single training task prompt is **`Place the coffee bottle into the box.`** (from the training dataset's `meta/tasks.jsonl`). The H2 action modality predicts 16 frames; the base model's 40-frame capacity is a maximum, not this checkpoint's H2 action length. The bridge returns absolute arm targets and grasp commands to the PC2 runner, which applies joint limits, tracking checks, action age checks, and latched HOLD. GR00T trials record on GB300.

The lab GB300 already has the bridge, its environment, model cache and checkpoint. From the operator computer, verify SSH access and the model index before choosing **Load GB300 inference**.

```bash
ssh -o BatchMode=yes parclab@100.68.14.12 'test -s /data/h2_gr00t/runs/coffee_box_gr00t_n17_all127_3cam_20261204/checkpoint-2000/model.safetensors.index.json'
```

For a new GB300 installation, provision the [training environment and model files](../h2_train/gr00t_prep/ALL_3CAM_RUN.md) first. Copy the bridge from the repository root while the inference service is stopped.

```bash
scp h2_train/serve_gr00t_policy.py parclab@100.68.14.12:/data/h2_gr00t/serve_gr00t_policy.py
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
