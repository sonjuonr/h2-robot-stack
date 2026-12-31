# Unitree H2 pick-and-place with GR00T N1.7 and ACT

We post-trained **NVIDIA GR00T N1.7-3B** and trained an **ACT** baseline to place a coffee bottle into a box with Unitree H2 and Sharpa hands. Both policies learned from the same 127 teleoperated demonstrations, totaling 39,454 frames at 30 Hz.

<p align="center">
  <img src="docs/media/h2-coffee-box.gif" width="600" alt="Head and wrist cameras show H2 grasping the bottle with its left hand, moving it over the box and letting go.">
</p>

[Original 21-second video](WhatsApp%20Video%202026-12-07%20at%2015.50.35.mp4) · Preview at 2× speed. The recording shows four views. Both policies use the left head camera and both wrist cameras.

## Trained policies

| Checkpoint | Training on one GB300 | Predicted actions | Download and verify |
| --- | --- | --- | --- |
| [GR00T N1.7-3B](https://github.com/sonjuonr/h2-robot-stack/releases/tag/gr00t-n17-127-3cam-2000) | 2,000 fine-tuning steps, batch 32 | 16 frames | `./fetch_gr00t.py` · 11.7 GiB |
| [LeRobot ACT](https://github.com/sonjuonr/h2-robot-stack/releases/tag/act-127-3cam-30000) | 30,000 training steps, batch 16 | 30 frames | `./fetch_act.py` · 197 MiB |

Use Python 3.11+ from the repository root. Each script checks SHA-256 hashes and saves the model under `h2_train/runs/`. Downloads require no GitHub login. The GR00T derivative is **Built on NVIDIA Cosmos**.

[Training workflow and evaluation](docs/TRAINING.md) · [Model setup](docs/MODELS.md) · [Public 39-episode dataset](https://huggingface.co/datasets/quanlongzhao/h2-coffee-box)

## Clone and start

Use a Linux operator PC with [uv](https://docs.astral.sh/uv/) and Python 3.12. The first launch installs the pinned dependencies from `h2_train/uv.lock`, including PyTorch. Allow several GB for the environment.

```bash
git clone https://github.com/sonjuonr/h2-robot-stack.git
cd h2-robot-stack
./start_dashboard.sh
```

Open the private URL printed by the launcher on this computer. It uses port `8092` by default. Leave that terminal running. The console reads status on startup. Opening it does not start a policy or move the robot. Missing devices show as offline.

| Console tab | What you need | Guide |
| --- | --- | --- |
| Model Evaluation · `#act` | ACT on the operator GPU or GR00T on GB300 | [Model setup](docs/MODELS.md) |
| Data Collection · `#data` | PICO, PC2, Thor and the recording SSD. No checkpoint required. | [Teleoperation and recording](docs/WEB_CONSOLE.md#data-collection) |
| Model Correction · `#correction` | A policy, PICO and the SSD | [Experimental takeover and failure report](h2_train/CORRECTION_GUIDE.md) |

For **ACT**, run `./fetch_act.py` in a second terminal from the repository root. It downloads the [ACT release](https://github.com/sonjuonr/h2-robot-stack/releases/tag/act-127-3cam-30000) and verifies all files. Lab users with GB300 SSH access can run `./fetch_act.py --gb300` instead. Choose **ACT → Use selected model → Start ACT inference**.

For **GR00T**, the lab console uses SSH to run the existing three-camera `checkpoint-2000` on GB300. Check access with `ssh -o BatchMode=yes parclab@100.68.14.12 true`. Choose **GR00T → Use selected model → Load GB300 inference**. [Model setup](docs/MODELS.md) lists the remote paths and bridge.

**Before operating H2**, follow [installation and power-on](docs/STARTUP.md), [PICO setup](docs/PICO.md) and the [console guide](docs/WEB_CONSOLE.md). PC2 runs the arm controller. Thor supplies cameras and hand feedback. Real operation needs the lab network, provisioned hardware, a clear arm path and an operator at the physical E-stop. Only one tab can own arm control. Web HOLD is a software pause.

**Correction remains experimental.** During mid-task takeover on 8 December the projected controller motion produced unexpected arm movement. The revised wrist mapping has passed offline tests only.

## Repository layout

- [PICO teleoperation and recording](docs/WEB_CONSOLE.md#data-collection) and [storage layout](docs/STORAGE.md)
- [Raw data conversion](h2_train/convert_to_lerobot.py) and [training workflow](docs/TRAINING.md)
- [ACT launcher](h2_train/run_act_all127_gb300.sh) and [local inference service](h2_train/serve_act_policy.py)
- [GR00T run report](h2_train/gr00t_prep/ALL_3CAM_RUN.md), [launcher](h2_train/gr00t_prep/run_gr00t_all_3cam_gb300.sh) and [remote inference bridge](h2_train/serve_gr00t_policy.py)

Keep `Humanoid_VR_Teleop/` and `h2_train/` together so the console can find the PC2 scripts. External SDKs, camera drivers, certificates, access tokens, raw data, trial logs and checkpoints stay outside Git history. Vendored TeleVuer, TeleImager and dex-retargeting retain their licenses. Earlier IK and PICO prototypes live in `experiments/`.
