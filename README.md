# H2 pick-and-place operator console

Run PICO teleoperation, record demonstrations, and evaluate ACT or GR00T N1.7 on the Unitree H2 with Sharpa hands. The trained task is **Place the coffee bottle into the box.**

## Clone and start

Use a Linux operator PC with GitHub access to this private repository, [uv](https://docs.astral.sh/uv/) and Python 3.12. The first launch installs the pinned dependencies from `h2_train/uv.lock`, including PyTorch. Allow several GB for the environment.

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

For **ACT**, run `./fetch_act.py` in a second terminal from the repository root. It uses an authenticated GitHub CLI to download the [private ACT release](https://github.com/sonjuonr/h2-robot-stack/releases/tag/act-127-3cam-30000) and verifies all files. Lab users with GB300 SSH access can run `./fetch_act.py --gb300` instead. Choose **ACT → Use selected model → Start ACT inference**.

For **GR00T**, the console uses SSH to run the existing three-camera `checkpoint-2000` on GB300. Check access with `ssh -o BatchMode=yes parclab@100.68.14.12 true`. Choose **GR00T → Use selected model → Load GB300 inference**. [Model setup](docs/MODELS.md) lists the remote paths and bridge.

**Before operating H2**, follow [installation and power-on](docs/STARTUP.md), [PICO setup](docs/PICO.md) and the [console guide](docs/WEB_CONSOLE.md). PC2 runs the arm controller. Thor supplies cameras and hand feedback. Real operation needs the lab network, provisioned hardware, a clear arm path and an operator at the physical E-stop. Only one tab can own arm control. Web HOLD is a software pause.

**Correction remains experimental.** During mid-task takeover on 8 December the projected controller motion produced unexpected arm movement. The revised wrist mapping has passed offline tests only.

## Demonstrations and training

The [public coffee-box dataset](https://huggingface.co/datasets/quanlongzhao/h2-coffee-box) contains the first 39 raw demonstrations, four camera views and tactile data. Both current checkpoints used 127 demonstrations (39,454 frames at 30 Hz), three cameras and a 16-value state. The [storage guide](docs/STORAGE.md) covers the larger lab dataset, checkpoints, trials and corrections.

- [ACT training launcher](h2_train/run_act_all127_gb300.sh) and [local inference service](h2_train/serve_act_policy.py)
- [GR00T training report](h2_train/gr00t_prep/ALL_3CAM_RUN.md), [launcher](h2_train/gr00t_prep/run_gr00t_all_3cam_gb300.sh) and [inference bridge](h2_train/serve_gr00t_policy.py)
- [Raw data conversion](h2_train/convert_to_lerobot.py) and [data fields](h2_train/DATA_SPEC.md)

Keep `Humanoid_VR_Teleop/` and `h2_train/` together so the console can find the PC2 scripts. External SDKs, camera drivers, certificates, access tokens, raw data, trial logs and checkpoints stay outside Git history. Vendored TeleVuer, TeleImager and dex-retargeting retain their licenses. Earlier IK and PICO prototypes live in `experiments/`.
