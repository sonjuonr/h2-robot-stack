# H2 robot operations stack

This repository is a source snapshot of the H2 + Sharpa real-robot workflow: PC2 teleoperation and raw demonstration collection, Thor camera/hand services, the local operator dashboard, ACT training/inference code, and a GR00T N1.7 inference bridge. It keeps the two source directories side by side because the dashboard uses that layout.

**Start here:** [Power-on and deployment](docs/STARTUP.md) → [Web console guide](docs/WEB_CONSOLE.md) → [Model selection and GB300 setup](docs/MODELS.md) → [PICO connection and troubleshooting](docs/PICO.md) → [Data and model storage](docs/STORAGE.md).

On the configured parklab machine, after provisioning the dependencies in the startup guide:

```bash
git clone https://github.com/sonjuonr/h2-robot-stack.git
cd h2-robot-stack/h2_train && uv sync
cd .. && ./start_dashboard.sh
```

Open the tokenized loopback URL printed by the launcher. A fresh clone can operate the Data Collection page once PC2/Thor are deployed. Model Evaluation and Model Correction require the selected ACT or GR00T checkpoint and its inference service.

```text
Humanoid_VR_Teleop/
  xr_teleoperate/teleop/h2_real/   # H2 runner, Thor services, deploy/setup scripts
  xr_teleoperate/teleop/           # PC2 teleoperation and collection code
  xr_teleoperate/assets/h2/       # H2 URDF and meshes needed by IK
  third_party_unitree_sdk2_python/
h2_train/
  act_dashboard.py + .html        # English operator web console
  pico_headset.py                 # USB headset helper
  serve_act_policy.py             # GPU inference server
  serve_gr00t_policy.py           # GB300 GR00T checkpoint bridge
  convert_to_lerobot.py           # Raw episode conversion
  train_act_tensorboard.py        # ACT training entry point
experiments/
  h2_ik/                        # Earlier IK and Isaac prototypes (source only)
  pico_teleop/                  # Earlier PICO prototype (source only)
start_dashboard.sh                 # Local web console launcher
```

The dashboard runs on the **parklab computer**. PC2 sends H2 arm commands; Thor serves cameras and Sharpa hands. The web console has three independent tabs: **Model Evaluation**, **Data Collection**, and **Model Correction**. Model Evaluation selects ACT or GR00T before connecting the runner. Data Collection produces raw episodes for later model training; it does not require either model checkpoint. Model Correction records a policy attempt followed by a PICO operator correction for offline imitation learning; see [h2_train/CORRECTION_GUIDE.md](h2_train/CORRECTION_GUIDE.md). The selected GB300 GR00T checkpoint is trained on 127 episodes with the head-left, left-wrist, and right-wrist cameras; its task prompt and launch steps are in [docs/MODELS.md](docs/MODELS.md).

`experiments/` preserves earlier H2 prototype code. It is not part of the live startup path; large Isaac, vendor and generated assets are not bundled.

Raw/converted datasets, episode videos, model weights, trial outputs, logs, access tokens, certificates, machine environments, and the vendor camera bundle/Sharpa SDK are deliberately excluded. The three vendored Python components (`televuer`, `teleimager`, `dex-retargeting`) retain their own licenses in their source directories. The original upstream teleoperation code is under `Humanoid_VR_Teleop/xr_teleoperate/`; H2-specific changes are in that tree.

> Real-robot operation requires an on-site operator, a staffed physical E-stop, and the safety conditions shown in the console. Web HOLD is a software command and is not an emergency stop. Run only one of Model Evaluation, Data Collection, and Model Correction at a time.

The network addresses, hostnames, certificate locations, and SSD label reflect the current lab. Update them for another installation. This snapshot was packaged without commanding the robot; hardware startup must be verified on site.
