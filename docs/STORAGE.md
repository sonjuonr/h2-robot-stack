# Datasets, checkpoints and local state

The GitHub repository contains **code and documentation only**. It excludes raw demonstrations, converted LeRobot datasets, videos, tactile dumps, trial recordings, model weights, training runs, temperature logs, private keys/certificates and access tokens. These remain on the SSDs or the training machine; a fresh clone cannot run ACT inference until its checkpoint is supplied separately.

| Data | Current expected path | Use |
| --- | --- | --- |
| Raw collection episodes | PC2 mounted `thinkplus` SSD, `<mountpoint>/h2_data/<task_name>/episode_*/` | Source for later ACT/GROOT/other training |
| Dataset metadata | `<mountpoint>/h2_data/<task_name>/dataset.json` | Task instruction and collection round metadata |
| Policy correction episodes | PC2 mounted `thinkplus` SSD, `<mountpoint>/h2_corrections/<name>/episode_*/` | Policy prefix plus PICO correction; separate from raw demonstrations |
| Local ACT checkpoint | `h2_train/runs/coffee_box_act_all127_3cam_20261204/final_model/` | Latest 127-episode, three-camera ACT model for web Evaluation and Correction |
| ACT trial files | `h2_train/runs/coffee_box_act_all127_3cam_20261204/live_trials/` | Local evaluation evidence |
| GR00T checkpoint | GB300 `/data/h2_gr00t/runs/coffee_box_gr00t_n17_all127_3cam_20261204/checkpoint-2000/` | Selected three-camera checkpoint; source and weights stay separate |
| GR00T trial files | GB300 `/data/h2_gr00t/runs/coffee_box_gr00t_n17_all127_3cam_20261204/live_trials/` | GB300 evaluation evidence |
| Temperature history | `h2_train/runs/h2_temperature_logs/` | Download from console's top panel |
| Local dashboard token | `~/.config/h2_act/dashboard_token` | Local access to port 8092; never commit |
| PC2 collector token | `~/.config/h2_collect/token` on PC2 | Local collection web control; never commit |

The console detects the `thinkplus` exFAT USB partition dynamically on PC2 and checks at least 20 GB free before it permits collecting. **Create new dataset folder** does not overwrite old data. If the SSD is attached to parklab, the button creates the folder there; move and mount that SSD on PC2 before collection. Do not unmount it during a recording. After finishing, flush pending writes and unmount it cleanly from the host holding it.

The **Model Correction** tab creates its own dataset folder on the PC2 SSD. Conversion defaults to `--frame-source auto`, which exports human frames from correction episodes and all frames from ordinary PICO demonstrations. Keep the policy prefix in raw storage for review; see [CORRECTION_GUIDE.md](../h2_train/CORRECTION_GUIDE.md).

To inspect and convert copied raw episodes on parklab:

```bash
cd h2_train
uv run convert_to_lerobot.py inspect /path/to/h2_data/<task_name>
uv run convert_to_lerobot.py convert /path/to/h2_data/<task_name> --out /path/to/lerobot_output --repo-id <org>/<dataset>
```

For the original ACT training command and data schema, see [`h2_train/README.md`](../h2_train/README.md), [`ACT_RUN_GUIDE.md`](../h2_train/ACT_RUN_GUIDE.md), and [`DATA_SPEC.md`](../h2_train/DATA_SPEC.md). Historical run notes describe local datasets and checkpoints that are intentionally absent here. Dataset backup/publishing is a separate operation from this source repository.
