# H2 model correction (policy → PICO operator)

This is human-in-the-loop imitation learning. ACT or GR00T drives the arms until the operator requests takeover. The runner freezes policy output, aligns PICO wrists, then records the operator's correction. It does not update the model online or run reinforcement learning.

## Start the web console

On parklab:

```bash
cd ~/Desktop/robot_cam_shots
./start_dashboard.sh
```

Open the tokenized URL printed in that terminal, then select **Model Correction** (`#correction`). The console listens on local port 8092. Keep one on-site operator at the physical E-stop.

## Workflow

1. Open **Shared H2 preparation**. Power on and suspend H2; enter Damp while both feet are off the floor and the rope bears the load. Enter StandUp; lower both feet to a stable stance and confirm grounded. Initialize Thor, then start cameras and hand service.
2. In **Model Correction**, choose ACT or GR00T. Load inference and connect the selected model tunnel.
3. Mount the thinkplus SSD on PC2. Create a new correction dataset with a task instruction; it will be under `h2_corrections/<name>/`, separate from `h2_data/` raw demonstrations. At least 20 GB free is required.
4. Connect the PICO tunnel, then **Connect correction runner**. This syncs the reviewed runner files to PC2, checks their SHA-256 hashes, and launches a single process that owns both policy and PICO arm control. It waits with arms at the sides.
5. Open the PICO VR page from the web console. Check that both eyes show fresh live video and that controller tracking is fresh. Confirm the physical checks, then move to A pose.
6. Press **Start autonomous policy + recording**. The runner records camera views, measured robot state, policy actions, and a `source: policy` tag.
7. At the first mistake, press **left X on PICO** or **Intervene now** in the web console. This immediately freezes policy output and holds the current arm pose. Move both controllers into alignment with the robot wrists; both must stay within 6 cm and 40° for 0.3 seconds. Human IK then blends in over 0.6 seconds and records frames with `source: human`.
8. Press **right A** to save success, **right B** to save failure, or hold **left Y** for one second to discard. Web buttons offer the same labels. A saved correction enters latched HOLD. Confirm the park path is clear, then **Park arms and release control**. Reset the hand service before the next run.

**HOLD** (web button or keyboard Space/S/Ctrl-C) freezes both arms and hands at their current position. It is not a safety-rated stop; the physical E-stop remains essential. Camera, hand, tracking, disk, action-age, joint-limit, and tracking-error faults also latch HOLD. The runner never resumes policy automatically.

## Data and fine-tuning

Each successful or failed episode uses the existing `EpisodeWriter` format: `episode_XXXX/data.json`, `colors/*.jpg`, and `meta.json`. `meta.json` stores the outcome, model, checkpoint, prompt, takeover time, and policy/human frame counts. `data.json` stores `source: policy` or `source: human` per frame and the 16D arm/grasp action. Only human frames should be used as imitation targets; the policy prefix is context for review and diagnosis.

After transferring the SSD to the training machine, inspect and convert a reviewed set:

```bash
cd ~/Desktop/robot_cam_shots/h2_train
uv run convert_to_lerobot.py inspect /path/to/h2_corrections/<name>
uv run convert_to_lerobot.py convert /path/to/h2_corrections/<name> \
  --frame-source human --labels success --cameras head_left,wrist_left,wrist_right \
  --image-size 320 --no-tactile --out /path/to/corrections_lerobot \
  --repo-id parclab/h2_corrections
```

Review the `meta.json` labels and frames before fine-tuning. The console does not start a fine-tune job; that remains a separate offline training step.

## PC2 troubleshooting

If **Connect correction runner** fails, inspect `/tmp/h2_correction_dashboard.log` on PC2. The web console shows whether PC2, Thor, the cameras/hands, model server, SSD, PICO tunnel, and PICO service are available. The PICO service on port 8012 starts inside the correction runner, so it is expected to be offline before that runner connects. For a stale PICO view, reopen the current VR page only while the runner is at its side or A pose; do not reload during an active policy or correction segment.
