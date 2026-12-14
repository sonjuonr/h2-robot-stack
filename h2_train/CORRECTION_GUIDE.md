# H2 model correction (policy → PICO operator)

This is human-in-the-loop imitation learning. ACT or GR00T drives the arms until the operator requests takeover. The runner freezes policy output, waits two seconds in human standby, then requires both PICO wrists to align with the held robot wrists before an explicit operator confirmation. Grip-clutched PICO corrections use the same processed wrist frame as the H2 IK. It does not update the model online or run reinforcement learning.

## Experimental status

On 8 December 2026 we tried taking over at an arbitrary point during a pick. The controller displacement projected into an unintended wrist motion. Exclude `correction_pick_1/episode_0007` from training pending review, even though the headset saved a success label. The exact cause remains open.

The revised runner uses processed wrist poses in the H2 IK waist frame and re-anchors each grip press to the measured wrist. Offline checks cover alignment, direction and regripping. Physical validation of this revision remains pending.

## Start the web console

From the [cloned repository](../README.md) on parklab, prepare the [selected model](../docs/MODELS.md) and run

```bash
./start_dashboard.sh
```

Open the tokenized URL printed in that terminal, then select **Model Correction** (`#correction`). The console listens on local port 8092. Keep one on-site operator at the physical E-stop.

## Workflow

1. Open **Shared H2 preparation**. Power on and suspend H2; enter Damp while both feet are off the floor and the rope bears the load. Enter StandUp; lower both feet to a stable stance and confirm grounded. Initialize Thor, then start cameras and hand service.
2. In **Model Correction**, choose ACT or GR00T. Load inference and connect the selected model tunnel.
3. Mount the thinkplus SSD on PC2. Create a new correction dataset with a task instruction; it will be under `h2_corrections/<name>/`, separate from `h2_data/` raw demonstrations. At least 20 GB free is required.
4. Connect the PICO tunnel, then **Connect correction runner**. This syncs the reviewed runner files to PC2, checks their SHA-256 hashes, and launches a single process that owns both policy and PICO arm control. It waits with arms at the sides.
5. Open the PICO VR page from the web console. Check that both eyes show fresh live video and that controller tracking is fresh. Confirm the physical checks, then **hold right A for 1 second at the side pose** to move to A pose. The web **Move arms to A pose** button is an alternative.
6. Reset the object scene. At A pose, **release and hold right A for 1 second** to start the autonomous policy and recording. The runner records camera views, measured robot state, policy actions, and a `source: policy` tag. The web Start button is an alternative.
7. At the first mistake, **tap right A or left X on PICO**, or use **Intervene now** in the web console. This immediately freezes policy output and holds the current arm and hand pose. Release A if it was used to pause, then **tap right A again** to enter human standby. The robot stays still for **two seconds**. After the countdown, the arms remain still in **Align both wrists**. Match the left and right PICO wrist poses to the held robot wrists. The PICO overlay and web console show position and angle errors for each side. Both sides must stay within **6 cm and 40° for 0.3 seconds** before **right A** or the web **Wrists aligned** button can enable correction. If either side leaves that range or tracking becomes stale, confirmation is blocked. Keep both grips released during alignment.
8. After alignment and A confirmation, **hold the left or right controller grip** to move only that arm. The press captures the processed PICO wrist pose and measured robot wrist pose as a zero-motion anchor; later motion is measured in the H2 IK waist frame. Releasing a grip freezes that arm. Regripping sets a new anchor at its current location. A grip held across the confirmation is ignored until released and pressed again. The index trigger changes that hand's grasp only while its grip is held, starting from the trigger position at the grip press. Active correction frames are tagged `source: human`, and the saved intervention records the alignment errors. Start any first physical motion with a very small controller movement and verify the robot response before continuing.
9. Once the human correction ends, **tap left X** to freeze the corrected pose and return control to the reset policy. You can also end while still in human control: **tap right A** to save success, **tap right B** to save failure, or hold **left Y for 1 second** to discard. After returning to policy, right A saves success, right B saves failure, and left X requests another correction. The PICO displays Saving until the SSD writer completes. The arms hold position without starting another trial.
10. For another trial, clear the scene and arm path, release A after labeling, then **hold right A for 1.5 seconds** at Episode saved. The runner opens the hands, moves to A pose, primes GR00T if selected, and waits for another deliberate start command. For the final trial, use **Park arms and release control** in the web console after checking the park path. Any fault or operator HOLD remains latched and requires Park plus hand-service reset before reconnecting.

**HOLD** (web button, PICO left Y held for 1 second outside human correction, or keyboard Space/S/Ctrl-C) freezes both arms and hands at their current position. During human correction, left Y discards the episode. HOLD is not a safety-rated stop; the physical E-stop remains essential. Camera, hand, tracking, disk, action-age, joint-limit, and tracking-error faults also latch HOLD. The runner never resumes policy automatically.

## Data and fine-tuning

Each successful or failed episode uses the existing `EpisodeWriter` format: `episode_XXXX/data.json`, `colors/*.jpg`, and `meta.json`. `meta.json` stores the outcome, model, checkpoint, prompt, takeover time, and policy/human frame counts. `data.json` stores `source: policy` or `source: human` per frame and the 16D arm/grasp action. Only human frames should be used as imitation targets; the policy prefix is context for review and diagnosis.

After transferring the SSD to the training machine, inspect and convert a reviewed set:

```bash
cd h2_train
uv run convert_to_lerobot.py inspect /path/to/h2_corrections/<name>
uv run convert_to_lerobot.py convert /path/to/h2_corrections/<name> \
  --frame-source human --labels success --cameras head_left,wrist_left,wrist_right \
  --image-size 320 --no-tactile --out /path/to/corrections_lerobot \
  --repo-id parclab/h2_corrections
```

Review the `meta.json` labels and frames before fine-tuning. The console does not start a fine-tune job; that remains a separate offline training step.

## PC2 troubleshooting

If **Connect correction runner** fails, inspect `/tmp/h2_correction_dashboard.log` on PC2. The web console shows whether PC2, Thor, the cameras/hands, model server, SSD, PICO tunnel, and PICO service are available. The PICO service on port 8012 starts inside the correction runner, so it is expected to be offline before that runner connects. For a stale PICO view, reopen the current VR page only while the runner is at its side or A pose; do not reload during an active policy or correction segment.
