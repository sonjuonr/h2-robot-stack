# H2 + Sharpa Wave bimanual IK

Scripted IK baseline for bimanual bottle grasping, used before trying RL. Simulation and offline code only; nothing here sends commands to the robot.

## Setup

```bash
cd h2_ik
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python pin numpy matplotlib trimesh
# models (already cloned under third_party/)
#   unitree_ros (sparse: robots/h2_description), sharpa-urdf-usd-xml (+ git lfs pull for wave_01 hand meshes)
.venv/bin/python build_urdf.py          # -> h2_sharpa.urdf (31 body + 2x22 hand = 75 DoF)
```

## Run

```bash
.venv/bin/python bottle_demo.py --mode two     # each hand grasps its own bottle (default +/-0.18 m)
.venv/bin/python bottle_demo.py --mode one     # both palms clamp one large bottle on the midline
.venv/bin/python bottle_demo.py --mode two --x 0.45 --y 0.15 --z 0.10 --radius 0.035
.venv/bin/python viz_hand.py out/bottle_two.npz --step -1 --side left   # close-up render
```

Coordinates are in the pelvis frame: x forward, y left, z up. Phases are pregrasp (10 cm out along the palm normal), grasp, close fingers, and lift (+10 cm). The trajectory runs at 30 Hz for 7 s.

`out/bottle_<mode>.npz` contains:

| key | shape | meaning |
|---|---|---|
| `t` | (N,) | time in seconds |
| `arm` | (N, 14) | left 7 then right 7, order in `arm_joint_names` |
| `hands` | (N, 2, 22) | [left, right] x 22 in **Sharpa SDK index order** (see `HAND_JOINTS`), radians |
| `q_full` | (N, 75) | full Pinocchio configuration |
| `err` | (N, 4) | IK position error L/R (m), rotation error L/R (rad) |
| `phase` | (N,) | phase name for each step |

## Files

- `build_urdf.py` builds the combined URDF from H2 and the two Sharpa hands. It replaces H2's stock hand on `<side>_hand_link` with Sharpa `*_with_flange`.
- `h2_ik.py` contains `H2SharpaIK`:
  - `solve()` is damped least-squares IK on both 7-DoF arms (waist optional) with joint limits and posture regularisation.
  - `close_on_cylinder()` closes each finger until it touches the bottle.
  - `_oppose_thumb()` grid-searches a thumb pose that doesn't penetrate the bottle or the hand.
- `bottle_demo.py` builds the waypoints, runs IK per step, checks limits and self-collision, and renders PNGs.

## Current results

- **Arm IK**: about 1 mm and 0° error on every step, with more than 10° from limits except wrist pitch at about 8–10° in `two` mode. There are no arm/body/hand-hand self-collisions.
- **Fingers**: index–pinky wrap until contact at about 55–60% of the `wrap` preset for a 66 mm bottle.
- **Thumb (weak point)**: it does not reach the far side of a vertical bottle with this palm-sideways approach. It ends up resting on top of the hand, so the grasp is mostly palm plus fingers. One thumb-internal mesh contact (PP vs elastomer) remains on the right hand.

## Known gaps / TODO before real use

1. **Mount transform is a placeholder.** `MOUNT_XYZ/RPY` in `build_urdf.py` attach the flange directly on `hand_link`. Measure the real adapter plate.
2. **The wrist camera and bracket are not modelled.** Add them as collision boxes, plus a camera frame with HFOV 196° and VFOV 154°.
3. **Grasp quality is kinematic only.** Nothing here models friction or forces. Validate in Isaac Sim / Isaac Lab with physics, and tune the thumb approach. Another option is a top-down or angled approach so the thumb can oppose.
4. **The bottle pose must come from perception.** On the real robot that means AprilTag / FoundationPose from the head or wrist cameras.
5. **Before sending any trajectory to hardware**, replay it slowly with the safety checks from `H2_Sharpa_Hands_Guide.md`. Those checks are speed/current caps, fresh-feedback checks, a tracking-error stop and final disable.

## Isaac Lab (physics + cameras)

```bash
.venv/bin/python bottle_demo.py --mode one --x 0.45        # -> out/bottle_one.npz
isaac/run.sh isaac/h2_bottle_sim.py --headless --enable_cameras --mode one
# -> out/sim/one/{head,wrist_left,wrist_right,overview}.mp4, bottles.csv
```

`isaac/run.sh` runs the scripts in the `parklab-robolab:isaac6.0.1` image (Isaac Sim 6.0.1, Isaac Lab 6.1) on the local RTX 5090.

The scene in `isaac/h2_bottle_sim.py`:

- **Robot**: the pelvis is fixed at 1.039 m with no balance controller. Self-collision is off.
- **Actuators**: implicit PD on all joints. Hand joints are limited to 2 N·m.
- **Grasp force**: the fingers are commanded 0.25 rad past contact so they squeeze.
- **Cameras**: H2 Plus spec FOVs with an equidistant fisheye model.
  - Head camera: 140°×108° on the URDF `camera` frame, head pitch 0.6 rad.
  - Head camera: the URDF `camera` frame is the **left eye** of the stereo pair (60 mm baseline).
  - Wrist cameras: SENSING SG3S-ISX031C-GMSL2F-H190XA, 196°×154°. The pose is **estimated from photos**: thumb side, 8.5 cm off the hand axis, at the wrist-ring level, tilted 10° toward the hand. The pose is set in `build_urdf.WRIST_CAM_*`, and the camera body (25×25×18.6 mm box plus lens) and clamp are in the URDF as visual and collision geometry.

Result (`--mode one`, 16 cm × 25 cm, 0.3 kg, μ = 1.2):

- The bottle lifts **9.5 cm of 10 cm** and holds for 2 s.
- The head camera sees both hands and the bottle.
- `--mode two` (one 66 mm bottle per hand) **fails**. Without thumb opposition the fingers tip the bottles over.
