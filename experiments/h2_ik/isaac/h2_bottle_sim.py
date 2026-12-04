"""H2 + Sharpa hands in Isaac Lab: replay the IK bottle-grasp trajectory with
physics and record the head camera, both wrist cameras and an overview view.

    isaac/run.sh isaac/h2_bottle_sim.py --headless --enable_cameras [--traj out/bottle_two.npz]

Pelvis is fixed at standing height (no balance controller). Cameras use the
H2 Plus spec FOVs with an equidistant fisheye model: head 140 x ~108 deg,
wrist 196 x ~154 deg. Their mounting poses are estimates (see CAMERAS).
"""
import argparse
import os

from isaaclab.app import AppLauncher

ap = argparse.ArgumentParser()
ap.add_argument("--traj", default=None, help="default out/bottle_<mode>.npz")
ap.add_argument("--mode", choices=("two", "one"), default="one", help="must match bottle_demo.py --mode")
ap.add_argument("--bottle_x", type=float, default=None, help="default 0.40 (two) / 0.45 (one), match bottle_demo.py --x")
ap.add_argument("--bottle_y", type=float, default=0.12, help="mode two: bottles at +/-y (match bottle_demo.py --y)")
ap.add_argument("--bottle_r", type=float, default=None, help="bottle radius, default 0.033 (two) / 0.08 (one), match bottle_demo.py")
ap.add_argument("--bottle_h", type=float, default=None, help="bottle height, default 0.20 (two) / 0.25 (one)")
ap.add_argument("--mass", type=float, default=0.3)
ap.add_argument("--friction", type=float, default=1.2)
ap.add_argument("--out", default="out/sim")
ap.add_argument("--head_pitch", type=float, default=0.6, help="rad, + looks down (H2 range -0.52..0.84)")
ap.add_argument("--squeeze", type=float, default=0.25, help="rad past contact commanded on closing finger joints")
ap.add_argument("--hold_s", type=float, default=2.0)
ap.add_argument("--img_width", type=int, default=640)
ap.add_argument("--ov_eye", type=float, nargs=3, default=(1.9, -1.5, 1.85), help="overview camera position")
ap.add_argument("--ov_target", type=float, nargs=3, default=(0.3, 0.0, 1.15))
AppLauncher.add_app_launcher_args(ap)
args = ap.parse_args()
app = AppLauncher(args).app

import math

import imageio.v2 as imageio
import numpy as np
import torch

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import Articulation, ArticulationCfg, RigidObject, RigidObjectCfg
from isaaclab.sensors import Camera, CameraCfg

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import sys
sys.path.insert(0, HERE)
from build_urdf import WRIST_CAM_PITCH_DEG, WRIST_CAM_XYZ  # noqa: E402  (one source for the wrist-camera pose)
PELVIS_Z = 1.039  # pelvis above the soles with straight legs (from the URDF meshes)
HZ = 30
SUBSTEPS = 8

ROBOT = ArticulationCfg(
    prim_path="/World/Robot",
    spawn=sim_utils.UrdfFileCfg(
        asset_path=os.path.join(HERE, "h2_sharpa.urdf"), fix_base=True,
        usd_dir=os.path.join(HERE, "isaac/usd"), force_usd_conversion=True,
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False, solver_position_iteration_count=16, solver_velocity_iteration_count=4),
    ),
    init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, PELVIS_Z), joint_pos={".*": 0.0}),
    actuators={
        "body": ImplicitActuatorCfg(joint_names_expr=[".*_hip_.*", ".*_knee_joint", ".*_ankle_.*", "waist_.*", "head_.*"],
                                    stiffness=1000.0, damping=100.0),
        "arms": ImplicitActuatorCfg(joint_names_expr=[".*_shoulder_.*", ".*_elbow_joint", ".*_wrist_.*"],
                                    stiffness=400.0, damping=40.0),
        # Sharpa max fingertip force is ~20 N; ~1-2 N*m per finger joint
        "hands": ImplicitActuatorCfg(joint_names_expr=[".*_(thumb|index|middle|ring|pinky)_.*"],
                                     stiffness=4.0, damping=0.2, effort_limit_sim=2.0),
    },
)

BOTTLE_R = args.bottle_r or (0.033 if args.mode == "two" else 0.08)
BOTTLE_H = args.bottle_h or (0.20 if args.mode == "two" else 0.25)


def bottle_cfg(name, xy, z_center):
    return RigidObjectCfg(
        prim_path=f"/World/{name}",
        spawn=sim_utils.CylinderCfg(
            radius=BOTTLE_R, height=BOTTLE_H, axis="Z",
            rigid_props=sim_utils.RigidBodyPropertiesCfg(),
            mass_props=sim_utils.MassPropertiesCfg(mass=args.mass),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=args.friction, dynamic_friction=args.friction),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.1, 0.45, 0.85)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(xy[0], xy[1], z_center)),
    )


def fisheye(width, hfov_deg, vfov_deg, max_fov):
    """Equidistant f-theta lens: theta = b * r (r in pixels from centre)."""
    height = 2 * int(round(width * vfov_deg / hfov_deg / 2))  # even for H.264
    b = math.radians(hfov_deg / 2) / (width / 2)
    return height, sim_utils.FisheyeCameraCfg(
        projection_type="fisheyePolynomial", clipping_range=(0.02, 20.0),
        fisheye_nominal_width=float(width), fisheye_nominal_height=float(height),
        fisheye_optical_centre_x=width / 2, fisheye_optical_centre_y=height / 2,
        fisheye_max_fov=max_fov, fisheye_polynomial_a=0.0, fisheye_polynomial_b=b)


def pitch_quat(deg):
    """Rotation about +y (positive tilts the +x view axis toward -z), xyzw."""
    h = math.radians(deg) / 2
    return (0.0, math.sin(h), 0.0, math.cos(h))


HAND_X = {"left": 0.05771524, "right": 0.05824125}  # <side>_hand_joint origin in H2.urdf
ARM = "Geometry/pelvis/waist_yaw_link/waist_roll_link/torso_link/{s}_shoulder_pitch_link/{s}_shoulder_roll_link/" \
      "{s}_shoulder_yaw_link/{s}_elbow_link/{s}_wrist_roll_link/{s}_wrist_pitch_link/{s}_wrist_yaw_link"
HEAD = "Geometry/pelvis/waist_yaw_link/waist_roll_link/torso_link/head_pitch_link/head_yaw_link"

# name: (parent prim under /World/Robot, offset xyz in parent, rot xyzw ("world" convention: +x forward, +z up), fov)
# head: the URDF "camera" frame on head_yaw_link = the LEFT eye of the stereo pair (baseline 60 mm, y = +0.03).
# wrist: SENSING SG3S-ISX031C-GMSL2F-H190XA (3MP, 196 x 154 deg), pose from build_urdf.WRIST_CAM_* (in
#        hand_link; hand_link sits HAND_X along wrist_yaw_link). The camera body/clamp are in the URDF.
CAMERAS = {
    "head": (HEAD, (0.08667, 0.03, 0.0099), (0.0, 0.0, 0.0, 1.0), (140.0, 108.0, 150.0)),
    **{f"wrist_{s}": (ARM.format(s=s), (HAND_X[s] + WRIST_CAM_XYZ[0], WRIST_CAM_XYZ[1], WRIST_CAM_XYZ[2]),
                      pitch_quat(WRIST_CAM_PITCH_DEG), (196.0, 154.0, 200.0)) for s in ("left", "right")},
}


def main():
    args.out = os.path.join(args.out, args.mode)
    os.makedirs(args.out, exist_ok=True)
    traj = np.load(args.traj or os.path.join(HERE, f"out/bottle_{args.mode}.npz"))
    q_names = [str(n) for n in traj["q_names"]]
    Q = traj["q_full"]
    phase = [str(p) for p in traj["phase"]]

    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=1.0 / (HZ * SUBSTEPS), render_interval=SUBSTEPS,
                                                              device=args.device))
    sim_utils.GroundPlaneCfg().func("/World/ground", sim_utils.GroundPlaneCfg())
    sim_utils.DomeLightCfg(intensity=2000.0, color=(0.9, 0.9, 0.9)).func("/World/light", sim_utils.DomeLightCfg(intensity=2000.0))
    sim_utils.DistantLightCfg(intensity=2500.0, angle=1.0).func(
        "/World/sun", sim_utils.DistantLightCfg(intensity=2500.0), orientation=(0.3, 0.2, 0.0, 0.93))

    # bottles where the IK trajectory grasps them (pelvis frame -> world), grasp ~2 cm above bottle centre
    grasp_z = PELVIS_Z + 0.15
    bz = grasp_z - 0.02
    table_top = bz - BOTTLE_H / 2
    table = sim_utils.CuboidCfg(size=(0.40, 0.90, 0.04), collision_props=sim_utils.CollisionPropertiesCfg(),
                                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.55, 0.42, 0.3)))
    table.func("/World/table", table, translation=(0.45, 0.0, table_top - 0.02))
    bx = args.bottle_x or (0.40 if args.mode == "two" else 0.45)
    if args.mode == "two":
        bottles = [RigidObject(bottle_cfg("bottle_left", (bx, args.bottle_y), bz + 0.001)),
                   RigidObject(bottle_cfg("bottle_right", (bx, -args.bottle_y), bz + 0.001))]
    else:
        bottles = [RigidObject(bottle_cfg("bottle", (bx, 0.0), bz + 0.001))]

    robot = Articulation(ROBOT)
    cams = {}
    for name, (parent, pos, rot, (hfov, vfov, maxfov)) in CAMERAS.items():
        h, spawn = fisheye(args.img_width, hfov, vfov, maxfov)
        cams[name] = Camera(CameraCfg(prim_path=f"/World/Robot/{parent}/{name}_cam", update_period=0.0,
                                      width=args.img_width, height=h, data_types=["rgb"], spawn=spawn,
                                      offset=CameraCfg.OffsetCfg(pos=pos, rot=rot, convention="world")))
    over_spawn = sim_utils.PinholeCameraCfg(focal_length=18.0, horizontal_aperture=20.955, clipping_range=(0.05, 20.0))
    cams["overview"] = Camera(CameraCfg(prim_path="/World/overview_cam", update_period=0.0, width=args.img_width,
                                        height=int(args.img_width * 9 / 16), data_types=["rgb"], spawn=over_spawn))

    sim.reset()
    cams["overview"].set_world_poses_from_view(torch.tensor([list(args.ov_eye)], device=sim.device),
                                               torch.tensor([list(args.ov_target)], device=sim.device))

    names = robot.joint_names
    col = np.array([q_names.index(n) for n in names])
    hand_cols = np.array([i for i, n in enumerate(names) if any(f in n for f in ("thumb", "index", "middle", "ring", "pinky"))])
    head_pitch = names.index("head_pitch_joint")

    def target_from(q):
        t = q[col].copy()
        t[head_pitch] = args.head_pitch
        return t

    # squeeze: push closing finger joints a bit past the contact angle so PD produces grip force
    q_close = Q[-1][col]
    squeeze = np.zeros(len(names))
    squeeze[hand_cols] = np.where(q_close[hand_cols] > 0.05, args.squeeze, 0.0)
    squeeze[names.index("left_thumb_CMC_AA")] = squeeze[names.index("right_thumb_CMC_AA")] = 0.0

    q0 = torch.tensor(target_from(Q[0]), dtype=torch.float32, device=sim.device)[None]
    robot.write_joint_position_to_sim_index(position=q0)
    robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(q0))

    writers = {n: imageio.get_writer(os.path.join(args.out, f"{n}.mp4"), fps=HZ, codec="libx264", quality=8,
                                     macro_block_size=1) for n in cams}
    log = []
    steps = len(Q) + int(args.hold_s * HZ)
    # settle with the first pose
    for _ in range(HZ):
        robot.set_joint_position_target_index(target=q0)
        robot.write_data_to_sim(); sim.step(); robot.update(sim.get_physics_dt())
    for k in range(steps):
        i = min(k, len(Q) - 1)
        tgt = target_from(Q[i])
        if phase[i] in ("close", "lift") or k >= len(Q):
            frac = 1.0 if phase[i] == "lift" or k >= len(Q) else (sum(p == "close" for p in phase[:i + 1]) / phase.count("close"))
            tgt = tgt + frac * squeeze
        tt = torch.tensor(tgt, dtype=torch.float32, device=sim.device)[None]
        for _ in range(SUBSTEPS):
            robot.set_joint_position_target_index(target=tt)
            robot.write_data_to_sim()
            sim.step(render=False)
            robot.update(sim.get_physics_dt())
            for b in bottles:
                b.update(sim.get_physics_dt())
        sim.render()
        for n, c in cams.items():
            c.update(1.0 / HZ)
            img = c.data.output["rgb"][0, ..., :3]
            img = img.torch if hasattr(img, "torch") else img
            writers[n].append_data(img.detach().cpu().numpy().astype(np.uint8))
        bpos = [b.data.root_pos_w for b in bottles]
        bpos = [(p.torch if hasattr(p, "torch") else p)[0].cpu().numpy() for p in bpos]
        log.append([k / HZ] + [v for p in bpos for v in p])
        if k % 30 == 0:
            print(f"t={k / HZ:5.2f}s phase={phase[i] if k < len(Q) else 'hold':8s} bottle z " +
                  " ".join(f"{p[2]:.3f}" for p in bpos), flush=True)
    for w in writers.values():
        w.close()
    log = np.array(log)
    np.savetxt(os.path.join(args.out, "bottles.csv"), log, delimiter=",",
               header="t," + ",".join(f"x{j},y{j},z{j}" for j in range(len(bottles))), comments="")
    dz = [log[-1, 3 + 3 * j] - (bz + 0.001) for j in range(len(bottles))]
    print("RESULT bottle lift " + "  ".join(f"{d * 100:.1f} cm" for d in dz) + "  (commanded lift 10 cm)")
    print("videos:", {n: os.path.join(args.out, f"{n}.mp4") for n in cams})


main()
app.close()
