"""H2 + Sharpa teleop sandbox in Isaac Lab: follow joint targets streamed over UDP
by pico_teleop/h2_pico_teleop.py, in real time, with the bottle/table scene.

    isaac/run.sh isaac/h2_teleop_sim.py                 # GUI window on the host display (--viz kit)
    isaac/run.sh isaac/h2_teleop_sim.py --headless      # no window (e.g. to test the link)
    isaac/run.sh isaac/h2_teleop_sim.py --teleimager    # for xr_teleoperate: head view + h2_dds_sim_bridge.py
    isaac/run.sh isaac/h2_teleop_sim.py --pico_video    # also stream the head stereo view to the PICO
        (PC: adb reverse tcp:13579 tcp:13579; adb forward tcp:12345 tcp:12345.
         App: Remote Vision source ZEDMINI -> Listen -> 127.0.0.1)

Packets: JSON {"names": [...], "q": [...], "reset": bool}; names are Pinocchio joint
names (same as the URDF). The latest packet wins; with no packets the robot holds.
Pelvis is fixed (no balance controller), as in h2_bottle_sim.py.
"""
import argparse
import os
import sys

from isaaclab.app import AppLauncher

ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, default=47000)
ap.add_argument("--mode", choices=("one", "two", "box"), default="one",
                help="one large bottle / one small bottle per hand / thin cylinder to put into an open box")
ap.add_argument("--bottle_x", type=float, default=0.45)
ap.add_argument("--bottle_y", type=float, default=0.15, help="mode two: bottles at +/-y")
ap.add_argument("--radius", type=float, default=None, help="cylinder radius (m); default per mode")
ap.add_argument("--box_y", type=float, default=0.18, help="mode box: box at +y (robot's left), cylinder at -y")
ap.add_argument("--mass", type=float, default=0.3)
ap.add_argument("--friction", type=float, default=1.2)
ap.add_argument("--head_pitch", type=float, default=0.6)
ap.add_argument("--hz", type=int, default=60)
ap.add_argument("--substeps", type=int, default=4)
ap.add_argument("--auto_reset_s", type=float, default=1.0, help="put a fallen bottle back after this long (0 = off)")
ap.add_argument("--pico_video", action="store_true", help="stream the robot head stereo view to XRoboToolkit")
ap.add_argument("--video_fps", type=int, default=30)
ap.add_argument("--eye_hfov", type=float, default=90.0, help="per-eye horizontal FOV of the streamed view (deg)")
ap.add_argument("--teleimager", action="store_true",
                help="serve the head stereo view to xr_teleoperate (teleimager protocol, ports 60000/55555)")
ap.add_argument("--state_addr", default="127.0.0.1:47002",
                help="UDP host:port to send joint states to (h2_dds_sim_bridge.py); '' = off")
ap.add_argument("--seconds", type=float, default=0.0, help="stop after this long (0 = run until closed)")
AppLauncher.add_app_launcher_args(ap)
argv = sys.argv[1:]
if "--headless" not in argv and not any(a.startswith(("--viz", "--visualizer")) for a in argv):
    argv += ["--viz", "kit"]  # Isaac Lab 3 is headless unless a visualizer is requested
if "--device" not in argv:
    argv += ["--device", "cpu"]  # one robot: CPU PhysX ~6 ms/loop vs ~31 ms on the GPU pipeline
if ("--pico_video" in argv or "--teleimager" in argv) and "--enable_cameras" not in argv:
    argv.append("--enable_cameras")
args = ap.parse_args(argv)
app = AppLauncher(args).app

import json
import socket
import time

import numpy as np
import torch

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import Articulation, ArticulationCfg, RigidObject, RigidObjectCfg
from isaaclab.sensors import Camera, CameraCfg

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PELVIS_Z = 1.039

ROBOT = ArticulationCfg(
    prim_path="/World/Robot",
    spawn=sim_utils.UrdfFileCfg(
        asset_path=os.path.join(HERE, "h2_sharpa.urdf"), fix_base=True,
        usd_dir=os.path.join(HERE, "isaac/usd"), force_usd_conversion=False,
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False, solver_position_iteration_count=16, solver_velocity_iteration_count=4),
    ),
    init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, PELVIS_Z), joint_pos={".*": 0.0}),
    actuators={
        "body": ImplicitActuatorCfg(joint_names_expr=[".*_hip_.*", ".*_knee_joint", ".*_ankle_.*", "waist_.*", "head_.*"],
                                    stiffness=1000.0, damping=100.0),
        # stiff enough to track teleop targets closely: 400/40 lagged ~0.1 s (damping/stiffness)
        "arms": ImplicitActuatorCfg(joint_names_expr=[".*_shoulder_.*", ".*_elbow_joint", ".*_wrist_.*"],
                                    stiffness=2000.0, damping=60.0),
        "hands": ImplicitActuatorCfg(joint_names_expr=[".*_(thumb|index|middle|ring|pinky)_.*"],
                                     stiffness=4.0, damping=0.2, effort_limit_sim=2.0),
    },
)
BOTTLE_R = args.radius or {"one": 0.08, "two": 0.033, "box": 0.025}[args.mode]
BOTTLE_H = {"one": 0.25, "two": 0.20, "box": 0.18}[args.mode]
BOX_IN, BOX_WALL, BOX_H = 0.14, 0.01, 0.10  # mode box: open-top box, inner side / wall / height (m)


def bottle_cfg(name, pos):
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
        init_state=RigidObjectCfg.InitialStateCfg(pos=pos),
    )


# Robot head: the URDF "camera" frame on head_yaw_link is the LEFT eye of the stereo pair, 60 mm
# baseline (as in h2_bottle_sim.py). The streamed view is rectified pinhole, not the real 140 deg
# fisheye, because that is what the headset can display without distortion.
HEAD = "Geometry/pelvis/waist_yaw_link/waist_roll_link/torso_link/head_pitch_link/head_yaw_link"
EYES = {"left": (0.08667, 0.03, 0.0099), "right": (0.08667, -0.03, 0.0099)}
EYE_W, EYE_H = (640, 480) if args.teleimager else (1280, 720)  # teleimager default head shape [480, 1280]


def as_torch(x):
    return x.torch if hasattr(x, "torch") else x


def main():
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=1.0 / (args.hz * args.substeps),
                                                              render_interval=args.substeps, device=args.device))
    sim_utils.GroundPlaneCfg().func("/World/ground", sim_utils.GroundPlaneCfg())
    sim_utils.DomeLightCfg(intensity=2000.0).func("/World/light", sim_utils.DomeLightCfg(intensity=2000.0))
    sim_utils.DistantLightCfg(intensity=2500.0, angle=1.0).func(
        "/World/sun", sim_utils.DistantLightCfg(intensity=2500.0), orientation=(0.3, 0.2, 0.0, 0.93))

    bz = PELVIS_Z + 0.13  # same table height as h2_bottle_sim.py
    table_top = bz - BOTTLE_H / 2
    table = sim_utils.CuboidCfg(size=(0.40, 0.90, 0.04), collision_props=sim_utils.CollisionPropertiesCfg(),
                                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.55, 0.42, 0.3)))
    table.func("/World/table", table, translation=(args.bottle_x, 0.0, table_top - 0.02))
    if args.mode == "one":
        spots = {"bottle": (args.bottle_x, 0.0, bz + 0.001)}
    elif args.mode == "box":
        spots = {"cylinder": (args.bottle_x, -args.box_y, bz + 0.001)}
        # static open-top box (colliders without rigid body): floor + 4 walls
        bx, by = args.bottle_x, args.box_y
        o = BOX_IN / 2 + BOX_WALL / 2
        parts = {"floor": ((BOX_IN + 2 * BOX_WALL,) * 2 + (BOX_WALL,), (0, 0, BOX_WALL / 2)),
                 "wall_xp": ((BOX_WALL, BOX_IN + 2 * BOX_WALL, BOX_H), (o, 0, BOX_H / 2)),
                 "wall_xn": ((BOX_WALL, BOX_IN + 2 * BOX_WALL, BOX_H), (-o, 0, BOX_H / 2)),
                 "wall_yp": ((BOX_IN, BOX_WALL, BOX_H), (0, o, BOX_H / 2)),
                 "wall_yn": ((BOX_IN, BOX_WALL, BOX_H), (0, -o, BOX_H / 2))}
        for pn, (size, (dx, dy, dz)) in parts.items():
            c = sim_utils.CuboidCfg(size=size, collision_props=sim_utils.CollisionPropertiesCfg(),
                                    physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=0.6, dynamic_friction=0.6),
                                    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.85, 0.55, 0.15)))
            c.func(f"/World/box/{pn}", c, translation=(bx + dx, by + dy, table_top + dz))
    else:
        spots = {"bottle_left": (args.bottle_x, args.bottle_y, bz + 0.001),
                 "bottle_right": (args.bottle_x, -args.bottle_y, bz + 0.001)}
    bottles = {n: RigidObject(bottle_cfg(n, p)) for n, p in spots.items()}
    robot = Articulation(ROBOT)
    eyes, video, imager = {}, None, None
    if args.pico_video or args.teleimager:
        import math
        aperture = 20.955
        focal = aperture / (2 * math.tan(math.radians(args.eye_hfov) / 2))
        for eye, pos in EYES.items():
            eyes[eye] = Camera(CameraCfg(
                prim_path=f"/World/Robot/{HEAD}/pico_{eye}_eye", update_period=0.0, width=EYE_W, height=EYE_H,
                data_types=["rgb"], offset=CameraCfg.OffsetCfg(pos=pos, rot=(0.0, 0.0, 0.0, 1.0), convention="world"),
                spawn=sim_utils.PinholeCameraCfg(focal_length=focal, horizontal_aperture=aperture,
                                                 clipping_range=(0.02, 20.0))))
    if args.pico_video:
        from pico_video import PicoVideoServer
        video = PicoVideoServer(width=2 * EYE_W, height=EYE_H, fps=args.video_fps, connect_host="127.0.0.1",
                                log=lambda m: print(m, flush=True))
        video.start()
    if args.teleimager:
        from teleimager_sim import TeleimagerSimServer
        imager = TeleimagerSimServer(width=2 * EYE_W, height=EYE_H, binocular=True, fps=args.video_fps,
                                     log=lambda m: print(m, flush=True))

    sim.reset()
    sim.set_camera_view(eye=(1.6, -1.3, 1.9), target=(0.3, 0.0, 1.15))

    names = robot.joint_names
    head_pitch = names.index("head_pitch_joint")
    arm_cols = np.array([i for i, n in enumerate(names) if any(k in n for k in ("shoulder", "elbow", "wrist"))])
    hand_cols = np.array([i for i, n in enumerate(names) if any(k in n for k in ("thumb", "index", "middle", "ring", "pinky"))])
    target = np.zeros(len(names), np.float32)
    target[head_pitch] = args.head_pitch
    col = None  # packet index for each sim joint

    def reset_bottles():
        for n, b in bottles.items():
            pose = torch.tensor([[*spots[n], 0.0, 0.0, 0.0, 1.0]], device=sim.device)  # xyzw
            b.write_root_pose_to_sim_index(root_pose=pose)
            b.write_root_velocity_to_sim_index(root_velocity=torch.zeros((1, 6), device=sim.device))

    def reset_scene():
        t = torch.tensor(target, device=sim.device)[None]
        robot.write_joint_position_to_sim_index(position=t)
        robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(t))
        reset_bottles()

    def bottle_lost(n, b):
        """Off the table: fell below its top or slid off the edge."""
        p = as_torch(b.data.root_pos_w)[0].cpu().numpy()
        return p[2] < spots[n][2] - 0.08 or abs(p[0] - args.bottle_x) > 0.25 or abs(p[1]) > 0.5

    reset_scene()
    lost_since = None
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("0.0.0.0", args.port))
    sock.setblocking(False)
    print(f"[teleop-sim] listening on UDP :{args.port}; run pico_teleop/h2_pico_teleop.py", flush=True)
    state_dest = None
    if args.state_addr:
        host, port = args.state_addr.rsplit(":", 1)
        state_dest = (host, int(port))
    t_frame = 0.0
    n_loop = 0
    prof = [0.0, 0.0, 0.0]  # physics, render, camera readout (s, per print period)

    dt = 1.0 / args.hz
    t_start = last_rx = t_print = time.time()
    n_rx = 0
    first = True
    while app.is_running():
        t_loop = time.time()
        pkt = None
        while True:  # drain, keep the newest
            try:
                pkt = sock.recv(65536)
                n_rx += 1
            except BlockingIOError:
                break
        if pkt is not None:
            msg = json.loads(pkt)
            if col is None:
                missing = [n for n in names if n not in msg["names"]]
                assert not missing, f"packet lacks joints {missing[:5]}"
                col = np.array([msg["names"].index(n) for n in names])
            target = np.asarray(msg["q"], np.float32)[col]
            target[head_pitch] = args.head_pitch
            last_rx = t_loop
            if first or msg.get("reset"):
                reset_scene()
                first = False
        n_loop += 1
        tp0 = time.time()
        tt = torch.tensor(target, device=sim.device)[None]
        for _ in range(args.substeps):
            robot.set_joint_position_target_index(target=tt)
            robot.write_data_to_sim()
            sim.step(render=False)
            robot.update(sim.get_physics_dt())
            for b in bottles.values():
                b.update(sim.get_physics_dt())
        tp1 = time.time()
        sim.render()
        tp2 = time.time()
        prof[0] += tp1 - tp0
        prof[1] += tp2 - tp1
        if state_dest is not None:
            q = as_torch(robot.data.joint_pos)[0].cpu().numpy()
            dq = as_torch(robot.data.joint_vel)[0].cpu().numpy()
            sock.sendto(json.dumps({"names": names, "q": q.tolist(), "dq": dq.tolist()}).encode(), state_dest)
        want_video = video is not None and video.streaming
        if (want_video or imager is not None) and t_loop - t_frame >= 1.0 / args.video_fps:
            t_frame = t_loop
            imgs = []
            for eye in ("left", "right"):
                eyes[eye].update(dt)
                imgs.append(as_torch(eyes[eye].data.output["rgb"])[0, ..., :3])
            frame = torch.cat(imgs, dim=1).to(torch.uint8).cpu().numpy()
            if want_video:
                video.push(frame)
            if imager is not None:
                imager.publish(frame)
            prof[2] += time.time() - tp2

        if any(bottle_lost(n, b) for n, b in bottles.items()):
            lost_since = lost_since or t_loop
            if t_loop - lost_since > args.auto_reset_s > 0:
                print("[teleop-sim] bottle off the table -> put back", flush=True)
                reset_bottles()
                lost_since = None
        else:
            lost_since = None

        if args.mode == "box":
            p = as_torch(bottles["cylinder"].data.root_pos_w)[0].cpu().numpy()
            inside = (abs(p[0] - args.bottle_x) < BOX_IN / 2 and abs(p[1] - args.box_y) < BOX_IN / 2
                      and p[2] < table_top + BOX_H + BOTTLE_H / 2)
            if inside != getattr(main, "in_box", False):
                print("[teleop-sim] cylinder IN THE BOX" if inside else "[teleop-sim] cylinder out of the box", flush=True)
                main.in_box = inside
        if t_loop - t_print > 1.0:
            zs = " ".join(f"{n} z={as_torch(b.data.root_pos_w)[0, 2].item() - spots[n][2]:+.3f}"
                          for n, b in bottles.items())
            link = "no packets yet" if col is None else f"{n_rx} pkts/s, last {1000 * (t_loop - last_rx):.0f} ms ago"
            err = np.abs(as_torch(robot.data.joint_pos)[0].cpu().numpy() - target)
            ms = [1000 * v / max(n_loop, 1) for v in prof]
            print(f"[teleop-sim] loop {n_loop / (t_loop - t_print):.0f} Hz (physics {ms[0]:.1f} render {ms[1]:.1f} "
                  f"cams {ms[2]:.1f} ms) | {link} | max |q-target| arm {np.degrees(err[arm_cols].max()):.1f} deg "
                  f"hand {np.degrees(err[hand_cols].max()):.1f} deg | lift {zs}", flush=True)
            n_rx, n_loop, t_print = 0, 0, t_loop
            prof[:] = [0.0, 0.0, 0.0]
        if args.seconds and t_loop - t_start > args.seconds:
            break
        time.sleep(max(0.0, dt - (time.time() - t_loop)))


main()
app.close()
