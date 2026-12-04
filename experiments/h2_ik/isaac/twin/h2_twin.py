"""H2 Plus digital twin in Isaac Sim 6.1: walks between stations, then copies the real robot's upper body.

Lower body: NVIDIA's H2 velocity policy (Isaac/Samples/Policies/h2, AGILE Velocity-H2-History-v0), driven
through RobotPolicyRunner exactly like Isaac Sim's h2_standalone.py. It owns the 12 leg joints and waist
roll/pitch. Upper body (arms, head; waist yaw optional): PD targets written here. While walking they hold
the home pose; at a station they ramp to the real robot's joint angles (UDP :47010) and follow them.

Modes:  idle -> walk (path follower -> [vx, vy, wz]) -> align (final position/heading) -> settle
        -> arrived (command 0, mirror on) -> ... next goto ramps the arms home, then walks.
Commands from mission.py on UDP :47011, events back on :47012, pose out on :47020 (see twin_proto.py).

Run (inside parklab-h2twin:isaac6.1.0, from h2_ik/):
  isaac/run61.sh isaac/twin/h2_twin.py --room                     # GUI, wait for mission.py
  isaac/run61.sh isaac/twin/h2_twin.py --room --auto --headless   # self-run H->P1->P2->P3 demo
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import twin_proto as tp  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--stations", default=str(tp.STATIONS_JSON), help="from digital_twin/twin_stations_fig.py")
ap.add_argument("--room", action="store_true", help="show the lab walls/furniture from the Sionna scene meshes")
ap.add_argument("--scene_dir", default=str(HERE.parents[2] / "digital_twin" / "scene_clean"))
ap.add_argument("--scan", default="", help="show the colored LiDAR scan of the lab instead of the box model "
                "(npz from digital_twin/scan_to_twin.py, e.g. ../../../digital_twin/data/scan_twin.npz); visual only")
ap.add_argument("--model", default="", help="show a visual-only USD lab model instead of --scan or --room "
                "(e.g. isaac/twin/models/openspace.usd)")
ap.add_argument("--headless", action="store_true")
ap.add_argument("--auto", action="store_true", help="run the station sequence without mission.py")
ap.add_argument("--auto_hold", type=float, default=4.0, help="--auto: seconds to stay (mirroring) per action")
ap.add_argument("--joint_port", type=int, default=tp.PORT_JOINTS)
ap.add_argument("--cmd_port", type=int, default=tp.PORT_TWIN_CMD)
ap.add_argument("--mission", default=f"127.0.0.1:{tp.PORT_MISSION_EVT}",
                help="where events go until the first command arrives (then: the sender's host, same port)")
ap.add_argument("--pose_to", default=f"127.0.0.1:{tp.PORT_POSE}", help="comma list of host:port for the pose stream")
ap.add_argument("--vmax", type=float, default=0.4, help="walking speed cap (policy trained up to 0.5 m/s)")
ap.add_argument("--wmax", type=float, default=0.8, help="turn rate cap (policy trained up to 1 rad/s)")
ap.add_argument("--ramp", type=float, default=0.5, help="seconds to blend the upper body home <-> real")
ap.add_argument("--stale", type=float, default=0.5, help="real joints older than this are held, with a warning")
ap.add_argument("--mirror_waist_yaw", action="store_true")
ap.add_argument("--upper_kp_scale", type=float, default=4.0,
                help="scale on the training upper-body PD gains; 4x: median copy error 0.16 -> 0.04 rad, still stable")
ap.add_argument("--no_realtime", action="store_true", help="run as fast as possible instead of wall-clock paced")
ap.add_argument("--render_hz", type=float, default=0.0, help="viewport rate (default 30 with GUI, 10 headless)")
ap.add_argument("--seconds", type=float, default=0.0, help="stop after this much sim time (0 = run until closed)")
ap.add_argument("--log", default="", help="JSONL log (events + 10 Hz pose); default isaac/twin/logs/<time>.jsonl")
ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu",
                help="physics device; one robot runs faster on the CPU (0.93x vs 0.63x real time measured)")
ap.add_argument("--snap", default="", help="sim times (s) to save viewport PNGs to logs/, e.g. 2,8,14")
ap.add_argument("--record", type=float, default=0.0,
                help="save every rendered frame at this rate (fps) to logs/<log stem>_frames/ with a robot-following "
                     "camera, plus frames.jsonl (frame -> wall/sim time, pose, mode); 0 = off")
ap.add_argument("--kit_arg", dest="kit_args", action="append", default=[], help="extra Kit setting, repeatable")
args, _ = ap.parse_known_args()

from isaacsim import SimulationApp  # noqa: E402

simulation_app = SimulationApp({
    "headless": args.headless,
    # Velocities are not written back to USD each physics step (we read them from the tensor API). Transforms
    # must stay on: with /physics/updateToUsd=false the viewport froze the robot (Fabric delegate did not help).
    "extra_args": ["--/exts/isaacsim.core.simulation_manager/default_engine=physx",
                   "--/physics/updateVelocitiesToUsd=false"] + args.kit_args,
})

import carb  # noqa: E402
import newton  # noqa: E402
import numpy as np  # noqa: E402
import omni.timeline  # noqa: E402
from isaacsim.core.experimental.objects import GroundPlane  # noqa: E402
from isaacsim.core.experimental.utils.stage import define_prim, get_current_stage  # noqa: E402
from isaacsim.core.rendering_manager import RenderingManager  # noqa: E402
from isaacsim.core.simulation_manager import SimulationManager  # noqa: E402
from isaacsim.core.simulation_manager.impl.isaac_events import IsaacEvents  # noqa: E402
from isaacsim.robot.policy.examples import PolicyArtifact, PolicyEnvConfig, PolicySpec, RobotPolicyRunner  # noqa: E402
from isaacsim.robot.policy.examples.binding import PolicyBinding, derive_binding  # noqa: E402
from isaacsim.storage.native import get_assets_root_path  # noqa: E402
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, Vt  # noqa: E402

# ---------------------------------------------------------------------------------------------- config
H2_POLICY_SHA256 = "0a47182bbe203eddc2b7a9185f822c14d3799723f8b8392c7a2895d25d449c83"  # as in h2_standalone.py
AUTONOMOUS_ACTION_PATH = "agile.rl_env.mdp.actions.random_actions.RandomPositionAction"
# Upper-body drive gains from the policy's env.yaml (actuators: arms, head, waist), i.e. what training used.
UPPER_GAINS = {  # joint-name suffix -> (stiffness, damping)
    "shoulder_pitch_joint": (90.0, 2.0), "shoulder_roll_joint": (60.0, 1.0), "shoulder_yaw_joint": (20.0, 0.4),
    "elbow_joint": (60.0, 1.0), "wrist_roll_joint": (4.0, 0.2), "wrist_pitch_joint": (4.0, 0.2),
    "wrist_yaw_joint": (4.0, 0.2), "head_pitch_joint": (100.0, 5.0), "head_yaw_joint": (100.0, 5.0),
    "waist_yaw_joint": (300.0, 5.0),
}
FALL_Z = 0.55          # pelvis height below this = fallen (standing ~0.9 m)
SETTLE_SPEED = 0.02    # m/s
SETTLE_TIME = 1.0      # s below SETTLE_SPEED before "arrived"
ALIGN_POS_TOL = 0.12   # m
ALIGN_YAW_TOL = 0.10   # rad
# The policy steps in place for commands below ~0.15 m/s (seen in the first run: 0.11 m/s gave no motion),
# so the follower never asks for less than these unless it wants zero.
MIN_V = 0.2            # m/s
MIN_W = 0.3            # rad/s
ALIGN_TIMEOUT = 8.0    # s in align before arriving anyway (logged)

stations = tp.load_stations(args.stations)
home = stations["home"]
mirror_joints = tp.MIRROR_JOINTS + (["waist_yaw_joint"] if args.mirror_waist_yaw else [])


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def yaw_of(q_wxyz):
    w, x, y, z = q_wxyz
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


# ---------------------------------------------------------------------------------------------- path follower
class PathFollower:
    """Pure pursuit along a polyline, then a slow body-frame position + heading alignment at the end."""

    def __init__(self, path, final_yaw, vmax, wmax, lookahead=0.5):
        self.p = np.asarray(path, dtype=float)
        self.final = self.p[-1]
        self.final_yaw = final_yaw
        self.vmax, self.wmax, self.L = vmax, wmax, lookahead
        seg = np.diff(self.p, axis=0)
        self.s = np.r_[0.0, np.cumsum(np.hypot(seg[:, 0], seg[:, 1]))]
        self.k = 0             # progress index on the path, never goes back
        self.phase = "track"
        self.align_t = 0.0

    def _project(self, xy):
        best, bs = None, None
        for i in range(max(self.k, 0), len(self.p) - 1):
            a, b = self.p[i], self.p[i + 1]
            ab = b - a
            t = float(np.clip(np.dot(xy - a, ab) / max(np.dot(ab, ab), 1e-9), 0, 1))
            d = np.linalg.norm(a + t * ab - xy)
            if best is None or d < best - 1e-6:
                best, bs, self.k = d, self.s[i] + t * np.linalg.norm(ab), i
            if d > best + 1.0:      # past the closest stretch
                break
        return bs if bs is not None else self.s[-1]

    def _point_at(self, s):
        s = min(s, self.s[-1])
        i = int(np.clip(np.searchsorted(self.s, s) - 1, 0, len(self.p) - 2))
        t = (s - self.s[i]) / max(self.s[i + 1] - self.s[i], 1e-9)
        return self.p[i] + t * (self.p[i + 1] - self.p[i])

    def command(self, x, y, yaw, dt):
        """-> (vx, vy, wz) in the body frame, and done (aligned)"""
        xy = np.array([x, y])
        to_final = self.final - xy
        dist = float(np.linalg.norm(to_final))
        if self.phase == "track" and dist < 0.25:
            self.phase = "align"
        elif self.phase == "align" and dist > 0.5:
            self.phase = "track"
        if self.phase == "track":
            tgt = self._point_at(self._project(xy) + self.L)
            e = wrap(math.atan2(tgt[1] - y, tgt[0] - x) - yaw)
            wz = float(np.clip(1.5 * e, -self.wmax, self.wmax))
            vx = 0.0 if abs(e) > 0.8 else max(self.vmax * math.cos(e) ** 2 * min(1.0, dist / 0.8), MIN_V)
            if 0 < abs(wz) < MIN_W and abs(e) > ALIGN_YAW_TOL:
                wz = math.copysign(MIN_W, wz)
            return vx, 0.0, wz, False
        # align: body-frame position error and final heading
        self.align_t += dt
        c, s = math.cos(yaw), math.sin(yaw)
        ex, ey = c * to_final[0] + s * to_final[1], -s * to_final[0] + c * to_final[1]
        ey_aw = wrap(self.final_yaw - yaw)
        done = (dist < ALIGN_POS_TOL and abs(ey_aw) < ALIGN_YAW_TOL) or self.align_t > ALIGN_TIMEOUT
        if done:
            return 0.0, 0.0, 0.0, True
        def push(v, err, tol, vmin, vmax):     # proportional, but never inside the policy's dead band
            if abs(err) < tol:
                return 0.0
            return float(math.copysign(min(max(abs(v), vmin), vmax), v))
        tol = ALIGN_POS_TOL / 2
        return (push(ex, ex, tol, MIN_V, 0.25), push(ey, ey, tol, MIN_V, 0.25),
                push(1.5 * ey_aw, ey_aw, ALIGN_YAW_TOL / 2, MIN_W, 0.6), False)


# ---------------------------------------------------------------------------------------------- scene
def read_ply(path):
    """Binary little-endian PLY with float x,y,z vertices and triangle faces (as written by trimesh)."""
    raw = Path(path).read_bytes()
    end = raw.index(b"end_header\n") + len(b"end_header\n")
    header = raw[:end].decode().splitlines()
    nv = next(int(h.split()[2]) for h in header if h.startswith("element vertex"))
    nf = next(int(h.split()[2]) for h in header if h.startswith("element face"))
    iv = next(i for i, h in enumerate(header) if h.startswith("element vertex"))
    props = [h for h in header[iv + 1:] if h.startswith("property")]
    props = props[:next((i for i, h in enumerate(props) if "list" in h), len(props))]
    assert props == ["property float x", "property float y", "property float z"], f"{path}: vertex props {props}"
    v = np.frombuffer(raw, dtype="<f4", count=nv * 3, offset=end).reshape(nv, 3)
    f = np.frombuffer(raw, dtype=[("n", "u1"), ("i", "<i4", (3,))], count=nf, offset=end + v.nbytes)
    assert (f["n"] == 3).all(), f"{path}: only triangle faces are supported"
    return v, f["i"]


ROOM_COLORS = {  # mesh name -> (rgb, opacity)
    "wall": ((0.80, 0.80, 0.78), 1.0), "stairs": ((0.62, 0.62, 0.60), 1.0), "door": ((0.55, 0.38, 0.22), 1.0),
    "furniture": ((0.78, 0.66, 0.48), 1.0), "appliance": ((0.35, 0.36, 0.38), 1.0),
    "window": ((0.55, 0.75, 0.90), 0.35), "glass_door": ((0.35, 0.55, 0.85), 0.45),
}


def build_room(stage, scene_dir):
    """Visual-only copy of the Sionna room (no collisions: the walking path is wall-free; floor = ground plane)."""
    meshes = Path(scene_dir) / "meshes"
    if not meshes.is_dir():
        carb.log_warn(f"h2_twin: no room meshes at {meshes} (is digital_twin mounted? use isaac/run61.sh)")
        print(f"[twin] WARNING: room meshes not found at {meshes}", flush=True)
        return None
    root = UsdGeom.Xform.Define(stage, "/World/Room")
    for name, (rgb, alpha) in ROOM_COLORS.items():
        f = meshes / f"{name}.ply"
        if not f.exists():
            continue
        v, tri = read_ply(f)
        m = UsdGeom.Mesh.Define(stage, f"/World/Room/{name}")
        m.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, p)) for p in v]))
        m.CreateFaceVertexCountsAttr(Vt.IntArray([3] * len(tri)))
        m.CreateFaceVertexIndicesAttr(Vt.IntArray([int(i) for i in tri.ravel()]))
        m.CreateSubdivisionSchemeAttr("none")
        m.CreateDisplayColorAttr([Gf.Vec3f(*rgb)])
        m.CreateDisplayOpacityAttr([alpha])
    return root


def hide_ground_visual(stage):
    """Keep the ground collider while letting a detailed scene supply the visible floor."""
    for p in Usd.PrimRange(stage.GetPrimAtPath("/World/Ground")):
        if p.IsA(UsdGeom.Mesh):
            UsdGeom.Imageable(p).MakeInvisible()


def build_model(stage, path):
    """Reference a visual lab model and align its room frame with the Z-up Sionna frame."""
    source = Path(path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"lab model not found: {source}")
    model_stage = Usd.Stage.Open(str(source))
    if model_stage is None:
        raise RuntimeError(f"could not open lab model USD: {source}")
    up = UsdGeom.GetStageUpAxis(model_stage)
    if up not in (UsdGeom.Tokens.y, UsdGeom.Tokens.z):
        raise ValueError(f"unsupported lab model up axis {up!r}: {source}")
    meters = UsdGeom.GetStageMetersPerUnit(model_stage)
    if not math.isclose(meters, 1.0, rel_tol=1e-6, abs_tol=1e-6):
        raise ValueError(f"lab model must use meters (metersPerUnit={meters}): {source}")
    model_root = model_stage.GetDefaultPrim()
    if not model_root:
        roots = [p for p in model_stage.GetPseudoRoot().GetChildren() if p.IsA(UsdGeom.Xformable)]
        if len(roots) != 1:
            raise ValueError(f"lab model needs one root prim or a defaultPrim: {source}")
        model_root = roots[0]
    root = UsdGeom.Xform.Define(stage, "/World/LabModel")
    root.GetPrim().GetReferences().AddReference(str(source), model_root.GetPath())
    if up == UsdGeom.Tokens.y:
        root.AddRotateXOp().Set(90.0)  # (x, y, z)_room -> (x, -z, y)_sionna
    hide_ground_visual(stage)
    print(f"[twin] lab model {source}: upAxis={up}, metersPerUnit={meters}", flush=True)
    return root


def build_scan(stage, path):
    """Visual-only colored scan mesh (Sionna frame, floor leveled at z = 0.01); hides the grid ground's
    visual so it does not show through, the ground plane still collides."""
    d = np.load(path)
    n = len(d["faces"]) // 3
    m = UsdGeom.Mesh.Define(stage, "/World/Scan")
    m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(d["points"]))
    m.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(n, 3, np.int32)))
    m.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(d["faces"].astype(np.int32)))
    m.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(d["normals"]))
    m.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    m.CreateSubdivisionSchemeAttr("none")
    m.CreateDoubleSidedAttr(True)
    UsdGeom.PrimvarsAPI(m).CreatePrimvar("displayColor", Sdf.ValueTypeNames.Color3fArray,
                                         UsdGeom.Tokens.vertex).Set(Vt.Vec3fArray.FromNumpy(d["colors"]))
    hide_ground_visual(stage)
    print(f"[twin] scan mesh {path}: {len(d['points'])} vertices, {n} faces", flush=True)


def mark_stations(stage):
    colors = {"P1": (0.15, 0.6, 0.25), "P2": (0.9, 0.6, 0.1), "P3": (0.8, 0.15, 0.15)}
    for k, st in stations["stations"].items():
        c = UsdGeom.Cylinder.Define(stage, f"/World/Stations/{k}")
        c.CreateRadiusAttr(0.3)
        c.CreateHeightAttr(0.01)
        c.CreateAxisAttr("Z")
        UsdGeom.XformCommonAPI(c).SetTranslate(Gf.Vec3d(st["x"], st["y"], 0.006))
        c.CreateDisplayColorAttr([Gf.Vec3f(*colors.get(k, (0.3, 0.3, 0.8)))])
        path = st["path"]
        line = UsdGeom.BasisCurves.Define(stage, f"/World/Stations/{k}_path")
        line.CreateTypeAttr("linear")
        line.CreatePointsAttr([Gf.Vec3f(float(px), float(py), 0.01) for px, py in path])
        line.CreateCurveVertexCountsAttr([len(path)])
        line.CreateWidthsAttr([0.03] * len(path))
        line.CreateDisplayColorAttr([Gf.Vec3f(0.9, 0.9, 0.9)])


# ---------------------------------------------------------------------------------------------- twin
class Twin:
    def __init__(self, robot: RobotPolicyRunner, decimation: int, physics_dt: float):
        self.robot = robot
        self.art = robot.articulation
        self.dec = decimation
        self.dt_ctl = physics_dt * decimation
        self.sim_t = 0.0
        self.tick = 0
        self.started = False
        self.failed = False
        self.mode = "idle"            # idle | ramp_home | walk | settle | arrived | fell
        self.station = "H"            # last reached station
        self.target = None            # station being walked to
        self.follower = None
        self.cmd = np.zeros(3, dtype=np.float32)
        self.mirror_w = 0.0           # 0 = home pose, 1 = real joints
        self.mirror_goal = 0.0
        self.settle_t = 0.0
        self.pending_goto = None
        self.real = {}                # joint name -> q
        self.real_t = 0.0
        self.stale_warned = False
        self.pose = dict(x=home["x"], y=home["y"], z=1.0, yaw=home["yaw"], vx=0.0, vy=0.0, wz=0.0)
        self.events = []              # (msg) to send to mission
        self.mirror_err = None
        self.io = None                # TwinIO, attached in main()
        self.prof = [0.0, 0.0]        # seconds in control() (incl. pacing sleep), in robot.step()

    # ------------------------------------------------ setup after the policy runtime exists
    def setup_upper(self):
        names = list(self.art.dof_names)
        missing = [j for j in mirror_joints if j not in names]
        if missing:
            carb.log_warn(f"h2_twin: joints not in the USD, not mirrored: {missing}")
        self.upper = [j for j in mirror_joints if j in names]
        self.upper_idx = [names.index(j) for j in self.upper]
        kp, kd = [], []
        for j in self.upper:
            g = next((v for suf, v in UPPER_GAINS.items() if j.endswith(suf)), (50.0, 1.0))
            kp.append(g[0] * args.upper_kp_scale)
            kd.append(g[1] * math.sqrt(args.upper_kp_scale))   # keep the damping ratio
        self.art.set_dof_gains(np.array([kp], np.float32), np.array([kd], np.float32), dof_indices=self.upper_idx)
        self.home_q = np.zeros(len(self.upper), np.float32)   # real robot's home pose = all zeros (teleop exit pose)
        self.last_real_q = self.home_q.copy()
        print(f"[twin] {len(names)} DOFs; upper body driven here: {len(self.upper)} joints", flush=True)

    # ------------------------------------------------ io
    def on_joints(self, msg):
        for n, q in zip(msg.get("names", []), msg.get("q", [])):
            self.real[n] = float(q)
        self.real_t = time.time()

    def on_cmd(self, msg):
        c = msg.get("cmd")
        if c == "goto":
            st = msg.get("station")
            if st not in stations["stations"]:
                self.emit("error", why=f"unknown station {st}")
                return
            self.pending_goto = (st, msg.get("mirror", True))
            self.mirror_goal = 0.0             # arms home first, walk when the ramp is done
            self.mode = "ramp_home"
        elif c == "mirror":
            self.mirror_goal = 1.0 if msg.get("on", True) else 0.0
        elif c == "stand":
            self.follower = None
            self.mode = "arrived" if self.mode in ("walk", "settle") else self.mode
        elif c == "status":
            self.emit("status")
        else:
            self.emit("error", why=f"unknown cmd {c}")

    def emit(self, evt, **kw):
        m = dict(evt=evt, t=time.time(), sim_t=round(self.sim_t, 3), mode=self.mode, station=self.station,
                 target=self.target, x=round(self.pose["x"], 3), y=round(self.pose["y"], 3),
                 yaw=round(self.pose["yaw"], 3), mirror=round(self.mirror_w, 2), **kw)
        self.events.append(m)
        print(f"[twin] {evt} {json.dumps(kw) if kw else ''} @ ({m['x']:.2f}, {m['y']:.2f}) yaw {m['yaw']:.2f} "
              f"sim {m['sim_t']:.1f}s mode {self.mode}", flush=True)

    # ------------------------------------------------ physics callback
    def on_physics_step(self, step_size, context=None):
        if self.failed:
            return
        try:
            if not self.started:
                self.robot.restart_from_default_state(np.zeros(3, np.float32))
                self.setup_upper()
                self.started = True
                self.tick = 1
                self.emit("ready")
                return
            t0 = time.perf_counter()
            if self.tick % self.dec == 0:
                self.control(self.dt_ctl)
            t1 = time.perf_counter()
            self.robot.step(step_size, self.cmd)
            self.prof[0] += t1 - t0
            self.prof[1] += time.perf_counter() - t1
            self.tick += 1
            self.sim_t += step_size
        except Exception as e:  # noqa: BLE001 - never raise from a physics callback
            self.failed = True
            carb.log_error(f"h2_twin: {e}\n{traceback.format_exc()}")

    def read_pose(self):
        p, q = self.art.get_world_poses()
        lv, av = self.art.get_velocities()
        p, q, lv, av = p.numpy()[0], q.numpy()[0], lv.numpy()[0], av.numpy()[0]
        self.pose = dict(x=float(p[0]), y=float(p[1]), z=float(p[2]), yaw=yaw_of(q),
                         vx=float(lv[0]), vy=float(lv[1]), wz=float(av[2]))

    def control(self, dt):
        if self.io:
            self.io.pace()
            self.io.poll()
        self.read_pose()
        P = self.pose
        speed = math.hypot(P["vx"], P["vy"])
        want = np.zeros(3, np.float32)

        if self.mode != "fell" and P["z"] < FALL_Z:
            self.mode = "fell"
            self.mirror_goal = 0.0
            self.emit("fell", z=round(P["z"], 3))

        if self.mode == "ramp_home" and self.mirror_w <= 1e-3:
            st, mirror_after = self.pending_goto
            self.target, self.mirror_after = st, mirror_after
            s = stations["stations"][st]
            self.follower = PathFollower([[P["x"], P["y"]]] + s["path"][1:], s["yaw"], args.vmax, args.wmax)
            self.mode = "walk"
            self.emit("left", to=st)
        if self.mode == "walk":
            vx, vy, wz, done = self.follower.command(P["x"], P["y"], P["yaw"], dt)
            want[:] = (vx, vy, wz)
            if done:
                self.mode, self.settle_t = "settle", 0.0
                if self.follower.align_t > ALIGN_TIMEOUT:
                    self.emit("align_timeout")
        elif self.mode == "settle":
            self.settle_t = self.settle_t + dt if speed < SETTLE_SPEED else 0.0
            if self.settle_t >= SETTLE_TIME:
                self.mode, self.station, self.target = "arrived", self.target, None
                err = math.hypot(stations["stations"][self.station]["x"] - P["x"],
                                 stations["stations"][self.station]["y"] - P["y"])
                if self.mirror_after:
                    self.mirror_goal = 1.0
                self.emit("arrived", pos_err=round(err, 3))

        # smooth command (acceleration limits) so the policy never sees a step
        lim = np.array([1.0, 1.0, 2.0], np.float32) * dt
        self.cmd = (self.cmd + np.clip(want - self.cmd, -lim, lim)).astype(np.float32)

        # upper body: blend home pose <-> real joints
        step = dt / max(args.ramp, 1e-3)
        self.mirror_w = float(np.clip(self.mirror_w + np.clip(self.mirror_goal - self.mirror_w, -step, step), 0, 1))
        if self.real:
            age = time.time() - self.real_t
            if age < args.stale:
                self.last_real_q = np.array([self.real.get(j, h) for j, h in zip(self.upper, self.home_q)], np.float32)
                self.stale_warned = False
            elif self.mirror_w > 0 and not self.stale_warned:
                self.emit("joints_stale", age=round(age, 2))
                self.stale_warned = True
        target = self.home_q + self.mirror_w * (self.last_real_q - self.home_q)
        self.art.set_dof_position_targets(target[None, :], dof_indices=self.upper_idx)
        # how well the twin's upper body follows: max |real q - twin q| (only meaningful when mirror_w == 1)
        q_now = self.art.get_dof_positions(dof_indices=self.upper_idx).numpy()[0]
        err = np.abs(self.last_real_q - q_now)
        self.mirror_err = float(err.max()) if self.mirror_w > 0.999 else None
        self.mirror_worst = self.upper[int(err.argmax())] if self.mirror_w > 0.999 else None
        if self.io:
            self.io.publish()

    def pose_msg(self):
        P = self.pose
        return dict(t=time.time(), sim_t=round(self.sim_t, 4), x=P["x"], y=P["y"], z=P["z"], yaw=P["yaw"],
                    vx=P["vx"], vy=P["vy"], wz=P["wz"], mode=self.mode, station=self.station,
                    target=self.target, cmd=[round(float(c), 3) for c in self.cmd], mirror=round(self.mirror_w, 3),
                    mirror_err=None if self.mirror_err is None else round(self.mirror_err, 4),
                    mirror_worst=getattr(self, "mirror_worst", None),
                    joint_age=round(time.time() - self.real_t, 3) if self.real else None)


# ---------------------------------------------------------------------------------------------- io
class TwinIO:
    """Sockets and log, serviced from the 50 Hz control tick so the twin stays live whatever the render rate."""

    def __init__(self, twin):
        self.twin = twin
        self.joints_rx = tp.Udp(args.joint_port)
        self.cmd_rx = tp.Udp(args.cmd_port)
        self.out = tp.Udp()
        self.mission_to = tp.addr(args.mission)
        self.pose_to = [tp.addr(a) for a in args.pose_to.split(",") if a]
        self.log_path = Path(args.log) if args.log else HERE / "logs" / time.strftime("twin_%Y%m%d_%H%M%S.jsonl")
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log = self.log_path.open("w")
        self.next_log = 0.0
        self.wall0 = None

    def poll(self):
        for m, _ in self.joints_rx.recv_all():
            self.twin.on_joints(m)
        for m, a in self.cmd_rx.recv_all():
            self.log.write(json.dumps(dict(rx=m, t=time.time())) + "\n")
            self.mission_to = (a[0], self.mission_to[1])        # events go back to whoever commands us
            self.twin.on_cmd(m)

    def publish(self):
        tw = self.twin
        while tw.events:
            e = tw.events.pop(0)
            self.out.send(e, self.mission_to)
            self.log.write(json.dumps(e) + "\n")
        pm = tw.pose_msg()                                       # 50 Hz pose stream
        for a in self.pose_to:
            self.out.send(pm, a)
        if tw.sim_t >= self.next_log:
            self.next_log = tw.sim_t + 0.1
            self.log.write(json.dumps(dict(pose=pm)) + "\n")

    def pace(self):
        """Sleep so control ticks follow the wall clock (sim time never runs ahead of real time)."""
        if args.no_realtime:
            return
        now = time.time()
        if self.wall0 is None:
            self.wall0 = now - self.twin.sim_t
        lead = self.twin.sim_t - (now - self.wall0)
        if lead > 0:
            time.sleep(lead)
        elif lead < -0.5:                                        # fell behind (shader compile, load): resync
            self.wall0 = now - self.twin.sim_t


# ---------------------------------------------------------------------------------------------- built-in mission
class AutoMission:
    """--auto: walk the stations of the action list, hold each action for --auto_hold s (no real robot)."""

    def __init__(self, twin):
        self.twin, self.i, self.t_arrived, self.done = twin, 0, None, False
        self.actions = stations["actions"]

    def update(self, wall):
        tw = self.twin
        if self.done or not tw.started or tw.mode in ("fell", "ramp_home", "walk", "settle"):
            return
        if self.i >= len(self.actions):
            self.done = True
            print("[auto] all actions done", flush=True)
            return
        a = self.actions[self.i]
        if tw.station != a["station"]:
            tw.on_cmd({"cmd": "goto", "station": a["station"]})
            return
        if tw.mode in ("arrived", "idle"):
            if self.t_arrived is None:
                self.t_arrived = wall
                print(f"[auto] action {a['id']} at {a['station']}, channel {a['channel']}", flush=True)
            elif wall - self.t_arrived > args.auto_hold:
                self.t_arrived = None
                self.i += 1


# ---------------------------------------------------------------------------------------------- main
def derive_h2_policy_binding(artifact: PolicyArtifact, env_config: PolicyEnvConfig) -> PolicyBinding:
    """Same as h2_standalone.py: drop the zero-width RandomPositionAction (arms/head are ours)."""
    del env_config
    descriptor = artifact.load_descriptor()
    actions = list(descriptor.get("actions", ()))
    auto = [r for r in actions if r.get("full_path") == AUTONOMOUS_ACTION_PATH]
    if len(auto) != 1 or int(np.prod(auto[0].get("shape", ()))) != 0:
        raise ValueError("h2_twin: the H2 policy descriptor changed; re-check the binding.")
    d = dict(descriptor)
    d["actions"] = [r for r in actions if r.get("full_path") != AUTONOMOUS_ACTION_PATH]
    return derive_binding(d)


def main():
    from functools import partial

    assets = get_assets_root_path()
    if assets is None:
        raise RuntimeError("Could not find the Isaac Sim assets root.")
    stage = get_current_stage()
    define_prim("/World/PhysicsScene", "PhysicsScene")
    GroundPlane("/World/Ground", sizes=60.0)
    # the scan's colors already carry the room's lighting: soft dome light, weak sun, or it washes out
    use_scan_lighting = bool(args.scan and not args.model)
    UsdLux.DistantLight.Define(stage, "/World/Sun").CreateIntensityAttr(350.0 if use_scan_lighting else 1500.0)
    UsdLux.DomeLight.Define(stage, "/World/Sky").CreateIntensityAttr(650.0 if use_scan_lighting else 400.0)
    if args.model:
        build_model(stage, args.model)
    elif args.scan:
        build_scan(stage, args.scan)
    elif args.room:
        build_room(stage, args.scene_dir)
    mark_stations(stage)

    pol = f"{assets}/Isaac/Samples/Policies/h2"
    artifact = PolicyArtifact.from_files(f"{pol}/policy.pt", f"{pol}/env.yaml", f"{pol}/IO_descriptors.yaml",
                                         model_sha256=H2_POLICY_SHA256)
    env_config = PolicyEnvConfig.from_file(artifact.env_config_path)
    SimulationManager.set_physics_sim_device(args.device)
    newton.use_coord_layout_targets = True
    spec = PolicySpec(name="h2_twin", engines={"physx": artifact},
                      usd_path=f"{assets}/Isaac/Robots/Unitree/H2/H2.usda",
                      binding=partial(derive_h2_policy_binding, artifact))
    z0 = env_config.initial_root_pose[0][2] if env_config.initial_root_pose[0] else 1.015
    yaw = home["yaw"]
    robot = RobotPolicyRunner(spec, prim_path="/World/H2", training_engine="physx",
                              position=[home["x"], home["y"], z0],
                              orientation=[math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])
    robot.spawn()
    physics_dt = robot.physics_dt
    SimulationManager.set_physics_dt(physics_dt)
    # Rendering is decoupled from control (I/O and pacing run in the 50 Hz physics callback), so it can be
    # slower than the policy: each app update then steps several physics ticks.
    render_hz = args.render_hz or args.record or (10.0 if args.headless else 30.0)
    render_dt = physics_dt * max(1, round(1.0 / render_hz / physics_dt))
    RenderingManager.set_dt(render_dt)
    twin = Twin(robot, robot.decimation, physics_dt)
    cb = SimulationManager.register_callback(twin.on_physics_step, IsaacEvents.POST_PHYSICS_STEP)

    try:
        from isaacsim.core.utils.viewports import set_camera_view
        if args.model:
            # Fit the entire 15 x 23 m open space, rather than just the smaller station route.
            set_camera_view(eye=[18.0, -22.0, 22.0], target=[0.0, 0.0, 0.0])
        else:
            xs = [home["x"]] + [st["x"] for st in stations["stations"].values()]
            ys = [home["y"]] + [st["y"] for st in stations["stations"].values()]
            cx, cy, span = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2, max(max(xs) - min(xs), max(ys) - min(ys))
            set_camera_view(eye=[cx + 0.4 * span, cy - 1.1 * span, 1.2 * span], target=[cx, cy - 0.15 * span, 0.0])
    except Exception:  # noqa: BLE001 - camera placement is cosmetic
        pass

    io = TwinIO(twin)
    twin.io = io
    auto = AutoMission(twin) if args.auto else None
    print(f"[twin] joints <- :{args.joint_port}, cmds <- :{args.cmd_port}, events -> {io.mission_to}, "
          f"pose -> {io.pose_to}, log {io.log_path}, render {1 / render_dt:.0f} Hz, physics on {args.device}",
          flush=True)

    timeline = omni.timeline.get_timeline_interface()
    timeline.play()
    next_rate, rate_mark = 0.0, None
    snaps = sorted(float(x) for x in args.snap.split(",") if x)
    if snaps or args.record:
        from omni.kit.viewport.utility import capture_viewport_to_file, get_active_viewport
    if args.record:
        from isaacsim.core.utils.viewports import set_camera_view
        rec_dir = io.log_path.with_name(f"{io.log_path.stem}_frames")
        rec_dir.mkdir(parents=True, exist_ok=True)
        rec_index = (rec_dir / "frames.jsonl").open("w")
        rec_n, rec_cam = 0, None
        print(f"[twin] recording frames to {rec_dir}", flush=True)
    try:
        while simulation_app.is_running() and not twin.failed:
            simulation_app.update()
            if auto:
                auto.update(time.time())
                if auto.done and args.seconds <= 0:
                    break
            if twin.started and time.time() >= next_rate:          # real-time factor, every 10 s
                if rate_mark:
                    rtf = (twin.sim_t - rate_mark[0]) / (time.time() - rate_mark[1])
                    span = time.time() - rate_mark[1]
                    print(f"[twin] sim/wall {rtf:.2f} at sim {twin.sim_t:.1f}s; wall share: control "
                          f"{(twin.prof[0] - rate_mark[2]) / span:.0%}, policy step {(twin.prof[1] - rate_mark[3]) / span:.0%}",
                          flush=True)
                rate_mark, next_rate = (twin.sim_t, time.time(), *twin.prof), time.time() + 10.0
            if args.record and twin.started:
                # follow camera: in front of the robot, 40 deg to its left, above the 3 m walls; low-passed
                P = twin.pose
                want = np.array([P["x"] + 2.4 * math.cos(P["yaw"] + 0.7), P["y"] + 2.4 * math.sin(P["yaw"] + 0.7), 3.3,
                                 P["x"], P["y"], 0.9])
                rec_cam = want if rec_cam is None else rec_cam + 0.15 * (want - rec_cam)
                set_camera_view(eye=rec_cam[:3].tolist(), target=rec_cam[3:].tolist())
                f = rec_dir / f"{rec_n:06d}.png"
                capture_viewport_to_file(get_active_viewport(), str(f))
                rec_index.write(json.dumps(dict(i=rec_n, t=time.time(), sim_t=round(twin.sim_t, 3), mode=twin.mode,
                                                station=twin.station, x=round(P["x"], 3), y=round(P["y"], 3),
                                                yaw=round(P["yaw"], 3))) + "\n")
                rec_n += 1
            if snaps and twin.sim_t >= snaps[0]:
                f = io.log_path.with_name(f"{io.log_path.stem}_t{snaps.pop(0):05.1f}.png")
                capture_viewport_to_file(get_active_viewport(), str(f))
                print(f"[twin] snapshot {f.name}", flush=True)
            if args.seconds > 0 and twin.sim_t >= args.seconds:
                break
    finally:
        io.log.close()
        if args.record:
            rec_index.close()
        timeline.stop()
        SimulationManager.deregister_callback(cb)
        robot.close()
    if twin.failed:
        raise RuntimeError("h2_twin: the physics callback failed; see the error above.")


exit_code = 0
try:
    main()
except BaseException:  # noqa: BLE001 - report before Kit's fast shutdown
    exit_code = 1
    traceback.print_exc()
finally:
    simulation_app.close(exit_code=exit_code)
raise SystemExit(exit_code)
