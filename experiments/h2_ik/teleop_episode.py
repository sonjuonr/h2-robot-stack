"""Synthetic stand-in for one teleop episode: right hand picks a bottle and puts it in a bowl.

Until real teleop episodes exist, this gives the 5G replay experiment a realistic action stream:
30 Hz, 16-D action = 14 arm joints (left 7, right 7, H2_JointArmIndex order) + left/right 1-D grasp,
starting and ending at the teleop home pose (DEFAULT_HOME_Q of collect_session.py). IK on the
H2+Sharpa model (h2_ik.py) makes the hand path geometrically sane; a small low-pass jitter (~0.5 deg)
mimics a human operator.

    .venv/bin/python teleop_episode.py [--out ../digital_twin/gpu_channel/episodes/synth_bottle_bowl.json]

Positions are in the pelvis frame (x forward, y left, z up).
"""
import argparse
import json
import os

import numpy as np
import pinocchio as pin

from bottle_demo import palm_target
from h2_ik import SIDES, H2SharpaIK

HERE = os.path.dirname(os.path.abspath(__file__))
HOME = np.array([-0.35, 0.20, -0.20, -0.40, 0.0, 0.0, 0.0,      # collect_session.DEFAULT_HOME_Q
                 -0.35, -0.20, 0.20, -0.40, 0.0, 0.0, 0.0])
ARM_NAMES = [f"{s}_{j}_joint" for s in SIDES for j in
             ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")]

ap = argparse.ArgumentParser()
ap.add_argument("--bottle", type=float, nargs=3, default=(0.40, -0.18, 0.12))
ap.add_argument("--bowl", type=float, nargs=3, default=(0.42, 0.02, 0.12))
ap.add_argument("--radius", type=float, default=0.033)
ap.add_argument("--hz", type=float, default=30.0)
ap.add_argument("--jitter_deg", type=float, default=0.5, help="operator jitter, std after low-pass")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", default=os.path.join(HERE, "..", "digital_twin", "gpu_channel", "episodes", "synth_bottle_bowl.json"))
args = ap.parse_args()

ik = H2SharpaIK()
names = list(ik.active_names)
assert sorted(names) == sorted(ARM_NAMES), names
q = ik.neutral()
for n, v in zip(ARM_NAMES, HOME):
    q[ik._qidx(n)] = v
inward = np.array([0.0, 1.0, 0.0])            # right palm faces +y: grasp from the bottle's right side
standoff = args.radius + 0.005


def palm(center, up=0.0, out=0.0):
    c = np.asarray(center, float) - inward * (standoff + out) + np.array([0, 0, up])
    return palm_target(c, "right", inward)


bottle, bowl = np.array(args.bottle), np.array(args.bowl)
# (phase, right-palm target or None = joint-space return home, right grasp 0..1, seconds)
plan = [("home", None, 0.0, 1.0),
        ("pregrasp", palm(bottle, out=0.10), 0.0, 2.0),
        ("grasp", palm(bottle), 0.0, 1.2),
        ("close", palm(bottle), 1.0, 0.8),
        ("lift", palm(bottle, up=0.15), 1.0, 1.2),
        ("carry", palm(bowl, up=0.15), 1.0, 2.0),
        ("lower", palm(bowl, up=0.06), 1.0, 1.0),
        ("release", palm(bowl, up=0.06), 0.0, 0.6),
        ("retreat", palm(bowl, up=0.06, out=0.10), 0.0, 0.8),
        ("return", None, 0.0, 2.0),
        ("hold", None, 0.0, 0.5)]

T, A, PHASE, ERR = [], [], [], []
t, grasp = 0.0, 0.0
start = ik.palm_pose(q, "right")
for name, tgt, g, dur in plan:
    n = max(2, int(round(dur * args.hz)))
    q_from, g_from = q.copy(), grasp
    for k in range(1, n + 1):
        s = 0.5 - 0.5 * np.cos(np.pi * k / n)
        if tgt is None:                     # min-jerk-like return to the exact home pose in joint space
            arm_now = np.array([q_from[ik._qidx(j)] for j in ARM_NAMES])
            for j, v in zip(ARM_NAMES, arm_now + s * (HOME - arm_now)):
                q[ik._qidx(j)] = v
            err = 0.0
        else:
            q, info = ik.solve(q, {"right": pin.SE3.Interpolate(start, tgt, s)})
            err = info["right"][0]
        grasp = g_from + s * (g - g_from)
        t += 1.0 / args.hz
        T.append(t); PHASE.append(name); ERR.append(err)
        A.append([q[ik._qidx(j)] for j in ARM_NAMES] + [0.0, grasp])
    start = tgt if tgt is not None else ik.palm_pose(q, "right")

A = np.array(A)
rng = np.random.default_rng(args.seed)
noise = rng.normal(0, 1, (len(A), 14))
k = np.ones(9) / 9                            # ~3 Hz low-pass at 30 Hz
noise = np.stack([np.convolve(noise[:, i], k, "same") for i in range(14)], 1)
noise *= np.radians(args.jitter_deg) / noise.std()
A[:, :14] += noise
lim = np.array([[ik.model.lowerPositionLimit[ik._qidx(j)], ik.model.upperPositionLimit[ik._qidx(j)]] for j in ARM_NAMES])
A[:, :14] = np.clip(A[:, :14], lim[:, 0], lim[:, 1])

os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
ep = dict(hz=args.hz, names=ARM_NAMES + ["left_grasp", "right_grasp"], action=np.round(A, 5).tolist(),
          phase=PHASE, t=np.round(T, 4).tolist(),
          source="synthetic teleop stand-in: h2_ik/teleop_episode.py (IK pick bottle -> bowl, right hand, "
                 f"jitter {args.jitter_deg} deg); replace with a recorded teleop episode",
          bottle=list(args.bottle), bowl=list(args.bowl))
json.dump(ep, open(args.out, "w"))
print(f"{len(A)} steps, {T[-1]:.1f} s at {args.hz:g} Hz, max IK pos error {1000 * max(ERR):.1f} mm, "
      f"right-arm range (deg) {np.round(np.degrees(A[:, 7:14].max(0) - A[:, 7:14].min(0)), 0).tolist()} -> {os.path.relpath(args.out)}")
