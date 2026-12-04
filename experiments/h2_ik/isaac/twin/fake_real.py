"""Stand-in for the real robot's joint stream (stdlib only): slow arm motions at 50 Hz to the twin's :47010.

  python3 fake_real.py [--to 127.0.0.1:47010] [--amp 0.4]
"""
import argparse
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import twin_proto as tp  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--to", default=f"127.0.0.1:{tp.PORT_JOINTS}")
ap.add_argument("--hz", type=float, default=50.0)
ap.add_argument("--amp", type=float, default=0.4)
args = ap.parse_args()

# a reaching-like pose per joint (rad) plus a slow sine around it
BASE = {"shoulder_pitch_joint": -0.6, "shoulder_roll_joint": 0.25, "elbow_joint": 0.9, "wrist_pitch_joint": 0.2}
out, to = tp.Udp(), tp.addr(args.to)
t0 = time.time()
print(f"fake joints -> {to} at {args.hz:g} Hz", flush=True)
while True:
    t = time.time() - t0
    q = []
    for i, n in enumerate(tp.MOTORS):
        side = -1.0 if n.startswith("right") and "roll" in n else 1.0
        base = next((v for k, v in BASE.items() if n.endswith(k)), 0.0) * side
        moving = n in tp.ARM_JOINTS or n in tp.HEAD_JOINTS
        q.append(base + (args.amp * math.sin(0.5 * t + 0.4 * i) if moving else 0.0))
    out.send(dict(t=time.time(), names=tp.MOTORS, q=q), to)
    time.sleep(1.0 / args.hz)
