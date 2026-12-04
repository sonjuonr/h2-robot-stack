"""Real H2 joint angles -> twin: reads rt/lowstate (DDS) and forwards {"t","names","q"} over UDP at 50 Hz.

Read-only: it only subscribes, it never publishes a command, so it is safe to run next to teleop or the
robot's own controller. Run it where the robot's DDS is visible (PC2: eth0, domain 0), in an env with
unitree_sdk2py (PC2: conda env h2tele), and point it at the PC running h2_twin.py over the lab LAN:

  python real_joint_tap.py --iface eth0 --to 10.1.100.29:47010
"""
import argparse
import json
import socket
import threading
import time

from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_

# same slot order as twin_proto.MOTORS (copied so this file runs alone on PC2)
MOTORS = [
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint",
    "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint", "right_knee_joint",
    "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint",
    "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint",
    "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
    "head_pitch_joint", "head_yaw_joint",
]

ap = argparse.ArgumentParser()
ap.add_argument("--iface", default="eth0")
ap.add_argument("--domain", type=int, default=0)
ap.add_argument("--to", default="10.1.100.29:47010", help="twin host:port")
ap.add_argument("--hz", type=float, default=50.0)
args = ap.parse_args()
host, port = args.to.rsplit(":", 1)
to = (host, int(port))

lock = threading.Lock()
latest = {"q": None, "n": 0}


def on_state(msg):
    with lock:
        latest["q"] = [float(msg.motor_state[i].q) for i in range(len(MOTORS))]
        latest["n"] += 1


ChannelFactoryInitialize(args.domain, args.iface)
sub = ChannelSubscriber("rt/lowstate", LowState_)
sub.Init(on_state, 10)
sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
print(f"rt/lowstate on {args.iface} (domain {args.domain}) -> {to} at {args.hz:g} Hz", flush=True)
period, last_n, last_report = 1.0 / args.hz, 0, time.time()
while True:
    t0 = time.time()
    with lock:
        q, n = latest["q"], latest["n"]
    if q is not None:
        sock.sendto(json.dumps(dict(t=t0, names=MOTORS, q=q)).encode(), to)
    if t0 - last_report > 5.0:
        print(f"lowstate {(n - last_n) / (t0 - last_report):.0f} Hz in, forwarding {'yes' if q else 'no data yet'}",
              flush=True)
        last_n, last_report = n, t0
    time.sleep(max(0.0, period - (time.time() - t0)))
