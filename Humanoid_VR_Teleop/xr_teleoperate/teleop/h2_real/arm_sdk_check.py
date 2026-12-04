"""H2 arm_sdk check: the official example/h2/high_level/h2_arm_sdk_dds_example.py, but safe for the wrist cameras.

The official example returns the arms to zero and then releases arm_sdk; Unitree's controller then pulls them to
its own rest pose (FSM 4: shoulder pitch +16 deg, elbow +57 deg), which swings the hands back into the body and
hit the wrist cameras (2026-11-26). Here every move goes along the side path (teleop/robot_control/robot_arm.py
side_waypoints) and ends at the rest pose measured before taking control, so the release does not move the arms.

The head is held where it is (the official example turns it; we keep the collection view fixed).

Run on PC2 (h2tele env), robot standing in FSM 4 or 703, someone at the e-stop:
    python h2_real/arm_sdk_check.py [--no-lift]
"""
import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelPublisher, ChannelSubscriber  # noqa: E402
from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_                                     # noqa: E402
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_                                   # noqa: E402
from unitree_sdk2py.utils.crc import CRC                                                                # noqa: E402
from teleop.robot_control.robot_arm import side_waypoints                                               # noqa: E402
from teleop.utils.motion_switcher import H2ArmSdk                                                       # noqa: E402

ARM = list(range(15, 29))
HEAD = [29, 30]
WEIGHT = 31
KP, KD, HEAD_KP, HEAD_KD = 80.0, 1.5, 30.0, 1.0      # official example values
DT = 0.02
PARK_ROLL = 0.436                                   # same as robot_arm.H2_PARK_ROLL (25 deg)


def min_jerk(s):
    s = min(max(s, 0.0), 1.0)
    return s * s * s * (10.0 + s * (-15.0 + 6.0 * s))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iface", default="eth0")
    ap.add_argument("--vmax", type=float, default=0.5, help="peak joint speed (rad/s)")
    ap.add_argument("--no-lift", action="store_true", help="only take over, park and give back (no lift test)")
    ap.add_argument("--hold", type=float, default=3.0, help="seconds to hold the park pose before releasing")
    args = ap.parse_args()

    ChannelFactoryInitialize(0, args.iface)
    latest = [None]
    sub = ChannelSubscriber("rt/lowstate", LowState_)
    sub.Init(lambda m: latest.__setitem__(0, m), 10)
    pub = ChannelPublisher("rt/arm_sdk", LowCmd_)
    pub.Init()
    while latest[0] is None:
        time.sleep(0.05)
    q_meas = lambda idx: np.array([latest[0].motor_state[i].q for i in idx])
    rest, head0 = q_meas(ARM), q_meas(HEAD)
    print("rest pose (deg):", np.degrees(rest).round(1))

    sdk = H2ArmSdk()
    print("FSM", sdk.enable(), "-> arm_sdk enabled")
    cmd, crc = unitree_hg_msg_dds__LowCmd_(), CRC()

    def send(q_arm, q_head, w):
        for k, i in enumerate(ARM):
            m = cmd.motor_cmd[i]; m.q, m.dq, m.tau, m.kp, m.kd = float(q_arm[k]), 0.0, 0.0, KP, KD
        for k, i in enumerate(HEAD):
            m = cmd.motor_cmd[i]; m.q, m.dq, m.tau, m.kp, m.kd = float(q_head[k]), 0.0, 0.0, HEAD_KP, HEAD_KD
        cmd.motor_cmd[WEIGHT].q = float(w)
        cmd.crc = crc.Crc(cmd)
        pub.Write(cmd)

    def move(q_from, pts, head_from, head_to, label, w=1.0):
        print(label)
        a, ha = np.asarray(q_from, float), np.asarray(head_from, float)
        for n, b in enumerate(pts):
            hb = head_to if n == len(pts) - 1 else ha
            T = max(1.0, 1.875 * float(max(np.max(np.abs(b - a)), np.max(np.abs(hb - ha)))) / args.vmax)
            t0 = time.time()
            while (t := time.time() - t0) < T + DT:
                s = min_jerk(t / T)
                send(a + s * (b - a), ha + s * (hb - ha), w)
                time.sleep(DT)
            a, ha = b, hb
        return a, ha

    try:
        print("[1] take over at the rest pose (weight 0 -> 1, no motion)")
        for k in range(76):
            send(rest, head0, k / 75)
            time.sleep(DT)
        q, h = rest, head0
        if not args.no_lift:
            lift = np.radians([0, 20, 0, 30, 0, 0, 0, 0, -20, 0, 30, 0, 0, 0])   # official "small" pose
            q, h = move(q, side_waypoints(q, lift), h, head0, "[2] to the official test pose (via the side; head stays still)")
            time.sleep(1.0)
        park = rest.copy()
        park[1], park[8] = max(rest[1], PARK_ROLL), min(rest[8], -PARK_ROLL)
        q, h = move(q, side_waypoints(q, park), h, head0, "[3] to the park pose (rest + shoulders open 25 deg, via the side)")
        t_end = time.time() + args.hold
        print(f"[4] holding the park pose for {args.hold:.0f} s (cameras clear of the hips)")
        while time.time() < t_end:
            send(park, head0, 1.0)
            time.sleep(DT)
        print("[5] release arm_sdk (weight 1 -> 0): Unitree moves the arms to its rest pose, cameras touch the hips")
        for k in range(76):
            send(park, head0, 1 - k / 75)
            time.sleep(DT)
    finally:
        print("DisableArmSDK ->", sdk.disable())


if __name__ == "__main__":
    main()
