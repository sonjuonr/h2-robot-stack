"""PICO controllers or bare hands -> H2 + Sharpa joint targets over UDP (for the Isaac sim).

--input controller (scheme from g1-pico-teleop):
  hold BOTH side grips  -> arms follow the controllers (relative to where you engaged)
  release either grip   -> clutch: arms hold, you can reposition your hands
  index trigger         -> matching Sharpa hand closes along the "wrap" preset
  A button              -> ask the sim to reset the scene
--input hand (PICO hand tracking; put the controllers down, enable Hand in XRoboToolkit):
  both hands tracked    -> arms follow your wrists (re-anchored each time tracking starts)
  drop/hide either hand -> clutch: arms hold
  finger curl           -> each Sharpa finger curls as much as yours (along "wrap")
Either mode: type r + Enter in this terminal to reset the sim scene.

Nothing here talks to the real robot. Targets go to --sim (UDP JSON).

    .venv/bin/python h2_pico_teleop.py                  # controllers via PC Service
    .venv/bin/python h2_pico_teleop.py --input hand     # bare-hand tracking
    .venv/bin/python h2_pico_teleop.py --input mock     # synthetic input, no headset
"""
import argparse
import json
import math
import os
import select
import socket
import sys
import time

import numpy as np
import pinocchio as pin

H2_IK = os.environ.get("H2_IK", os.path.expanduser("~/Desktop/robot_cam_shots/h2_ik"))
sys.path.insert(0, H2_IK)
from h2_ik import HAND_PRESETS, SIDES, H2SharpaIK  # noqa: E402

# OpenXR (x right, y up, z back) -> robot (x forward, y left, z up); same as g1-pico-teleop
BASIS = np.array([[0., 0., -1.], [-1., 0., 0.], [0., 1., 0.]])
# Elbows tucked, palms facing each other ahead of the chest: a comfortable start.
START_ARM = {"left": [0.0, 0.25, 0.0, 0.0, 0.0, 0.0, 0.0], "right": [0.0, -0.25, 0.0, 0.0, 0.0, 0.0, 0.0]}


def pose_to_robot(p):
    """xyz + xyzw in the PICO world frame -> 4x4 in robot axes."""
    p = np.asarray(p, float)
    T = np.eye(4)
    T[:3, :3] = BASIS @ pin.Quaternion(p[6], p[3], p[4], p[5]).normalized().matrix() @ BASIS.T
    T[:3, 3] = BASIS @ p[:3]
    return T


# Sharpa joint indices (HAND_JOINTS order) per finger, and OpenXR hand-joint chains
# (26 joints: 0 palm, 1 wrist, 2-5 thumb, 6-10 index, 11-15 middle, 16-20 ring, 21-25 little).
FINGERS = ("thumb", "index", "middle", "ring", "pinky")
SHARPA_IDX = {"thumb": range(0, 5), "index": range(5, 9), "middle": range(9, 13), "ring": range(13, 17),
              "pinky": range(17, 22)}
XR_CHAIN = {"thumb": (2, 3, 4, 5), "index": (6, 7, 8, 9, 10), "middle": (11, 12, 13, 14, 15),
            "ring": (16, 17, 18, 19, 20), "pinky": (21, 22, 23, 24, 25)}
# summed joint bend (rad) that maps to closure 0 and 1. Calibrated 2026-11-20 on PICO 4 Ultra:
# open hand reads ~0-0.1 on all fingers; in a fist middle/ring/pinky saturate, but index stops near
# 2.2 rad (the thumb covers it), so its range is shorter. Tune with --debug_fingers.
CURL_RANGE = {"thumb": (0.3, 1.4), "index": (0.3, 2.3), "middle": (0.3, 3.2), "ring": (0.3, 3.2), "pinky": (0.3, 3.2)}


def finger_closure(joints, couple_thumb=True):
    """26x7 OpenXR hand joints -> {finger: 0 (straight) .. 1 (curled)} from bone-to-bone bend angles."""
    p = np.asarray(joints, float)[:, :3]
    out = {}
    for f, chain in XR_CHAIN.items():
        seg = np.diff(p[list(chain)], axis=0)
        seg /= np.linalg.norm(seg, axis=1, keepdims=True) + 1e-9
        bend = float(np.sum(np.arccos(np.clip(np.sum(seg[:-1] * seg[1:], axis=1), -1, 1))))
        lo, hi = CURL_RANGE[f]
        out[f] = float(np.clip((bend - lo) / (hi - lo), 0, 1))
    if couple_thumb:  # tracked thumb bend jumps 0..1 within one fist; follow the other fingers instead
        out["thumb"] = float(np.mean([out[f] for f in FINGERS[1:]]))
    return out


def rotz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])


class PicoInput:
    def __init__(self):
        import xrobotoolkit_sdk as xrt
        self.x = xrt
        xrt.init()

    def read(self):
        x = self.x
        trig = {"left": x.get_left_trigger(), "right": x.get_right_trigger()}
        return {"ts": x.get_time_stamp_ns(), "head": x.get_headset_pose(),
                "left": x.get_left_controller_pose(), "right": x.get_right_controller_pose(),
                "grip": {"left": x.get_left_grip(), "right": x.get_right_grip()},
                "fingers": {s: {f: trig[s] for f in FINGERS} for s in SIDES},
                "reset": bool(x.get_A_button())}

    def close(self):
        self.x.close()

    def reconnect(self):
        """The SDK client stops updating after the headset drops off PC Service; re-init it."""
        try:
            self.x.close()
        except Exception:
            pass
        self.x.init()


class HandInput(PicoInput):
    """Bare-hand tracking: wrist pose drives the arm, finger curl drives the fingers.
    A hand counts as 'gripping' (= engaged) while it is tracked with high quality."""
    couple_thumb = True

    def read(self):
        x = self.x
        d = {"ts": x.get_time_stamp_ns(), "head": x.get_headset_pose(), "grip": {}, "fingers": {}, "reset": False}
        for s, joints, active in (("left", x.get_left_hand_tracking_state(), x.get_left_hand_is_active()),
                                  ("right", x.get_right_hand_tracking_state(), x.get_right_hand_is_active())):
            joints = np.asarray(joints, float)
            ok = bool(active) and np.isfinite(joints).all() and np.linalg.norm(joints[1, 3:]) > 0.5
            d[s] = joints[1] if ok else [0, 0, 0, 0, 0, 0, 1]  # wrist
            d["grip"][s] = 1.0 if ok else 0.0
            d["fingers"][s] = finger_closure(joints, self.couple_thumb) if ok else None
        return d


class MockInput:
    """Grips held after 1 s, controllers trace small circles, triggers pulse."""
    def __init__(self):
        self.t0 = time.time()

    def read(self):
        t = time.time() - self.t0
        held = 1.0 if t > 1.0 else 0.0
        a = 0.08 * math.sin(0.8 * t)
        b = 0.08 * math.cos(0.8 * t) - 0.08
        # PICO frame: x right, y up, z back
        left = [-0.2 + a, 1.0 + b, -0.3, 0, 0, 0, 1]
        right = [0.2 - a, 1.0 + b, -0.3, 0, 0, 0, 1]
        trig = 0.5 + 0.5 * math.sin(0.5 * t)
        return {"ts": int(t * 1e9), "head": [0, 1.6, 0, 0, 0, 0, 1], "left": left, "right": right,
                "grip": {"left": held, "right": held}, "fingers": {s: {f: trig for f in FINGERS} for s in SIDES},
                "reset": False}

    def close(self):
        pass

    def reconnect(self):
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", default="127.0.0.1:47000", help="UDP host:port of the Isaac teleop sim")
    ap.add_argument("--hz", type=float, default=60.0)
    ap.add_argument("--scale", type=float, default=1.0, help="hand motion -> palm motion scale")
    ap.add_argument("--max_reach", type=float, default=0.45, help="max palm offset from the engage pose (m)")
    ap.add_argument("--max_joint_vel", type=float, default=2.0, help="rad/s per arm joint")
    ap.add_argument("--stale_s", type=float, default=0.15, help="input older than this = tracking lost -> hold")
    ap.add_argument("--hand_alpha", type=float, default=0.3, help="finger smoothing (0..1, 1 = none)")
    ap.add_argument("--input", choices=("controller", "hand", "mock"), default="controller")
    ap.add_argument("--thumb_own", action="store_true", help="hand mode: thumb follows its own (noisy) tracking "
                    "instead of the mean of the other fingers")
    ap.add_argument("--debug_fingers", action="store_true", help="print per-finger closure (to tune CURL_RANGE)")
    args = ap.parse_args()

    host, port = args.sim.rsplit(":", 1)
    dest = (host, int(port))
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    ik = H2SharpaIK()
    names = [ik.model.names[j] for j in range(1, ik.model.njoints)]
    assert all(ik.model.joints[j].nq == 1 for j in range(1, ik.model.njoints))
    q = ik.neutral()
    for s in SIDES:
        q[ik.arm_q[s]] = START_ARM[s]
    wrap = HAND_PRESETS["wrap"]
    hand = {s: {f: 0.0 for f in FINGERS} for s in SIDES}

    src = {"controller": PicoInput, "hand": HandInput, "mock": MockInput}[args.input]()
    hand_mode = args.input == "hand"
    if hand_mode:
        src.couple_thumb = not args.thumb_own
    dt = 1.0 / args.hz
    engaged, need_release = False, True
    ref = {}
    last_ts, last_change = None, time.time()
    seq, info, t_print = 0, {}, 0.0
    reset_prev = False
    last_reconnect = time.time()
    print("hand mode: show both hands to follow, hide one to clutch; curl fingers to grasp. r+Enter resets."
          if hand_mode else
          "Hold BOTH grips to move the arms, release to clutch; triggers close hands; A or r+Enter resets.", flush=True)
    try:
        while True:
            t_loop = time.time()
            d = src.read()
            if d["ts"] != last_ts:
                last_ts, last_change = d["ts"], t_loop
            fresh = d["ts"] != 0 and t_loop - last_change < args.stale_s
            if t_loop - last_change > 2.0 and t_loop - last_reconnect > 3.0:
                src.reconnect()
                last_reconnect = t_loop
            gl, gr = d["grip"]["left"], d["grip"]["right"]
            both = gl > 0.6 and gr > 0.6
            either_released = gl < 0.4 or gr < 0.4

            if hand_mode:  # no grips to release: re-anchoring on every engage is the safety
                need_release = False
            elif need_release:  # require a release after start / tracking loss before engaging
                if gl < 0.4 and gr < 0.4:
                    need_release = False
            want = fresh and not need_release and (both or (engaged and not either_released))
            if not fresh and engaged:
                need_release = True

            if want and not engaged:
                head = pose_to_robot(d["head"])
                fwd = head[:3, 0]
                Y = rotz(math.atan2(fwd[1], fwd[0]))  # freeze operator heading at engage
                ref = {"Y": Y}
                for s in SIDES:
                    ref[s] = (pose_to_robot(d[s]), ik.palm_pose(q, s))
                engaged = True
            elif not want:
                engaged = False

            if engaged:
                Y = ref["Y"]
                targets = {}
                for s in SIDES:
                    C0, P0 = ref[s]
                    C = pose_to_robot(d[s])
                    dp = Y.T @ (C[:3, 3] - C0[:3, 3]) * args.scale
                    n = np.linalg.norm(dp)
                    if n > args.max_reach:
                        dp *= args.max_reach / n
                    dR = Y.T @ (C[:3, :3] @ C0[:3, :3].T) @ Y
                    targets[s] = pin.SE3(dR @ P0.rotation, P0.translation + dp)
                q_ik, info = ik.solve(q, targets, iters=25)
                step = np.clip(q_ik[ik.active_q] - q[ik.active_q], -args.max_joint_vel * dt, args.max_joint_vel * dt)
                q[ik.active_q] += step

            for s in SIDES:  # fingers follow regardless of the arm clutch; hold last value when lost
                cmd = d["fingers"][s] if fresh and d["fingers"][s] is not None else hand[s]
                angles = np.zeros(22)
                for f in FINGERS:
                    hand[s][f] += args.hand_alpha * (float(cmd[f]) - hand[s][f])
                    for k in SHARPA_IDX[f]:
                        angles[k] = hand[s][f] * wrap[k]
                q = ik.set_hand(q, s, angles)

            typed = False
            if sys.stdin.isatty() and select.select([sys.stdin], [], [], 0)[0]:
                typed = sys.stdin.readline().strip().lower() == "r"
            reset = (d["reset"] and not reset_prev) or typed
            reset_prev = d["reset"]
            if reset:
                engaged, need_release = False, True
                q = ik.neutral()
                for s in SIDES:
                    q[ik.arm_q[s]] = START_ARM[s]
            msg = {"seq": seq, "t": t_loop, "names": names, "q": q.tolist(), "reset": reset,
                   "engaged": engaged}
            sock.sendto(json.dumps(msg).encode(), dest)
            seq += 1

            if t_loop - t_print > 0.5:
                t_print = t_loop
                err = " ".join(f"{s[0].upper()} {info[s][0] * 1000:4.1f}mm {math.degrees(info[s][1]):4.1f}deg"
                               for s in info) if engaged else ""
                state = "FOLLOW" if engaged else ("release grips" if need_release else "clutch")
                hl = np.mean(list(hand["left"].values()))
                hr = np.mean(list(hand["right"].values()))
                tracked = "tracked" if hand_mode else "grip"
                print(f"{state:13s} fresh={int(fresh)} {tracked} L{gl:.2f} R{gr:.2f} hand L{hl:.2f} R{hr:.2f} {err}",
                      flush=True)
                if args.debug_fingers:
                    for s in SIDES:
                        print("   ", s, " ".join(f"{f}={v:.2f}" for f, v in hand[s].items()), flush=True)
            time.sleep(max(0.0, dt - (time.time() - t_loop)))
    except KeyboardInterrupt:
        pass
    finally:
        src.close()


if __name__ == "__main__":
    main()
