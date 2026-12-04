"""Synthetic raw episodes in the exact layout teleop_hand_and_arm.py --collect writes (for converter tests).

    ~/micromamba/envs/tv/bin/python tests/make_fake_raw.py OUT_TASK_DIR [--episodes 3]

Uses the real EpisodeWriter. Frames carry the same states/actions/extra fields as the teleop loop, with
loop-time jitter, one dropped wrist image and one long loop stall, so inspect/convert see realistic input.
"""
import argparse
import os
import sys
import time

import numpy as np

TELEOP = os.path.expanduser("~/Desktop/robot_cam_shots/Humanoid_VR_Teleop/xr_teleoperate")
sys.path.insert(0, TELEOP)
from teleop.utils.episode_writer import EpisodeWriter                     # noqa: E402
from teleop.utils.collect_session import DEFAULT_HOME_Q                    # noqa: E402

CLOSE = np.radians([50, 0, 45, 0, 50, 70, 0, 80, 60, 70, 0, 80, 60, 70, 0, 80, 60, 10, 70, 0, 80, 60])


def img(h, w, k, tag):
    a = np.zeros((h, w, 3), np.uint8)
    a[:] = (40 + 20 * tag, 80, 120)
    x = int((k * 7) % w)
    a[:, max(0, x - 8):x + 8] = (255, 255, 255)
    return a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--seconds", type=float, default=4.0)
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    w = EpisodeWriter(task_dir=args.out, task_goal="put the bottle in the bowl", rerun_log=False)
    cam_cfg = {"head_camera": {"binocular": True, "image_shape": [360, 1280]},
               "left_wrist_camera": {"enable_zmq": True}, "right_wrist_camera": {"enable_zmq": True}}
    labels = ["success", "fail", "success", "discard"]
    for e in range(args.episodes):
        label = labels[e % len(labels)]
        w.create_episode()
        t0 = time.time()
        n = int(args.seconds * 30)
        t = t0
        for k in range(n):
            t += 1 / 30 + rng.normal(0, 0.003) + (0.2 if k == n // 2 else 0.0)   # jitter + one 200 ms stall
            s = k / n
            q = DEFAULT_HOME_Q + np.sin(np.pi * s) * np.array([0.3, 0, 0, 0.4, 0, 0, 0] * 2)
            g = float(np.clip(2 * s - 0.5, 0, 1)) if s < 0.8 else 0.0
            hand = np.concatenate([g * CLOSE, g * CLOSE]) + rng.normal(0, 0.01, 44)
            colors = {"color_0": img(360, 640, k, 0), "color_1": img(360, 640, k + 3, 1), "color_3": img(512, 640, k, 3)}
            if k != 10:                                                        # one dropped left-wrist image
                colors["color_2"] = img(512, 640, k, 2)
            arm = lambda a, b: {"qpos": a, "qvel": b, "torque": list(rng.normal(0, 1, 7))}
            states = {"left_arm": arm(q[:7].tolist(), [0.0] * 7), "right_arm": arm(q[7:].tolist(), [0.0] * 7),
                      "left_ee": {"qpos": hand[:22].tolist(), "qvel": [], "torque": []},
                      "right_ee": {"qpos": hand[22:].tolist(), "qvel": [], "torque": []},
                      "body": {"qpos": [0.6, 0.0]}}
            qa = q + 0.02
            actions = {"left_arm": {"qpos": qa[:7].tolist(), "qvel": [], "torque": []},
                       "right_arm": {"qpos": qa[7:].tolist(), "qvel": [], "torque": []},
                       "left_ee": {"qpos": [g], "qvel": [], "torque": []}, "right_ee": {"qpos": [g], "qvel": [], "torque": []},
                       "body": {"qpos": [0.6, 0.0]}}
            tac = {f"{sd}_ch{c}_{nm}": (rng.normal(0, 1, 6).astype(np.float32) if nm == "f6" else
                                         rng.integers(0, 255, (24, 24), dtype=np.uint8))
                   for sd, cs in (("left", (5, 6, 7, 8, 9)), ("right", (0, 1, 2, 3, 4))) for c in cs for nm in ("f6", "deform")}
            if k == 20:
                tac = {}                                                       # one frame without tactile
            w.add_item(colors=colors, depths={}, states=states, actions=actions, t=t, t_lowstate=t - 0.001,
                       tactile={"left": {"t": t, "seq": k, "age": 0.01}, "right": {"t": t, "seq": k, "age": 0.012}},
                       tactile_arrays=tac,
                       arm_cmd_sent=qa.tolist(), arm_ik=qa.tolist(), xr={"ready": True},
                       img_fps={"head": 30.0, "left_wrist": 30.0, "right_wrist": 30.0},
                       hand_server_alive=(k % 50 != 7))
        meta = {"episode_id": w.episode_id, "label": label, "task": "put the bottle in the bowl", "start_time": t0,
                "end_time": t, "duration_s": t - t0, "num_frames": n,
                "events": [{"type": "perturb", "frame": n // 3, "t": t0 + 1, "t_rel": 1.0}] if e == 0 else [],
                "operator": "fake", "station": "H", "scene": "test", "camera_config": cam_cfg,
                "home_q": DEFAULT_HOME_Q.tolist(), "forced_start": False, "align_err": None}
        w.save_episode(meta=meta, discard=(label == "discard"))
        while not w.is_ready():
            time.sleep(0.05)
    w.close()
    print("wrote", args.out)


if __name__ == "__main__":
    main()
