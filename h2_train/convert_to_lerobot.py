"""xr_teleoperate H2 + Sharpa episodes (EpisodeWriter: data.json + colors/*.jpg + meta.json) -> LeRobot v3.0.

    uv run convert_to_lerobot.py inspect RAW_TASK_DIR [RAW_TASK_DIR ...]
    uv run convert_to_lerobot.py convert RAW_TASK_DIR [...] --out OUT_ROOT --repo-id parclab/h2_bottle [--fps 30]

inspect   per-episode table (label, frames, duration, real loop rate, max gap, missing images, hand-server
          drops, perturbation marks) plus totals, so a collection day can be checked on the spot.
convert   success episodes only by default (--labels success,fail to keep failures). Frames are put on a
          fixed --fps grid by their recorded loop timestamps (nearest frame), so LeRobot's fixed-fps
          assumption holds even if the teleop loop jittered. Feature layout: DATA_SPEC.md.

Episodes without meta.json (recorded without --collect) count as label "unlabeled".
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

# Sharpa grasp line used by h2_real/thor_sharpa_hand_server.py (real) -- the measured grasp is the projection
# of the 22 measured joint angles onto it: g = <q, C> / <C, C>, clipped to [0, 1].
SHARPA_CLOSE = np.radians([50, 0, 45, 0, 50,
                           70, 0, 80, 60,
                           70, 0, 80, 60,
                           70, 0, 80, 60,
                           10, 70, 0, 80, 60])
# Isaac sim (--sim) drives grasp * SHARPA_WRAP (teleop/robot_control/robot_hand_sharpa.py); --grasp-line sim.
SHARPA_WRAP = np.radians([95, 0, 45, 0, 60,
                          85, 0, 95, 70,
                          85, 0, 95, 70,
                          85, 0, 95, 70,
                          0, 85, 0, 95, 70])
GRASP_LINES = {"real": SHARPA_CLOSE, "sim": SHARPA_WRAP}

ARM_NAMES = [f"{s}_{j}" for s in ("left", "right") for j in
             ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")]
HAND_NAMES = [f"{s}_hand_j{i:02d}" for s in ("left", "right") for i in range(22)]
STATE_NAMES = ARM_NAMES + ["left_grasp", "right_grasp"]
CAMS = ["head_left", "head_right", "wrist_left", "wrist_right"]
# Sharpa tactile channels per hand (guide; channel -> finger order NOT verified) and the order in aux.tactile_*
TACTILE_CH = [("left", c) for c in (5, 6, 7, 8, 9)] + [("right", c) for c in (0, 1, 2, 3, 4)]


def tactile_vectors(ep_dir, items, field):
    """Per frame: the 10 fingertips' `field` (e.g. f6) concatenated from tactile/<idx>.npz, or None if absent."""
    if not any(it.get("tactile_file") for it in items):
        return None
    out, width = [], None
    for it in items:
        row = None
        f = it.get("tactile_file")
        if f:
            with np.load(ep_dir / f) as z:
                parts = [z.get(f"{s}_ch{c}_{field}") for s, c in TACTILE_CH]
            if all(p is not None for p in parts):
                row = np.concatenate([np.ravel(p) for p in parts]).astype(np.float32)
                width = row.size
        out.append(row)
    if width is None:
        return None
    return np.stack([r if r is not None else np.full(width, np.nan, np.float32) for r in out])


def load_episode(ep_dir):
    with open(ep_dir / "data.json") as f:
        d = json.load(f)
    meta_path = ep_dir / "meta.json"
    meta = json.load(open(meta_path)) if meta_path.exists() else {"label": "unlabeled"}
    return d, meta


def cam_keys(d, meta):
    """Map raw color_i keys to camera names. Binocular head -> color_0/1 = head L/R, color_2/3 = wrists."""
    cc = meta.get("camera_config")
    binocular = cc["head_camera"]["binocular"] if cc else True
    keys = set()
    for it in d["data"][:5]:
        keys |= set((it.get("colors") or {}).keys())
    if binocular:
        names = {"color_0": "head_left", "color_1": "head_right", "color_2": "wrist_left", "color_3": "wrist_right"}
    else:
        names = {"color_0": "head_left", "color_1": "wrist_left", "color_2": "wrist_right"}
    return {k: names[k] for k in sorted(keys) if k in names}


def grasp_from_hand(q44, line):
    q = np.asarray(q44, float).reshape(2, 22)
    return np.clip(q @ line / (line @ line), 0.0, 1.0)


def arrays(d, line):
    items = d["data"]
    n = len(items)
    g = lambda it, a, b, k="qpos": it[a][b][k]
    out = {
        "t": np.array([it.get("t", it["idx"] / d["info"]["image"]["fps"]) for it in items], float),
        "arm_q": np.array([g(it, "states", "left_arm") + g(it, "states", "right_arm") for it in items], float),
        "arm_a": np.array([g(it, "actions", "left_arm") + g(it, "actions", "right_arm") for it in items], float),
        "hand_q": np.array([g(it, "states", "left_ee") + g(it, "states", "right_ee") for it in items], float),
        "grasp_a": np.array([g(it, "actions", "left_ee")[:1] + g(it, "actions", "right_ee")[:1] for it in items], float),
        "head": np.array([(it["states"].get("body") or {}).get("qpos") or [np.nan, np.nan] for it in items], float),
    }
    dq = [g(it, "states", "left_arm", "qvel") + g(it, "states", "right_arm", "qvel") for it in items]
    tau = [g(it, "states", "left_arm", "torque") + g(it, "states", "right_arm", "torque") for it in items]
    out["arm_dq"] = np.array(dq, float) if all(len(x) == 14 for x in dq) else None
    out["arm_tau"] = np.array(tau, float) if all(len(x) == 14 for x in tau) else None
    out["grasp_q"] = (np.stack([grasp_from_hand(h, line) for h in out["hand_q"]])
                      if out["hand_q"].ndim == 2 and out["hand_q"].shape[1] == 44 else np.zeros((n, 2)))
    out["hand_alive"] = np.array([it.get("hand_server_alive", True) for it in items], bool)
    out["arm_cmd"] = np.array([it.get("arm_cmd_sent") or (g(it, "actions", "left_arm") + g(it, "actions", "right_arm"))
                               for it in items], float)
    return out


def grid_index(t, fps):
    """Indices of the recorded frames nearest to a fixed fps grid spanning the episode."""
    t = t - t[0]
    m = int(np.floor(t[-1] * fps + 1e-6)) + 1
    grid = np.arange(m) / fps
    j = np.searchsorted(t, grid)
    j = np.clip(j, 1, len(t) - 1)
    pick = np.where(np.abs(t[j - 1] - grid) <= np.abs(t[j] - grid), j - 1, j)
    return pick


def resize_letterbox(img, size):
    """Resize without changing aspect ratio, padding to a square for ACT."""
    import cv2

    height, width = img.shape[:2]
    scale = min(size / width, size / height)
    new_width = max(1, round(width * scale))
    new_height = max(1, round(height * scale))
    resized = cv2.resize(img, (new_width, new_height), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((size, size, 3), dtype=img.dtype)
    top = (size - new_height) // 2
    left = (size - new_width) // 2
    canvas[top:top + new_height, left:left + new_width] = resized
    return canvas


def episodes_in(raw_dirs):
    eps = []
    for r in raw_dirs:
        r = Path(r).expanduser()
        cand = [r] if (r / "data.json").exists() else sorted(p for p in r.iterdir() if p.name.startswith("episode_"))
        eps += [p for p in cand if (p / "data.json").exists()]
    return eps


# ------------------------------------------------------------------ inspect
def tactile_summary(items):
    """'none' | '<frames with file>/<n>, max age <ms>' (age = how old the newest tactile frame was)."""
    n_file = sum(1 for it in items if it.get("tactile_file"))
    if n_file == 0:
        return "none"
    ages = [v.get("age", 0.0) for it in items for v in (it.get("tactile") or {}).values()]
    return f"{n_file}/{len(items)} {max(ages) * 1000 if ages else 0:.0f}ms"


def cmd_inspect(args):
    eps = episodes_in(args.raw)
    if not eps:
        sys.exit("no episodes found")
    line = GRASP_LINES[args.grasp_line]
    tot = {}
    print(f"{'episode':32s} {'label':9s} {'frames':>6s} {'sec':>6s} {'Hz':>5s} {'maxgap':>7s} {'noimg':>5s} "
          f"{'handdrop':>8s} {'marks':>5s} {'grasp_max L/R':>13s} {'tactile':>14s}")
    for ep in eps:
        try:
            d, meta = load_episode(ep)
        except (ValueError, json.JSONDecodeError) as e:
            print(f"{ep.parent.name + '/' + ep.name:32s} BROKEN data.json ({e})")
            continue
        n = len(d["data"])
        if n < 2:
            print(f"{ep.parent.name + '/' + ep.name:32s} {meta.get('label', '?'):9s} {n:6d}  (too short)")
            continue
        a = arrays(d, line)
        dt = np.diff(a["t"])
        ck = cam_keys(d, meta)
        noimg = sum(1 for it in d["data"] if len(it.get("colors") or {}) < len(ck))
        label = meta.get("label", "unlabeled")
        tot.setdefault(label, [0, 0.0])
        tot[label][0] += 1
        tot[label][1] += a["t"][-1] - a["t"][0]
        print(f"{ep.parent.name + '/' + ep.name:32s} {label:9s} {n:6d} {a['t'][-1] - a['t'][0]:6.1f} "
              f"{1.0 / np.median(dt):5.1f} {dt.max() * 1000:6.0f}ms {noimg:5d} {int((~a['hand_alive']).sum()):8d} "
              f"{len(meta.get('events', [])):5d} {a['grasp_q'][:, 0].max():6.2f}/{a['grasp_q'][:, 1].max():.2f} "
              f"{tactile_summary(d['data']):>14s}")
    print("\ntotals:", ", ".join(f"{k} {v[0]} ep / {v[1] / 60:.1f} min" for k, v in sorted(tot.items())))


# ------------------------------------------------------------------ convert
def cmd_convert(args):
    import cv2
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    labels = set(args.labels.split(","))
    cameras = [name.strip() for name in args.cameras.split(",") if name.strip()]
    if not cameras or len(set(cameras)) != len(cameras) or any(name not in CAMS for name in cameras):
        sys.exit(f"--cameras must be a unique comma-separated subset of {CAMS}")
    eps = []
    for ep in episodes_in(args.raw):
        d, meta = load_episode(ep)
        frame_source = ("human" if meta.get("source") == "policy_to_human" else "all") if args.frame_source == "auto" else args.frame_source
        if frame_source == "human":
            # Older raw teleop episodes have no source tag; all their actions are human.
            d = {**d, "data": [item for item in d["data"] if item.get("source", "human") == "human"]}
        elif frame_source == "policy":
            d = {**d, "data": [item for item in d["data"] if item.get("source") == "policy"]}
        review_path = ep / "debug_review.json"
        if not args.include_debug and review_path.exists():
            review = json.loads(review_path.read_text())
            if review.get("count_toward_formal_target") is False:
                continue
        if meta.get("label", "unlabeled") in labels and len(d["data"]) >= args.min_frames:
            eps.append((ep, d, meta, frame_source))
    if not eps:
        sys.exit(f"no episodes with labels {sorted(labels)}")
    line = GRASP_LINES[args.grasp_line]

    # image shapes from the first episode (all episodes must match)
    ep0, d0, m0, _ = eps[0]
    ck0 = {key: name for key, name in cam_keys(d0, m0).items() if name in cameras}
    if set(ck0.values()) != set(cameras):
        sys.exit(f"first episode has cameras {sorted(ck0.values())}, expected {sorted(cameras)}")
    shapes = {}
    for raw_key, name in ck0.items():
        img = cv2.imread(str(ep0 / d0["data"][0]["colors"][raw_key]))
        if img is None:
            sys.exit(f"cannot read first {name} image in {ep0}")
        shapes[name] = (args.image_size, args.image_size, 3) if args.image_size else img.shape
    has_tau = arrays(d0, line)["arm_tau"] is not None
    tac0 = None if args.no_tactile else tactile_vectors(ep0, d0["data"], args.tactile_field)

    f32 = lambda n, names: {"dtype": "float32", "shape": (n,), "names": names}
    features = {f"observation.images.{name}": {"dtype": "video", "shape": shapes[name],
                                                "names": ["height", "width", "channels"]} for name in shapes}
    # Only observation.state / action / observation.images.* are policy inputs/outputs: LeRobot turns every
    # other "observation.*" / "action.*" key into an extra STATE / ACTION feature. The rest goes under aux.*.
    features.update({
        "observation.state": f32(16, STATE_NAMES),
        "action": f32(16, STATE_NAMES),
        "aux.joint_velocities": f32(14, ARM_NAMES),
        "aux.hand_joint_positions": f32(44, HAND_NAMES),
        "aux.head": f32(2, ["head_pitch", "head_yaw"]),
        "aux.arm_cmd_sent": f32(14, ARM_NAMES),
    })
    if has_tau:
        features["aux.joint_torques"] = f32(14, ARM_NAMES)
    if tac0 is not None:
        k = tac0.shape[1] // len(TACTILE_CH)
        features[f"aux.tactile_{args.tactile_field}"] = f32(tac0.shape[1], [f"{s}_ch{c}_{i}" for s, c in TACTILE_CH for i in range(k)])

    out = Path(args.out).expanduser()
    if out.exists():
        sys.exit(f"{out} exists; pick a new --out (LeRobot refuses to write into an existing root)")
    ds = LeRobotDataset.create(repo_id=args.repo_id, fps=args.fps, root=out, robot_type="h2_sharpa",
                               features=features, use_videos=True, image_writer_threads=args.threads,
                               vcodec=args.vcodec)
    sidecar = []
    for k, (ep, d, meta, frame_source) in enumerate(eps):
        a = arrays(d, line)
        ck = {key: name for key, name in cam_keys(d, meta).items() if name in cameras}
        if {v: None for v in ck.values()}.keys() != shapes.keys():
            print(f"skip {ep}: cameras {sorted(ck.values())} != {sorted(shapes)}")
            continue
        pick = grid_index(a["t"], args.fps)
        tac = tactile_vectors(ep, d["data"], args.tactile_field) if tac0 is not None else None
        task = args.task or meta.get("task") or d.get("text", {}).get("goal", "")
        last_img = {}
        for i in pick:
            it = d["data"][i]
            frame = {"task": task}
            for raw_key, name in ck.items():
                rel = (it.get("colors") or {}).get(raw_key)
                img = cv2.imread(str(ep / rel)) if rel else None
                if img is None:                        # dropped frame: repeat the last good image
                    img = last_img[name]
                else:
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    if args.image_size:
                        img = resize_letterbox(img, args.image_size)
                last_img[name] = img
                frame[f"observation.images.{name}"] = img
            arm_q, grasp_q = a["arm_q"][i], a["grasp_q"][i]
            arm_a, grasp_a = a["arm_a"][i], a["grasp_a"][i]
            frame.update({
                "observation.state": np.concatenate([arm_q, grasp_q]).astype(np.float32),
                "action": np.concatenate([arm_a, grasp_a]).astype(np.float32),
                "aux.joint_velocities": (a["arm_dq"][i] if a["arm_dq"] is not None else np.zeros(14)).astype(np.float32),
                "aux.hand_joint_positions": a["hand_q"][i].astype(np.float32),
                "aux.head": a["head"][i].astype(np.float32),
                "aux.arm_cmd_sent": a["arm_cmd"][i].astype(np.float32),
            })
            if has_tau:
                frame["aux.joint_torques"] = a["arm_tau"][i].astype(np.float32)
            if tac0 is not None:
                frame[f"aux.tactile_{args.tactile_field}"] = (tac[i] if tac is not None else
                                                              np.full(tac0.shape[1], np.nan, np.float32))
            ds.add_frame(frame)
        ds.save_episode()
        # perturbation marks: raw frame index -> index on the fps grid
        events = [dict(e, frame=int(np.argmin(np.abs(pick - e["frame"])))) for e in meta.get("events", [])]
        sidecar.append({"episode_index": len(sidecar), "source": str(ep), "label": meta.get("label", "unlabeled"),
                        "frame_source": frame_source,
                        "num_frames": len(pick), "events": events,
                        # per output frame: source frame index in data.json and its wall-clock loop time
                        "raw_index": pick.tolist(), "t_wall": np.round(a["t"][pick], 4).tolist(),
                        **{k: meta.get(k) for k in ("operator", "station", "scene", "start_time", "duration_s",
                                                    "forced_start", "align_err", "home_q")}})
        print(f"[{k + 1}/{len(eps)}] {ep.parent.name}/{ep.name}: {len(d['data'])} raw -> {len(pick)} frames @ {args.fps} Hz")
    ds.finalize()
    with open(out / "meta" / "h2_episodes.jsonl", "w") as f:
        for r in sidecar:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {out} ({len(sidecar)} episodes); per-episode labels/marks in meta/h2_episodes.jsonl")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("inspect")
    p.add_argument("raw", nargs="+")
    p.add_argument("--grasp-line", choices=GRASP_LINES, default="real")
    p.set_defaults(fn=cmd_inspect)
    p = sub.add_parser("convert")
    p.add_argument("raw", nargs="+")
    p.add_argument("--out", required=True, help="new LeRobot root directory")
    p.add_argument("--repo-id", default="parclab/h2_sharpa_bottle")
    p.add_argument("--fps", type=int, default=30, help="output rate; 15 halves the data (Cosmos recipe can subsample too)")
    p.add_argument("--labels", default="success", help="comma list: success,fail,unlabeled")
    p.add_argument("--frame-source", choices=("auto", "all", "human", "policy"), default="auto",
                   help="auto uses human frames for correction episodes and all frames for raw teleop episodes")
    p.add_argument("--include-debug", action="store_true", help="also include episodes whose debug_review.json excludes them from the formal target")
    p.add_argument("--cameras", default=",".join(CAMS), help="comma-separated camera names; e.g. head_left,wrist_left")
    p.add_argument("--image-size", type=int, default=None, help="letterbox all cameras to this square size")
    p.add_argument("--no-tactile", action="store_true", help="do not read or export tactile data")
    p.add_argument("--vcodec", default="libsvtav1", help="video codec, e.g. h264 for a fast ACT pilot")
    p.add_argument("--task", default=None, help="override the language instruction")
    p.add_argument("--min-frames", type=int, default=30)
    p.add_argument("--threads", type=int, default=8, help="image writer threads")
    p.add_argument("--grasp-line", choices=GRASP_LINES, default="real", help="hand pose that grasp=1 maps to")
    p.add_argument("--tactile-field", default="f6", help="tactile npz field put into aux.tactile_<field> (images stay in the raw npz)")
    p.set_defaults(fn=cmd_convert)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
