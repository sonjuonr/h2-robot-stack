"""Finish and verify the local H2 GR00T LeRobot v2.1 conversion.

NVIDIA's v3-to-v2 converter cuts concatenated videos with an inclusive end
timestamp on this dataset. This trims the extra final frame without re-encoding.
"""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess

import cv2
import numpy as np
import pyarrow.parquet as pq


CAMERAS = ("head_left", "wrist_left", "wrist_right")
TASK = "Place the coffee bottle into the box."
ROOT = Path(__file__).resolve().parents[1]


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def ffmpeg_executable():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


def video_count(path, decode_all=False):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video: {path}")
    reported = round(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if decode_all:
        decoded = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame.shape != (320, 320, 3):
                raise ValueError(f"wrong frame shape in {path}: {frame.shape}")
            decoded += 1
        if decoded != reported:
            raise ValueError(f"decoded {decoded} frames, header says {reported}: {path}")
    cap.release()
    return reported


def trim_extra_final_frame(path, expected, ffmpeg):
    tmp = path.with_name(path.stem + ".trim.mp4")
    try:
        subprocess.run(
            [ffmpeg, "-hide_banner", "-loglevel", "error", "-i", str(path),
             "-frames:v", str(expected), "-c:v", "copy", "-an", "-y", str(tmp)],
            check=True,
            timeout=300,
        )
        if video_count(tmp) != expected:
            raise ValueError(f"trimmed video still has incorrect length: {tmp}")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def modality_metadata():
    joint_state = {
        "left_arm": {"start": 0, "end": 7},
        "right_arm": {"start": 7, "end": 14},
        "left_grasp": {"start": 14, "end": 15},
        "right_grasp": {"start": 15, "end": 16},
    }
    return {
        "state": joint_state,
        "action": joint_state,
        "video": {camera: {"original_key": f"observation.images.{camera}"} for camera in CAMERAS},
        "annotation": {"human.task_description": {"original_key": "task_index"}},
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--v3-backup", type=Path, required=True)
    parser.add_argument("--act-split", type=Path, required=True)
    args = parser.parse_args()
    root = args.dataset.resolve()
    backup = args.v3_backup.resolve()

    info = json.loads((root / "meta/info.json").read_text())
    if info["codebase_version"] != "v2.1" or info["fps"] != 30:
        raise ValueError("expected a 30 Hz LeRobot v2.1 dataset")
    if info["total_episodes"] != 39 or info["total_tasks"] != 1:
        raise ValueError("unexpected episode or task count")
    if info["features"]["observation.state"]["shape"] != [16] or info["features"]["action"]["shape"] != [16]:
        raise ValueError("state/action dimensions must both be 16")
    video_features = {key for key, value in info["features"].items() if value["dtype"] == "video"}
    if video_features != {f"observation.images.{camera}" for camera in CAMERAS}:
        raise ValueError(f"unexpected video features: {video_features}")

    tasks = read_jsonl(root / "meta/tasks.jsonl")
    if tasks != [{"task_index": 0, "task": TASK}]:
        raise ValueError(f"unexpected task text: {tasks}")
    episodes = read_jsonl(root / "meta/episodes.jsonl")
    sidecar = read_jsonl(backup / "meta/h2_episodes.jsonl")
    if len(episodes) != 39 or len(sidecar) != 39:
        raise ValueError("episode metadata mismatch")
    split = json.loads(args.act_split.read_text())
    for subset in ("train", "val"):
        sources = [Path(sidecar[i]["source"]).name for i in split[f"{subset}_episode_indices"]]
        if sources != split[f"{subset}_sources"]:
            raise ValueError(f"ACT {subset} split no longer matches episode order")

    ffmpeg = ffmpeg_executable()
    trim_count = 0
    total_rows = 0
    for ep in episodes:
        idx, length = ep["episode_index"], ep["length"]
        if idx != sidecar[idx]["episode_index"] or length != sidecar[idx]["num_frames"]:
            raise ValueError(f"episode {idx} metadata mismatch")
        data_path = root / info["data_path"].format(episode_chunk=idx // info["chunks_size"], episode_index=idx)
        table = pq.read_table(data_path)
        if len(table) != length:
            raise ValueError(f"episode {idx}: parquet rows {len(table)} != {length}")
        if table["frame_index"].to_pylist() != list(range(length)):
            raise ValueError(f"episode {idx}: frame indices are not consecutive")
        if set(table["episode_index"].to_pylist()) != {idx} or set(table["task_index"].to_pylist()) != {0}:
            raise ValueError(f"episode {idx}: incorrect episode or task indices")
        for key in ("observation.state", "action"):
            values = np.asarray(table[key].to_pylist(), dtype=np.float32)
            if values.shape != (length, 16) or not np.isfinite(values).all():
                raise ValueError(f"episode {idx}: invalid {key}")
        for camera in CAMERAS:
            path = root / info["video_path"].format(
                episode_chunk=idx // info["chunks_size"],
                video_key=f"observation.images.{camera}",
                episode_index=idx,
            )
            count = video_count(path)
            if count == length + 1:
                trim_extra_final_frame(path, length, ffmpeg)
                trim_count += 1
            elif count != length:
                raise ValueError(f"episode {idx} {camera}: {count} video frames for {length} data rows")
            if video_count(path, decode_all=True) != length:
                raise ValueError(f"episode {idx} {camera}: failed full decode")
        total_rows += length

    if total_rows != info["total_frames"]:
        raise ValueError(f"total rows {total_rows} != info total {info['total_frames']}")
    (root / "meta/modality.json").write_text(json.dumps(modality_metadata(), indent=2) + "\n")
    shutil.copy2(backup / "meta/h2_episodes.jsonl", root / "meta/h2_episodes.jsonl")
    (root / "meta/split.json").write_text(json.dumps(split, indent=2) + "\n")
    report = {
        "codebase_version": "v2.1",
        "episodes": len(episodes),
        "frames": total_rows,
        "fps": info["fps"],
        "cameras": list(CAMERAS),
        "state_dimensions": 16,
        "action_dimensions": 16,
        "task": TASK,
        "video_segments": len(episodes) * len(CAMERAS),
        "video_segments_trimmed_one_final_frame": trim_count,
        "all_video_segments_fully_decoded": True,
        "train_episodes": len(split["train_episode_indices"]),
        "validation_episodes": len(split["val_episode_indices"]),
        "source": str(backup),
    }
    (root / "PREP_REPORT.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
