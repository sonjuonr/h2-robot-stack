"""Validate the combined three-camera LeRobot v2.1 dataset for GR00T."""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from finalize_dataset import CAMERAS, TASK, ffmpeg_executable, modality_metadata, read_jsonl, trim_extra_final_frame, video_count


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--v3-backup", type=Path, required=True)
    args = parser.parse_args()
    root = args.dataset.resolve()
    backup = args.v3_backup.resolve()
    info = json.loads((root / "meta/info.json").read_text())
    sidecar = read_jsonl(backup / "meta/h2_episodes.jsonl")
    episodes = read_jsonl(root / "meta/episodes.jsonl")
    tasks = read_jsonl(root / "meta/tasks.jsonl")
    assert info["codebase_version"] == "v2.1" and info["fps"] == 30
    assert info["total_episodes"] == len(episodes) == len(sidecar) == 127
    assert info["total_tasks"] == 1 and tasks == [{"task_index": 0, "task": TASK}]
    assert info["features"]["observation.state"]["shape"] == [16]
    assert info["features"]["action"]["shape"] == [16]
    assert {key for key, value in info["features"].items() if value["dtype"] == "video"} == {
        f"observation.images.{camera}" for camera in CAMERAS
    }
    ffmpeg = ffmpeg_executable()
    trimmed = 0
    total_rows = 0
    grasp_issues = []
    for episode in episodes:
        idx, length = episode["episode_index"], episode["length"]
        source = Path(sidecar[idx]["source"])
        if idx != sidecar[idx]["episode_index"] or length != sidecar[idx]["num_frames"]:
            raise ValueError(f"metadata mismatch at {idx}")
        if sidecar[idx]["label"] != "success":
            raise ValueError(f"non-success recording: {source}")
        parquet = root / info["data_path"].format(episode_chunk=idx // info["chunks_size"], episode_index=idx)
        table = pq.read_table(parquet)
        if len(table) != length or table["frame_index"].to_pylist() != list(range(length)):
            raise ValueError(f"bad rows/frame indices at {idx}")
        if set(table["episode_index"].to_pylist()) != {idx} or set(table["task_index"].to_pylist()) != {0}:
            raise ValueError(f"bad episode/task indices at {idx}")
        for key in ("observation.state", "action"):
            values = np.asarray(table[key].to_pylist(), dtype=np.float32)
            if values.shape != (length, 16) or not np.isfinite(values).all():
                raise ValueError(f"invalid {key} at {idx}")
        actions = np.asarray(table["action"].to_pylist(), dtype=np.float32)
        active_grasp = 15 if source.parent.name == "right_hand_pick_and_place" else 14
        if actions[:, active_grasp].max() <= 0.1:
            grasp_issues.append(f"{source.parent.name}/{source.name}")
        for camera in CAMERAS:
            path = root / info["video_path"].format(
                episode_chunk=idx // info["chunks_size"],
                video_key=f"observation.images.{camera}",
                episode_index=idx,
            )
            count = video_count(path)
            if count == length + 1:
                trim_extra_final_frame(path, length, ffmpeg)
                trimmed += 1
            elif count != length:
                raise ValueError(f"video length mismatch at {idx} {camera}: {count} vs {length}")
            if video_count(path, decode_all=True) != length:
                raise ValueError(f"video decode mismatch at {idx} {camera}")
        total_rows += length
    if total_rows != info["total_frames"]:
        raise ValueError("total frame count mismatch")
    if grasp_issues != ["right_hand_pick_and_place/episode_0006"]:
        raise ValueError(f"unexpected grasp signals: {grasp_issues}")
    (root / "meta/modality.json").write_text(json.dumps(modality_metadata(), indent=2) + "\n")
    shutil.copy2(backup / "meta/h2_episodes.jsonl", root / "meta/h2_episodes.jsonl")
    report = {
        "episodes_converted": len(episodes),
        "frames_converted": total_rows,
        "fps": info["fps"],
        "cameras": list(CAMERAS),
        "task": TASK,
        "video_segments": len(episodes) * len(CAMERAS),
        "segments_trimmed_one_frame": trimmed,
        "all_video_segments_fully_decoded": True,
        "grasp_signal_anomalies": grasp_issues,
    }
    (root / "PREP_REPORT.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
