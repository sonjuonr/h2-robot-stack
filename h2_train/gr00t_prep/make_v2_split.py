"""Make disjoint GR00T LeRobot v2.1 datasets from the existing ACT split."""

import argparse
import json
import shutil
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def make_split(source: Path, destination: Path, episode_indices: list[int], names: list[str]) -> None:
    if destination.exists():
        raise FileExistsError(destination)
    destination.mkdir(parents=True)
    (destination / "meta").mkdir()

    info = json.loads((source / "meta/info.json").read_text())
    episodes = read_jsonl(source / "meta/episodes.jsonl")
    episode_stats_path = source / "meta/episodes_stats.jsonl"
    episode_stats = read_jsonl(episode_stats_path) if episode_stats_path.exists() else None
    output_episodes = []
    output_episode_stats = []
    source_episodes = []
    frame_offset = 0
    video_keys = [key for key, feature in info["features"].items() if feature["dtype"] == "video"]
    chunk_size = info["chunks_size"]

    for new_idx, (old_idx, name) in enumerate(zip(episode_indices, names, strict=True)):
        old_chunk = old_idx // chunk_size
        new_chunk = new_idx // chunk_size
        old_parquet = source / info["data_path"].format(
            episode_chunk=old_chunk, episode_index=old_idx
        )
        new_parquet = destination / info["data_path"].format(
            episode_chunk=new_chunk, episode_index=new_idx
        )
        table = pq.read_table(old_parquet)
        length = len(table)
        for key, values in (
            ("episode_index", [new_idx] * length),
            ("index", list(range(frame_offset, frame_offset + length))),
        ):
            column = table.schema.get_field_index(key)
            if column < 0:
                raise KeyError(f"Missing {key} in {old_parquet}")
            table = table.set_column(column, key, pa.array(values, type=table[key].type))
        new_parquet.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, new_parquet)

        for video_key in video_keys:
            old_video = source / info["video_path"].format(
                episode_chunk=old_chunk, video_key=video_key, episode_index=old_idx
            )
            new_video = destination / info["video_path"].format(
                episode_chunk=new_chunk, video_key=video_key, episode_index=new_idx
            )
            new_video.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(old_video, new_video)

        episode = dict(episodes[old_idx])
        episode["episode_index"] = new_idx
        if episode["length"] != length:
            raise ValueError(f"Length mismatch in source episode {old_idx}")
        output_episodes.append(episode)
        if episode_stats is not None:
            stats = dict(episode_stats[old_idx])
            stats["episode_index"] = new_idx
            output_episode_stats.append(stats)
        source_episodes.append(
            {"episode_index": new_idx, "source_episode_index": old_idx, "source_name": name}
        )
        frame_offset += length

    info["total_episodes"] = len(episode_indices)
    info["total_frames"] = frame_offset
    info["total_videos"] = len(episode_indices) * len(video_keys)
    info["total_chunks"] = (len(episode_indices) + chunk_size - 1) // chunk_size
    info["splits"] = {"train": f"0:{len(episode_indices)}"}
    (destination / "meta/info.json").write_text(json.dumps(info, indent=2) + "\n")
    for filename in ("tasks.jsonl", "modality.json"):
        shutil.copy2(source / "meta" / filename, destination / "meta" / filename)
    write_jsonl(destination / "meta/episodes.jsonl", output_episodes)
    if episode_stats is not None:
        write_jsonl(destination / "meta/episodes_stats.jsonl", output_episode_stats)
    write_jsonl(destination / "meta/source_episodes.jsonl", source_episodes)
    print(f"{destination}: {len(episode_indices)} episodes, {frame_offset} frames")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("split_json", type=Path)
    parser.add_argument("output_parent", type=Path)
    parser.add_argument("--prefix", default="coffee_box")
    parser.add_argument("--suffix", default="2cam_v2")
    args = parser.parse_args()
    split = json.loads(args.split_json.read_text())
    for name in ("train", "val"):
        make_split(
            args.source,
            args.output_parent / f"{args.prefix}_{name}_{args.suffix}",
            split[f"{name}_episode_indices"],
            split[f"{name}_sources"],
        )


if __name__ == "__main__":
    main()
