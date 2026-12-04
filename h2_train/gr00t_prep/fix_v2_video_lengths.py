"""Trim a trailing frame emitted by the upstream v3-to-v2 stream-copy splitter.

The LeRobot v3 metadata uses an exclusive end timestamp. The official GR00T
conversion helper passes that duration to ffmpeg with stream copy, which can
include the first frame of the next episode. Keep exactly the parquet row count.
"""

import argparse
import os
import subprocess
from pathlib import Path

import av
import imageio_ffmpeg
import pyarrow.parquet as pq


def frame_count(path: Path) -> int:
    with av.open(path) as container:
        return sum(1 for _ in container.decode(video=0))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    args = parser.parse_args()
    root = args.dataset
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    trimmed = 0
    checked = 0

    for parquet in sorted((root / "data").rglob("episode_*.parquet")):
        episode = parquet.stem
        chunk = parquet.parent.name
        expected = pq.read_metadata(parquet).num_rows
        for video in sorted((root / "videos" / chunk).glob(f"*/{episode}.mp4")):
            actual = frame_count(video)
            checked += 1
            if actual == expected:
                continue
            if actual != expected + 1:
                raise ValueError(f"Unexpected frame count: {video}: {actual} != {expected}")

            temporary = video.with_name(video.stem + ".trimmed.mp4")
            subprocess.run(
                [ffmpeg, "-hide_banner", "-loglevel", "error", "-i", str(video),
                 "-frames:v", str(expected), "-map", "0:v:0", "-c", "copy", "-an",
                 "-y", str(temporary)],
                check=True,
            )
            if frame_count(temporary) != expected:
                temporary.unlink(missing_ok=True)
                raise ValueError(f"Trim produced wrong frame count: {video}")
            os.replace(temporary, video)
            trimmed += 1

    print(f"Checked {checked} videos; trimmed {trimmed} trailing frames.")


if __name__ == "__main__":
    main()
