#!/usr/bin/env python3
"""Package the 39 formal raw recordings, including all ten tactile channels."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import tarfile
from pathlib import Path

import cv2


SOURCE = Path('/media/quanlong/thinkplus/h2_data/coffee_into_box_20261201')
CAMERAS = ('color_0', 'color_1', 'color_2', 'color_3')
# Conservative fixed regions cover every visible operator face across the four views.
# Coordinates are for the original 640-wide JPEGs (head: 360 high, wrists: 512 high).
MASKS = {
    'color_0': (430, 0, 640, 250),
    'color_1': (430, 0, 640, 250),
    'color_2': (260, 280, 640, 512),
    'color_3': (0, 0, 180, 150),
}
PUBLIC_META_KEYS = (
    'episode_id', 'label', 'task', 'duration_s', 'num_frames', 'events',
    'forced_start', 'align_err', 'home_q', 'frequency', 'input_mode', 'ee', 'sim',
)


def json_bytes(value: object) -> bytes:
    return (json.dumps(value, ensure_ascii=False, separators=(',', ':')) + '\n').encode()


def add_bytes(archive: tarfile.TarFile, name: str, value: bytes) -> None:
    entry = tarfile.TarInfo(name)
    entry.size = len(value)
    entry.mode = 0o644
    archive.addfile(entry, io.BytesIO(value))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as source:
        for chunk in iter(lambda: source.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def select_episodes(source: Path) -> list[tuple[Path, dict]]:
    selected = []
    for episode in sorted(source.glob('episode_*')):
        meta_path = episode / 'meta.json'
        if not meta_path.is_file():
            continue
        meta = json.loads(meta_path.read_text())
        if meta.get('label') == 'success' and episode.name != 'episode_0001':
            selected.append((episode, meta))
    if len(selected) != 39:
        raise RuntimeError(f'Expected 39 formal successes, found {len(selected)}')
    return selected


def package(episode: Path, meta: dict, output: Path) -> dict:
    data = json.loads((episode / 'data.json').read_text())
    frames = data['data']
    if len(frames) != meta['num_frames']:
        raise RuntimeError(f'{episode.name}: frame count mismatch')
    destination = output / f'{episode.name}.tar'
    if destination.exists():
        destination.unlink()
    with tarfile.open(destination, 'w', format=tarfile.PAX_FORMAT) as archive:
        public_meta = {key: meta[key] for key in PUBLIC_META_KEYS if key in meta}
        public_meta['camera_mapping'] = {
            'color_0': 'head_left', 'color_1': 'head_right',
            'color_2': 'left_wrist', 'color_3': 'right_wrist',
        }
        add_bytes(archive, f'{episode.name}/meta.json', json_bytes(public_meta))
        add_bytes(archive, f'{episode.name}/data.json', json_bytes(data))
        for frame in frames:
            colors = frame['colors']
            if set(colors) != set(CAMERAS):
                raise RuntimeError(f'{episode.name}: missing camera in frame {frame["idx"]}')
            for camera in CAMERAS:
                rel = colors[camera]
                original = episode / rel
                if not original.is_file():
                    raise FileNotFoundError(original)
                image = cv2.imread(str(original), cv2.IMREAD_COLOR)
                if image is None:
                    raise RuntimeError(f'Cannot decode {original}')
                x0, y0, x1, y1 = MASKS[camera]
                if image.shape[1] != 640 or image.shape[0] < y1:
                    raise RuntimeError(f'Unexpected camera dimensions: {original}: {image.shape}')
                image[y0:y1, x0:x1] = 0
                encoded, buffer = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 90])
                if not encoded:
                    raise RuntimeError(f'Cannot encode {original}')
                add_bytes(archive, f'{episode.name}/{rel}', buffer.tobytes())
            tactile_rel = frame.get('tactile_file')
            if not tactile_rel:
                raise RuntimeError(f'{episode.name}: no tactile file in frame {frame["idx"]}')
            tactile = episode / tactile_rel
            if not tactile.is_file():
                raise FileNotFoundError(tactile)
            archive.add(tactile, arcname=f'{episode.name}/{tactile_rel}', recursive=False)
    return {
        'episode': episode.name,
        'episode_id': meta['episode_id'],
        'frames': len(frames),
        'duration_s': meta['duration_s'],
        'archive': destination.name,
        'bytes': destination.stat().st_size,
        'sha256': sha256(destination),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, default=SOURCE)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    for episode, meta in select_episodes(args.source):
        row = package(episode, meta, args.output)
        rows.append(row)
        print(f'{row["episode"]}: {row["frames"]} frames, {row["bytes"] / 1e6:.1f} MB', flush=True)
    (args.output.parent / 'episodes.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows))
    print(f'COMPLETE: {len(rows)} episodes, {sum(r["frames"] for r in rows)} frames', flush=True)


if __name__ == '__main__':
    main()
