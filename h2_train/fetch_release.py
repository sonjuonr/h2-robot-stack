"""Fetch public H2 inference assets, using the hashes pinned in this checkout."""

import hashlib
from pathlib import Path
import tempfile
from urllib.request import urlopen


def matches(path, expected):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest() == expected


def fetch(tag, manifest, dest):
    base = f"https://github.com/sonjuonr/h2-robot-stack/releases/download/{tag}"
    files = [line.split() for line in manifest.read_text().splitlines()]
    # Keep verified shards across interruptions. Only expose a complete checkpoint.
    staging = dest if dest.exists() else dest.with_name(dest.name + ".partial")
    staging.mkdir(parents=True, exist_ok=True)
    for i, (expected, name) in enumerate(files, 1):
        if Path(name).name != name or name in (".", ".."):
            raise ValueError(f"Invalid release filename {name!r}")
        path = staging / name
        if path.exists():
            if not matches(path, expected):
                raise SystemExit(f"SHA-256 mismatch at {path}. Move it aside before retrying.")
            continue
        if staging == dest:
            raise SystemExit(f"Missing {path}. Move the existing directory aside before retrying.")
        print(f"[{i}/{len(files)}] Downloading {name}", flush=True)
        with tempfile.TemporaryDirectory(dir=staging) as tmp:
            part = Path(tmp) / name
            digest = hashlib.sha256()
            with urlopen(f"{base}/{name}", timeout=120) as response, part.open("wb") as out:
                while chunk := response.read(1024 * 1024):
                    out.write(chunk)
                    digest.update(chunk)
            if digest.hexdigest() != expected:
                raise SystemExit(f"SHA-256 mismatch for {name}. Rerun to retry.")
            part.rename(path)
    if staging != dest:
        staging.rename(dest)
    print(f"Verified {len(files)} release files at {dest}")
