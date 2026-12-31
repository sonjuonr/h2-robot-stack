#!/usr/bin/env python3
"""Install the three-camera ACT policy from the public release or the lab copy."""

import argparse
import os
from pathlib import Path
import subprocess
import tempfile

from h2_train.fetch_release import fetch, matches

ROOT = Path(__file__).resolve().parent
RUN = "coffee_box_act_all127_3cam_20261204"
DEST = ROOT / "h2_train" / "runs" / RUN / "final_model"
MANIFEST = ROOT / "h2_train" / "act_127.sha256"
TAG = "act-127-3cam-30000"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gb300", action="store_true", help="Use rsync over lab SSH instead of GitHub")
    args = parser.parse_args()
    if not args.gb300 or DEST.exists():
        fetch(TAG, MANIFEST, DEST)
        return
    DEST.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=DEST.parent) as tmp:
        staging = Path(tmp) / "final_model"
        staging.mkdir()
        host = os.environ.get("H2_GR00T_HOST", "parclab@100.68.14.12")
        src = f"{host}:/data/h2_act/runs/{RUN}/train/checkpoints/last/pretrained_model/"
        subprocess.run(["rsync", "-rt", "--", src, str(staging)], check=True)
        for line in MANIFEST.read_text().splitlines():
            digest, name = line.split()
            if not matches(staging / name, digest):
                raise SystemExit(f"SHA-256 mismatch for {name}. No existing model replaced.")
        staging.rename(DEST)
    print(f"ACT checkpoint verified at {DEST}")


if __name__ == "__main__":
    main()
