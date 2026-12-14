#!/usr/bin/env python3
"""Install the three-camera ACT policy from the private release or the lab copy."""

import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parent
RUN = "coffee_box_act_all127_3cam_20261204"
DEST = ROOT / "h2_train" / "runs" / RUN / "final_model"
REPO = "sonjuonr/h2-robot-stack"
TAG = "act-127-3cam-30000"


def verify(folder):
    for line in (ROOT / "h2_train" / "act_127.sha256").read_text().splitlines():
        digest, name = line.split()
        file = folder / name
        if not file.is_file():
            raise SystemExit(f"Missing ACT file: {file}. No existing model replaced.")
        with file.open("rb") as src:
            actual = hashlib.file_digest(src, "sha256").hexdigest()
        if actual != digest:
            raise SystemExit(f"Missing or mismatched ACT file: {file}. No existing model replaced.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gb300", action="store_true", help="Use rsync over lab SSH instead of GitHub CLI")
    args = parser.parse_args()
    if not DEST.exists():
        DEST.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=DEST.parent) as tmp:
            staging = Path(tmp) / "final_model"
            staging.mkdir()
            if args.gb300:
                host = os.environ.get("H2_GR00T_HOST", "parclab@100.68.14.12")
                src = f"{host}:/data/h2_act/runs/{RUN}/train/checkpoints/last/pretrained_model/"
                cmd = ["rsync", "-rt", "--", src, str(staging)]
            else:
                cmd = ["gh", "release", "download", TAG, "--repo", REPO, "--dir", str(staging)]
            if not shutil.which(cmd[0]):
                raise SystemExit(f"Install {cmd[0]} first. Use gh auth login for GitHub or ./fetch_act.py --gb300 for SSH.")
            subprocess.run(cmd, check=True)
            verify(staging)
            staging.rename(DEST)
    else:
        verify(DEST)
    print(f"ACT checkpoint verified at {DEST}")


if __name__ == "__main__":
    main()
