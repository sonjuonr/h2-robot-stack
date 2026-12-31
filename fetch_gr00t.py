#!/usr/bin/env python3
"""Install the three-camera H2 GR00T N1.7 inference checkpoint (11.7 GiB)."""

import argparse
from pathlib import Path

from h2_train.fetch_release import fetch

TRAIN = Path(__file__).resolve().parent / "h2_train"
DEFAULT = TRAIN / "runs" / "coffee_box_gr00t_n17_all127_3cam_20261204" / "checkpoint-2000"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=DEFAULT, help="New checkpoint directory")
    args = parser.parse_args()
    fetch("gr00t-n17-127-3cam-2000", TRAIN / "gr00t_127.sha256", args.dest.expanduser().absolute())
