"""Create reproducible train/validation selections for all coffee-to-box data."""

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path


GROUPS = (
    "coffee_into_box_20261201",
    "groot_colelction_1",
    "ramdom_pick_and_place",
    "right_hand_pick_and_place",
)
EXPECTED = dict(zip(GROUPS, (39, 50, 19, 19), strict=True))
EXCLUDED = {"right_hand_pick_and_place/episode_0006": "no right-hand closure or grasp command"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--act-split", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261204)
    parser.add_argument("--all-train-overlap-val", action="store_true",
                        help="Train on all 127 and draw 25 validation episodes from the same pool")
    args = parser.parse_args()

    rows = [json.loads(line) for line in (args.dataset / "meta/h2_episodes.jsonl").read_text().splitlines()]
    grouped: dict[str, list[int]] = defaultdict(list)
    names = {}
    for index, row in enumerate(rows):
        source = Path(row["source"])
        group = source.parent.name
        if group not in EXPECTED:
            raise ValueError(f"unexpected source group: {group}")
        if row["episode_index"] != index or row["label"] != "success":
            raise ValueError(f"bad source episode index/label: {index}")
        names[index] = f"{group}/{source.name}"
        grouped[group].append(index)
    if {group: len(grouped[group]) for group in GROUPS} != EXPECTED:
        raise ValueError(f"unexpected group counts: {dict((group, len(grouped[group])) for group in GROUPS)}")

    if args.all_train_overlap_val:
        train = list(range(len(rows)))
        val = sorted(random.Random(args.seed).sample(train, 25))
        excluded_indices = []
        if len([i for i in val if names[i].startswith("right_hand_pick_and_place/")]) == 0:
            raise ValueError("random sample did not include any right-hand validation trajectories")
    else:
        old = json.loads(args.act_split.read_text())
        train = list(old["train_episode_indices"])
        val = list(old["val_episode_indices"])
        if sorted(train + val) != grouped[GROUPS[0]]:
            raise ValueError("coffee group does not match the previously held-out split")
        for group in GROUPS[1:]:
            candidates = [i for i in grouped[group] if names[i] not in EXCLUDED]
            rng = random.Random(f"{args.seed}:{group}")
            rng.shuffle(candidates)
            n_val = round(len(candidates) * 0.2)
            val.extend(candidates[:n_val])
            train.extend(candidates[n_val:])
        train.sort()
        val.sort()
        excluded_indices = [i for i, name in names.items() if name in EXCLUDED]
        if set(train) & set(val) or sorted(train + val + excluded_indices) != list(range(len(rows))):
            raise ValueError("split must partition all converted episodes")
    split = {
        "seed": args.seed,
        "validation_overlaps_training": args.all_train_overlap_val,
        "train_episode_indices": train,
        "val_episode_indices": val,
        "train_sources": [names[i] for i in train],
        "val_sources": [names[i] for i in val],
        "excluded": [{"episode_index": i, "source": names[i], "reason": EXCLUDED[names[i]]} for i in excluded_indices],
    }
    out = args.dataset / "meta/split.json"
    out.write_text(json.dumps(split, indent=2) + "\n")
    print(f"{out}: {len(train)} train / {len(val)} validation / {len(excluded_indices)} excluded")
    for group in GROUPS:
        print(group, sum(names[i].startswith(group + "/") for i in train),
              sum(names[i].startswith(group + "/") for i in val))


if __name__ == "__main__":
    main()
