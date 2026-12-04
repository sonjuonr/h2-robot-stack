"""Simple offline action baselines on the ACT validation episodes."""

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--split", type=Path, required=True)
    args = parser.parse_args()

    episodes = json.loads(args.split.read_text())["val_episode_indices"]
    meta = LeRobotDatasetMetadata(args.repo_id, root=args.dataset_root)
    dataset = LeRobotDataset(
        args.repo_id,
        root=args.dataset_root,
        episodes=episodes,
        delta_timestamps={"action": [i / meta.fps for i in range(30)]},
        video_backend="torchcodec",
    )
    loader = DataLoader(dataset, batch_size=16, num_workers=4)
    mean = torch.as_tensor(meta.stats["action"]["mean"], dtype=torch.float32)
    std = torch.as_tensor(meta.stats["action"]["std"], dtype=torch.float32).clamp_min(1e-8)
    names = ("mean", "hold_arms_mean_grip", "hold_arms_measured_left_grip")
    sums = {f"{name}_{horizon}": 0.0 for name in names for horizon in ("all", "first5", "step0")}
    sums.update({f"{name}_{metric}": 0.0 for name in names for metric in ("arm_l1_first5", "arm_mae_rad_first5", "left_grip_mae_first5")})
    count = 0
    for batch in loader:
        action = batch["action"]
        state = batch["observation.state"]
        mask = ~batch["action_is_pad"].unsqueeze(-1)
        n = len(state)
        hold_arms_mean_grip = torch.cat((state[:, :14], mean[14:].expand(n, -1)), dim=-1)
        hold_arms_measured_left_grip = torch.cat((state[:, :15], mean[15:].expand(n, -1)), dim=-1)
        predictions = {
            "mean": mean,
            "hold_arms_mean_grip": hold_arms_mean_grip.unsqueeze(1),
            "hold_arms_measured_left_grip": hold_arms_measured_left_grip.unsqueeze(1),
        }
        errors = {name: ((action - pred) / std).abs() * mask for name, pred in predictions.items()}
        for name, error in errors.items():
            sums[f"{name}_all"] += error.mean().item() * n
            sums[f"{name}_first5"] += error[:, :5].mean().item() * n
            sums[f"{name}_step0"] += error[:, 0].mean().item() * n
            sums[f"{name}_arm_l1_first5"] += error[:, :5, :14].mean().item() * n
            sums[f"{name}_arm_mae_rad_first5"] += (error[:, :5, :14] * std[:14]).mean().item() * n
            sums[f"{name}_left_grip_mae_first5"] += (error[:, :5, 14] * std[14]).mean().item() * n
        count += n
    print(json.dumps({key: value / count for key, value in sums.items()} | {"frames": count}, indent=2))


if __name__ == "__main__":
    main()
