"""Compare ACT and joint-hold errors on the most active validation frames."""

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from lerobot.datasets.factory import resolve_delta_timestamps
from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.factory import make_pre_post_processors


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--split", type=Path, required=True)
    args = parser.parse_args()

    episodes = json.loads(args.split.read_text())["val_episode_indices"]
    meta = LeRobotDatasetMetadata(args.repo_id, root=args.dataset_root)
    policy = ACTPolicy.from_pretrained(str(args.model)).to("cuda").eval()
    dataset = LeRobotDataset(
        args.repo_id,
        root=args.dataset_root,
        episodes=episodes,
        delta_timestamps=resolve_delta_timestamps(policy.config, meta),
        video_backend="torchcodec",
    )
    preprocessor, _ = make_pre_post_processors(policy.config, pretrained_path=str(args.model))
    loader = DataLoader(dataset, batch_size=16, num_workers=4, pin_memory=True)
    mean = torch.as_tensor(meta.stats["action"]["mean"], dtype=torch.float32)
    std = torch.as_tensor(meta.stats["action"]["std"], dtype=torch.float32)

    act_errors = []
    hold_errors = []
    with torch.inference_mode():
        for raw in loader:
            processed = preprocessor(raw)
            prediction = policy.predict_action_chunk(processed).cpu() * std + mean
            target_arms = raw["action"][:, :5, :14]
            state_arms = raw["observation.state"][:, None, :14]
            valid = ~raw["action_is_pad"][:, :5].any(dim=1)
            act_errors.append((prediction[:, :5, :14] - target_arms).abs().mean(dim=(1, 2))[valid])
            hold_errors.append((state_arms - target_arms).abs().mean(dim=(1, 2))[valid])
    act = torch.cat(act_errors)
    hold = torch.cat(hold_errors)
    threshold = hold.quantile(0.75)
    most_active = hold >= threshold
    print(json.dumps({
        "valid_frames": len(act),
        "top_quartile_threshold_rad": threshold.item(),
        "all_act_mae_rad": act.mean().item(),
        "all_hold_mae_rad": hold.mean().item(),
        "active_frames": int(most_active.sum().item()),
        "active_act_mae_rad": act[most_active].mean().item(),
        "active_hold_mae_rad": hold[most_active].mean().item(),
    }, indent=2))


if __name__ == "__main__":
    main()
