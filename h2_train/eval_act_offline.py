"""Evaluate saved ACT checkpoints on held-out LeRobot episodes and log to TensorBoard."""

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from lerobot.datasets.factory import resolve_delta_timestamps
from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.factory import make_pre_post_processors


def evaluate(checkpoint: Path, dataset_root: Path, repo_id: str, episodes: list[int], batch_size: int):
    model_dir = checkpoint / "pretrained_model"
    torch.manual_seed(0)
    policy = ACTPolicy.from_pretrained(str(model_dir)).to("cuda")
    preprocessor, _ = make_pre_post_processors(policy.config, pretrained_path=str(model_dir))
    meta = LeRobotDatasetMetadata(repo_id, root=dataset_root)
    dataset = LeRobotDataset(
        repo_id,
        root=dataset_root,
        episodes=episodes,
        delta_timestamps=resolve_delta_timestamps(policy.config, meta),
        video_backend="torchcodec",
    )
    loader = DataLoader(dataset, batch_size=batch_size, num_workers=4, pin_memory=True)
    action_std = torch.as_tensor(meta.stats["action"]["std"], dtype=torch.float32, device="cuda")
    sums = {
        "loss": 0.0,
        "l1_loss": 0.0,
        "kld_loss": 0.0,
        "inference_l1_loss": 0.0,
        "inference_l1_first5": 0.0,
        "inference_l1_step0": 0.0,
        "inference_arm_l1_first5": 0.0,
        "inference_arm_mae_rad_first5": 0.0,
        "inference_left_grip_mae_first5": 0.0,
    }
    count = 0
    with torch.inference_mode():
        for batch in loader:
            batch = preprocessor(batch)
            # ACT only encodes ground-truth actions for its VAE loss in train mode.
            policy.train()
            loss, details = policy(batch)
            policy.eval()
            actions = policy.predict_action_chunk(batch)
            error = (batch["action"] - actions).abs() * ~batch["action_is_pad"].unsqueeze(-1)
            inference_l1 = error.mean()
            inference_l1_first5 = error[:, :5].mean()
            inference_l1_step0 = error[:, 0].mean()
            arm_l1_first5 = error[:, :5, :14].mean()
            arm_mae_rad_first5 = (error[:, :5, :14] * action_std[:14]).mean()
            left_grip_mae_first5 = (error[:, :5, 14] * action_std[14]).mean()
            n = len(batch["action"])
            sums["loss"] += loss.item() * n
            sums["l1_loss"] += details["l1_loss"] * n
            sums["kld_loss"] += details.get("kld_loss", 0.0) * n
            sums["inference_l1_loss"] += inference_l1.item() * n
            sums["inference_l1_first5"] += inference_l1_first5.item() * n
            sums["inference_l1_step0"] += inference_l1_step0.item() * n
            sums["inference_arm_l1_first5"] += arm_l1_first5.item() * n
            sums["inference_arm_mae_rad_first5"] += arm_mae_rad_first5.item() * n
            sums["inference_left_grip_mae_first5"] += left_grip_mae_first5.item() * n
            count += n
    return {key: value / count for key, value in sums.items()} | {"frames": count}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--checkpoint", type=Path, action="append", required=True)
    args = parser.parse_args()
    episodes = json.loads(args.split.read_text())["val_episode_indices"]
    writer = SummaryWriter(log_dir=str(args.run_root / "tensorboard"))
    try:
        for checkpoint in args.checkpoint:
            step = int(checkpoint.name)
            metrics = evaluate(checkpoint, args.dataset_root, args.repo_id, episodes, args.batch_size)
            for key, value in metrics.items():
                if key != "frames":
                    writer.add_scalar(f"val/{key}", value, step)
            writer.flush()
            output = {"step": step, **metrics}
            (checkpoint / "val_metrics.json").write_text(json.dumps(output, indent=2) + "\n")
            print(json.dumps(output), flush=True)
    finally:
        writer.close()


if __name__ == "__main__":
    main()
