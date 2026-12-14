"""Run open-loop action evaluation on every episode in a prepared H2 dataset."""

import argparse
import importlib.util
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from gr00t.data.dataset.lerobot_episode_loader import LeRobotEpisodeLoader
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.eval.open_loop_eval import evaluate_single_trajectory
from gr00t.policy.gr00t_policy import Gr00tPolicy


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True, type=Path)
    parser.add_argument("--dataset-path", required=True, type=Path)
    parser.add_argument("--modality-config-path", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--validation-overlaps-training", action="store_true")
    args = parser.parse_args()

    spec = importlib.util.spec_from_file_location("h2_sharpa_eval_config", args.modality_config_path)
    if spec is None or spec.loader is None:
        raise ValueError(f"Cannot load modality config: {args.modality_config_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    tag = EmbodimentTag.NEW_EMBODIMENT
    policy = Gr00tPolicy(
        embodiment_tag=tag,
        model_path=str(args.model_path),
        device="cuda" if torch.cuda.is_available() else "cpu",
    )
    policy.model.action_head.num_inference_timesteps = 4
    loader = LeRobotEpisodeLoader(
        dataset_path=str(args.dataset_path),
        modality_configs=policy.get_modality_config(),
    )
    source_path = args.dataset_path / "meta/source_episodes.jsonl"
    sources = (
        [json.loads(line) for line in source_path.read_text().splitlines()]
        if source_path.exists()
        else None
    )
    if sources is not None and len(sources) != len(loader):
        raise ValueError("source episode metadata does not match evaluation dataset")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results = []
    grouped = defaultdict(list)
    for traj_id in range(len(loader)):
        mse, mae = evaluate_single_trajectory(
            policy,
            loader,
            traj_id,
            tag,
            steps=400,
            execution_horizon=16,
            save_plot_path=str(args.output_dir / f"traj_{traj_id}.jpeg"),
        )
        row = {"traj_id": traj_id, "mse": float(mse), "mae": float(mae)}
        if sources is not None:
            source_name = sources[traj_id]["source_name"]
            row["source_name"] = source_name
            grouped[source_name.split("/", 1)[0]].append(row)
        results.append(row)
    report = {
        "model_path": str(args.model_path),
        "dataset_path": str(args.dataset_path),
        "validation_overlaps_training": args.validation_overlaps_training,
        "episodes": len(results),
        "average_mse": float(np.mean([row["mse"] for row in results])),
        "average_mae": float(np.mean([row["mae"] for row in results])),
        "by_source_group": {
            group: {
                "episodes": len(rows),
                "average_mse": float(np.mean([row["mse"] for row in rows])),
                "average_mae": float(np.mean([row["mae"] for row in rows])),
            }
            for group, rows in sorted(grouped.items())
        },
        "results": results,
    }
    (args.output_dir / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
