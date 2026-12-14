"""Serve the trained ACT policy on the GPU host to the H2 PC2 runner.

Protocol: ZeroMQ REQ/REP multipart [JSON header, head-left JPEG, wrist-left JPEG,
optional wrist-right JPEG]. The required cameras come from the checkpoint.
The reply is JSON {seq, action: 16 unnormalized values}. One request = one 30 Hz action.
Run with the same LeRobot 0.4.4 environment used for training.
"""
import argparse
import json
from pathlib import Path
import time

import cv2
import numpy as np
import torch
import zmq
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.factory import make_pre_post_processors


class TrialRecorder:
    """Save the exact images, state, and returned action used in each live trial."""

    def __init__(self, root, model):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.model = str(model)
        self.trial = None
        self.index = 0
        self.rows = None

    def frame(self, seq, state, head_jpeg, wrist_jpeg, right_jpeg, action, reset):
        if reset or self.trial is None:
            if self.rows is not None:
                self.rows.close()
            self.index += 1
            self.trial = self.root / f"trial_{time.strftime('%Y%m%d_%H%M%S')}_{self.index:02d}"
            self.trial.mkdir(exist_ok=False)
            (self.trial / "model.json").write_text(json.dumps({"model": self.model, "started_at": time.time()}) + "\n")
            self.rows = (self.trial / "frames.jsonl").open("w", buffering=1)
            print(f"Recording ACT trial: {self.trial}", flush=True)
        stem = f"{int(seq):06d}"
        (self.trial / f"{stem}_head_left.jpg").write_bytes(head_jpeg)
        (self.trial / f"{stem}_wrist_left.jpg").write_bytes(wrist_jpeg)
        row = {"seq": seq, "time": time.time(), "state": state.tolist(),
               "action": action.tolist(), "head": f"{stem}_head_left.jpg",
               "wrist": f"{stem}_wrist_left.jpg"}
        if right_jpeg is not None:
            (self.trial / f"{stem}_wrist_right.jpg").write_bytes(right_jpeg)
            row["wrist_right"] = f"{stem}_wrist_right.jpg"
        self.rows.write(json.dumps(row) + "\n")

    def close(self):
        if self.rows is not None:
            self.rows.close()


def decode_rgb(jpeg):
    bgr = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None or bgr.shape[:2] != (320, 320):
        raise ValueError("expected a valid 320x320 JPEG")
    return torch.from_numpy(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).copy()).permute(2, 0, 1).float().unsqueeze(0) / 255.0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, default=Path(__file__).parent / "runs/coffee_box_act_all127_3cam_20261204/final_model")
    p.add_argument("--bind", default="tcp://0.0.0.0:47020")
    p.add_argument("--device", default="cuda")
    p.add_argument("--record-dir", type=Path, help="record live trial inputs and returned actions here")
    args = p.parse_args()
    config = PreTrainedConfig.from_pretrained(str(args.model), local_files_only=True)
    # The full checkpoint includes ResNet. Avoid a separate torchvision download.
    config.pretrained_backbone_weights = None
    config.device = args.device
    policy = ACTPolicy.from_pretrained(str(args.model), config=config, strict=True)
    if policy.config.n_action_steps != 5 or policy.config.chunk_size != 30:
        raise ValueError("runner expects the trained ACT 30/5 action schedule")
    pre, post = make_pre_post_processors(
        policy.config, pretrained_path=str(args.model),
        preprocessor_overrides={"device_processor": {"device": args.device}},
    )
    camera_keys = tuple(k for k in policy.config.input_features if k.startswith("observation.images."))
    cameras = tuple(k.removeprefix("observation.images.") for k in camera_keys)
    if cameras not in (("head_left", "wrist_left"), ("head_left", "wrist_left", "wrist_right")):
        raise ValueError(f"unsupported ACT camera set: {cameras}")
    # Complete the first CUDA inference before accepting robot requests. The
    # PC2 runner intentionally has a short action deadline during live motion.
    warm_image = torch.zeros((1, 3, 320, 320), dtype=torch.float32)
    warm_state = torch.zeros((1, 16), dtype=torch.float32)
    with torch.inference_mode():
        warm_obs = {key: warm_image.clone() for key in camera_keys}
        warm_obs["observation.state"] = warm_state
        post(policy.select_action(pre(warm_obs)))
    policy.reset()
    print("ACT first-inference warmup complete", flush=True)
    recorder = TrialRecorder(args.record_dir, args.model) if args.record_dir else None
    context = zmq.Context()
    sock = context.socket(zmq.REP)
    sock.setsockopt(zmq.LINGER, 0)
    sock.bind(args.bind)
    print(f"ACT ready: {args.model} on {args.device}; {args.bind}", flush=True)
    try:
        while True:
            parts = sock.recv_multipart()
            seq = None
            try:
                if len(parts) == 1 and json.loads(parts[0]).get("ping"):
                    sock.send_json({"ok": True, "model_type": "act", "model": str(args.model),
                                    "cameras": cameras,
                                    "record_dir": str(args.record_dir) if recorder else None})
                    continue
                if len(parts) != len(cameras) + 1:
                    raise ValueError(f"expected header and {len(cameras)} JPEG images")
                msg = json.loads(parts[0])
                seq = msg["seq"]
                state = np.asarray(msg["state"], np.float32)
                if state.shape != (16,) or not np.isfinite(state).all():
                    raise ValueError("state must be 16 finite floats")
                if msg.get("reset"):
                    policy.reset()
                obs = {key: decode_rgb(jpeg) for key, jpeg in zip(camera_keys, parts[1:])}
                obs["observation.state"] = torch.from_numpy(state).unsqueeze(0)
                with torch.inference_mode():
                    action = post(policy.select_action(pre(obs))).squeeze(0).detach().cpu().numpy()
                if action.shape != (16,) or not np.isfinite(action).all():
                    raise ValueError("ACT produced invalid action")
                if recorder is not None:
                    recorder.frame(seq, state, parts[1], parts[2],
                                   parts[3] if len(cameras) == 3 else None,
                                   action, bool(msg.get("reset")))
                reply = {"seq": seq, "action": action.tolist()}
            except Exception as exc:
                reply = {"seq": seq, "error": str(exc)}
            sock.send_json(reply)
    finally:
        if recorder is not None:
            recorder.close()
        sock.close()
        context.term()


if __name__ == "__main__":
    main()
