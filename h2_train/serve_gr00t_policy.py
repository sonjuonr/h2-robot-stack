"""Serve an H2 GR00T N1.7 checkpoint to the PC2 runner on a separate port.

Wire protocol: ZMQ REQ/REP multipart [JSON, head-left JPEG, left-wrist JPEG,
optional right-wrist JPEG]. Model inference runs in a worker; the 30 Hz robot request
path only returns a previously predicted action. If a chunk is exhausted before
replanning finishes, the server returns an error and PC2 latches HOLD.
"""

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import sys
import threading
import time

import cv2
import numpy as np
import zmq


SUPPORTED_VIDEO = (("head_left", "wrist_left"),
                   ("head_left", "wrist_left", "wrist_right"))
EXPECTED_STATE = ("left_arm", "right_arm", "left_grasp", "right_grasp")
EXECUTION_HORIZON = 8
ACTION_HORIZON = 16


def decode_jpeg(jpeg):
    image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    if image is None or image.shape != (320, 320, 3):
        raise ValueError("expected a 320x320 JPEG")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)[None, None]


def make_observation(state, images, prompt, video_keys):
    values = np.asarray(state, dtype=np.float32)
    if values.shape != (16,) or not np.isfinite(values).all():
        raise ValueError("state must contain 16 finite values")
    if tuple(video_keys) not in SUPPORTED_VIDEO or len(images) != len(video_keys):
        raise ValueError("GR00T images do not match the checkpoint camera modalities")
    return {
        "video": {key: decode_jpeg(jpeg) for key, jpeg in zip(video_keys, images)},
        "state": {
            "left_arm": values[:7][None, None],
            "right_arm": values[7:14][None, None],
            "left_grasp": values[14:15][None, None],
            "right_grasp": values[15:16][None, None],
        },
        "language": {"annotation.human.task_description": [[prompt]]},
    }


def decode_chunk(actions):
    parts = []
    for key, width in (("left_arm", 7), ("right_arm", 7),
                       ("left_grasp", 1), ("right_grasp", 1)):
        array = np.asarray(actions[key], dtype=np.float32)
        if array.ndim != 3 or array.shape[0] != 1 or array.shape[2] != width:
            raise ValueError(f"bad GR00T action shape for {key}: {array.shape}")
        parts.append(array[0])
    if len({part.shape[0] for part in parts}) != 1 or parts[0].shape[0] != ACTION_HORIZON:
        raise ValueError("GR00T action horizon must be 16 frames")
    chunk = np.concatenate(parts, axis=1)
    if not np.isfinite(chunk).all():
        raise ValueError("GR00T returned non-finite actions")
    if np.any(chunk[:, 14:] < -0.05) or np.any(chunk[:, 14:] > 1.05):
        raise ValueError("GR00T grasp output is outside the trained 0..1 range")
    return chunk


class ChunkWorker:
    def __init__(self, policy):
        self.policy = policy
        self.lock = threading.Condition()
        self.generation = 0
        self.pending = None
        self.busy = False
        self.next_chunk = None
        self.chunk = None
        self.cursor = 0
        self.error = None
        threading.Thread(target=self._run, daemon=True, name="gr00t-inference").start()

    def prime(self, observation):
        with self.lock:
            self.generation += 1
            self.pending = (self.generation, observation, True)
            self.next_chunk = None
            self.chunk = None
            self.cursor = 0
            self.error = None
            self.lock.notify_all()

    def status(self):
        with self.lock:
            return {"primed": self.chunk is not None or self.next_chunk is not None,
                    "inference_busy": self.busy, "error": self.error}

    def action(self, observation):
        with self.lock:
            if self.error:
                raise RuntimeError(self.error)
            if self.chunk is None or self.cursor >= EXECUTION_HORIZON:
                if self.next_chunk is not None:
                    self.chunk, self.next_chunk = self.next_chunk, None
                    self.cursor = 0
                elif self.chunk is None or self.cursor >= len(self.chunk):
                    raise RuntimeError("GR00T action chunk not ready; PC2 must HOLD")
            action = self.chunk[self.cursor].copy()
            self.cursor += 1
            if self.cursor >= 4 and self.pending is None and not self.busy and self.next_chunk is None:
                self.pending = (self.generation, observation, False)
                self.lock.notify_all()
            return action

    def _run(self):
        while True:
            with self.lock:
                while self.pending is None:
                    self.lock.wait()
                generation, observation, reset = self.pending
                self.pending = None
                self.busy = True
            try:
                if reset:
                    self.policy.reset()
                actions, _ = self.policy.get_action(observation)
                chunk = decode_chunk(actions)
                error = None
            except Exception as exc:
                chunk = None
                error = f"GR00T inference failed: {exc}"
            with self.lock:
                self.busy = False
                if generation == self.generation:
                    self.next_chunk = chunk
                    self.error = error


class TrialRecorder:
    def __init__(self, root, model, video_keys):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.model = str(model)
        self.video_keys = video_keys
        self.rows = None
        self.index = 0

    def frame(self, seq, state, images, action, reset):
        if reset or self.rows is None:
            if self.rows:
                self.rows.close()
            self.index += 1
            folder = self.root / f"trial_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{self.index:02d}"
            folder.mkdir(exist_ok=False)
            (folder / "model.json").write_text(json.dumps({"type": "gr00t", "model": self.model,
                                                           "cameras": self.video_keys}) + "\n")
            self.rows = (folder / "frames.jsonl").open("w", buffering=1)
            self.folder = folder
        stem = f"{int(seq):06d}"
        for key, jpeg in zip(self.video_keys, images):
            (self.folder / f"{stem}_{key}.jpg").write_bytes(jpeg)
        self.rows.write(json.dumps({"seq": seq, "time": time.time(), "state": state,
                                    "action": action.tolist()}) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--gr00t-repo", required=True, type=Path)
    parser.add_argument("--bind", default="tcp://127.0.0.1:47021")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--prompt", default="Place the coffee bottle into the box.")
    parser.add_argument("--record-dir", required=True, type=Path)
    args = parser.parse_args()
    if not args.model.is_dir() or not (args.model / "config.json").is_file():
        parser.error("a fine-tuned local GR00T checkpoint with config.json is required")
    if not (args.gr00t_repo / "gr00t/policy/gr00t_policy.py").is_file():
        parser.error("--gr00t-repo must point to Isaac-GR00T source")
    # The training host keeps its gated Cosmos processor in a local mirror under
    # the vendor checkout. Resolve the checkpoint's relative model name there.
    backbone_name = json.loads((args.model / "config.json").read_text()).get("model_name")
    if backbone_name and (args.gr00t_repo / backbone_name / "preprocessor_config.json").is_file():
        os.chdir(args.gr00t_repo)
    sys.path.insert(0, str(args.gr00t_repo))
    from gr00t.data.embodiment_tags import EmbodimentTag
    from gr00t.data.types import ActionFormat, ActionRepresentation, ActionType
    from gr00t.policy.gr00t_policy import Gr00tPolicy

    policy = Gr00tPolicy(model_path=str(args.model), embodiment_tag=EmbodimentTag.NEW_EMBODIMENT,
                         device=args.device, strict=True)
    config = policy.get_modality_config()
    video_keys = tuple(config["video"].modality_keys)
    if video_keys not in SUPPORTED_VIDEO:
        raise ValueError(f"unsupported H2 GR00T cameras: {video_keys}")
    for key, expected in (("state", EXPECTED_STATE), ("action", EXPECTED_STATE)):
        if tuple(config[key].modality_keys) != expected:
            raise ValueError(f"checkpoint {key} modality does not match H2 three-camera training: {config[key].modality_keys}")
    if len(config["video"].delta_indices) != 1 or len(config["state"].delta_indices) != 1:
        raise ValueError("this bridge requires one observation frame per modality")
    if config["action"].delta_indices != list(range(ACTION_HORIZON)):
        raise ValueError("checkpoint action horizon must be the trained 16 frames")
    actions = config["action"].action_configs or []
    if len(actions) != 4 or any(action.type != ActionType.NON_EEF or action.format != ActionFormat.DEFAULT
                                for action in actions) or [action.rep for action in actions] != [
                                    ActionRepresentation.RELATIVE, ActionRepresentation.RELATIVE,
                                    ActionRepresentation.ABSOLUTE, ActionRepresentation.ABSOLUTE]:
        raise ValueError("checkpoint arm/grasp action semantics do not match H2")
    # Force the first CUDA compile and validate a full action before exposing the
    # service as ready. No robot command or trial recording occurs here.
    warmup_started = time.monotonic()
    blank = np.full((320, 320, 3), 110, dtype=np.uint8)
    ok, encoded = cv2.imencode(".jpg", blank)
    if not ok:
        raise RuntimeError("GR00T warmup image encode failed")
    dummy = make_observation(np.zeros(16, dtype=np.float32),
                             [encoded.tobytes()] * len(video_keys), args.prompt, video_keys)
    policy.reset()
    warmup_actions, _ = policy.get_action(dummy)
    decode_chunk(warmup_actions)
    warmup_seconds = round(time.monotonic() - warmup_started, 2)
    worker = ChunkWorker(policy)
    recorder = TrialRecorder(args.record_dir, args.model, video_keys)
    context = zmq.Context()
    socket = context.socket(zmq.REP)
    socket.setsockopt(zmq.LINGER, 0)
    socket.bind(args.bind)
    print(f"GR00T ready: {args.model} on {args.device}; {args.bind}; warmup {warmup_seconds}s", flush=True)
    try:
        while True:
            parts = socket.recv_multipart()
            seq = None
            try:
                header = json.loads(parts[0])
                if len(parts) == 1 and header.get("ping"):
                    socket.send_json({"ok": True, "model_type": "gr00t", "model": str(args.model),
                                      "record_dir": str(args.record_dir), "cameras": video_keys,
                                      "prompt": args.prompt, "warmup_seconds": warmup_seconds,
                                      **worker.status()})
                    continue
                if len(parts) != 1 + len(video_keys):
                    raise ValueError("GR00T request image count does not match checkpoint cameras")
                seq = header["seq"]
                obs = make_observation(header["state"], parts[1:], args.prompt, video_keys)
                if header.get("prime"):
                    worker.prime(obs)
                    reply = {"seq": seq, "priming": True}
                else:
                    action = worker.action(obs)
                    if not header.get("dry_run"):
                        recorder.frame(seq, header["state"], parts[1:], action,
                                       bool(header.get("reset")))
                    reply = {"seq": seq, "action": action.tolist()}
            except Exception as exc:
                reply = {"seq": seq, "error": str(exc)}
            socket.send_json(reply)
    finally:
        if recorder.rows:
            recorder.rows.close()
        socket.close()
        context.term()


if __name__ == "__main__":
    main()
