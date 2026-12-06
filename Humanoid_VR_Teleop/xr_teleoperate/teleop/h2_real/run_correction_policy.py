"""Single-owner H2 policy-to-PICO correction capture. Run only in standing FSM 4.

Policy and teleoperation never publish from separate processes. PICO X freezes the
policy target immediately; wrist alignment gates the human IK takeover. Every
saved episode has a policy prefix and human correction frames for offline imitation
learning. Software HOLD is not a physical emergency stop.
"""
import argparse
import json
import os
import signal
import sys
import threading
import time

import numpy as np
import zmq

from run_act_policy import (DT, HandClient, PolicyClient, StopGate, keyboard,
                            letterbox_jpeg, move_to_prepare, DEFAULT_HOME_Q,
                            H2ArmSdk, H2_ArmController, H2_ArmIK, ImageClient,
                            ChannelFactoryInitialize)
from correction_web import start_correction_web
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "televuer", "src"))
from televuer import TeleVuerWrapper
from teleop.utils.collect_session import _rot_angle_deg, min_jerk
from teleop.utils.episode_writer import EpisodeWriter


def disk_check(path, min_free_gb=20):
    if not os.path.isdir(path):
        raise RuntimeError("Correction dataset is missing; create it on the mounted SSD first")
    if os.stat(path).st_dev == os.stat("/").st_dev:
        raise RuntimeError("Correction dataset is on the system disk; mount the SSD on PC2")
    if not os.access(path, os.W_OK):
        raise RuntimeError("Correction dataset is not writable")
    st = os.statvfs(path)
    free = st.f_bavail * st.f_frsize / 1e9
    if free < min_free_gb:
        raise RuntimeError(f"Correction SSD has only {free:.1f} GB free")
    return round(free, 1)


def trigger_to_grasp(value):
    return float(np.clip(1.0 - float(value) / 10.0, 0.0, 1.0))


class CorrectionGate(StopGate):
    def __init__(self, model, dataset_dir):
        super().__init__(model)
        self.dataset_dir = dataset_dir
        self.intervened = threading.Event()
        self.label = None
        self.pico_fresh = False
        self.pico_age_ms = None
        self.align = None
        self.frames = 0
        self.human_frames = 0
        self.episode = None
        self.takeover_at = None
        self.intervention_reason = None

    def status(self):
        result = super().status()
        with self.lock:
            result.update({"mode": "correction", "dataset_dir": self.dataset_dir,
                           "pico_fresh": self.pico_fresh, "pico_age_ms": self.pico_age_ms,
                           "align": self.align, "frames": self.frames,
                           "human_frames": self.human_frames, "episode": self.episode,
                           "intervention_reason": self.intervention_reason})
        return result

    def request_start(self):
        with self.lock:
            if not self.pico_fresh:
                return False
            return super().request_start()

    def request_intervene(self, reason):
        with self.lock:
            if self.stopped.is_set() or self.phase != "running":
                return False
            if not self.pico_fresh:
                self.latch("PICO tracking stale at intervention")
                return False
            self.intervened.set()
            self.running = False
            self.phase = "intervention_align"
            self.intervention_reason = reason
            self.takeover_at = time.time()
            fresh = time.time() - self.arm.get_lowstate_time() < 0.2
            if not fresh:
                self.latch("arm feedback stale at intervention")
                return False
            self.hold_q = self.arm.get_current_dual_arm_q()
            self.arm.ctrl_dual_arm(self.hold_q, self.ik.gravity_tau(self.hold_q))
            return True

    def request_label(self, label):
        with self.lock:
            if self.phase != "human_control" or self.label is not None:
                return False
            self.label = label
            return True

    def command(self, q, tau):
        with self.lock:
            if self.stopped.is_set() or self.phase not in ("preparing", "running"):
                return False
            self.arm.ctrl_dual_arm(q, tau)
            return True

    def human_command(self, q, tau):
        with self.lock:
            if self.stopped.is_set() or self.phase != "human_control":
                return False
            self.arm.ctrl_dual_arm(q, tau)
            return True


def button_loop(gate, tv, stop):
    previous = {"x": False, "a": False, "b": False, "y": False}
    y_since = None
    while not stop.is_set():
        try:
            source = tv.tvuer
            age = time.monotonic() - source.last_motion_event
            fresh = bool(source.motion_data_ready and 0 <= age < 0.35)
            with gate.lock:
                gate.pico_fresh = fresh
                gate.pico_age_ms = round(age * 1000) if source.motion_data_ready else None
            current = {"x": bool(source.left_ctrl_aButton), "a": bool(source.right_ctrl_aButton),
                       "b": bool(source.right_ctrl_bButton), "y": bool(source.left_ctrl_bButton)}
            if fresh:
                if current["x"] and not previous["x"]:
                    gate.request_intervene("PICO left X")
                if current["a"] and not previous["a"]:
                    gate.request_label("success")
                if current["b"] and not previous["b"]:
                    gate.request_label("fail")
                if current["y"]:
                    y_since = y_since or time.monotonic()
                    if time.monotonic() - y_since > 1.0:
                        gate.request_label("discard")
                else:
                    y_since = None
            previous = current
        except Exception as exc:
            if gate.phase in ("running", "intervention_align", "human_control"):
                gate.latch(f"PICO input error: {exc}")
        stop.wait(0.02)


def wrist_alignment(ik, q, tele):
    left, right = ik.fk_wrists(q)
    errors = []
    for observed, target in ((tele.left_wrist_pose, left), (tele.right_wrist_pose, right)):
        observed = np.asarray(observed, float)
        if observed.shape != (4, 4) or not np.isfinite(observed).all():
            return None
        errors.extend((round(float(np.linalg.norm(observed[:3, 3] - target[:3, 3])) * 100, 1),
                       round(_rot_angle_deg(observed[:3, :3], target[:3, :3]), 1)))
    return errors


def record_frame(writer, image, measured, action, hand_q, hands, source, gate,
                 tele=None, policy_action=None, frames=None, observed_at=None,
                 hand_joints=None):
    if frames is None:
        head_frame = image.get_head_frame()
        left_frame = image.get_left_wrist_frame()
        right_frame = image.get_right_wrist_frame()
        head = head_frame.bgr if head_frame else None
        left = left_frame.bgr if left_frame else None
        right = right_frame.bgr if right_frame else None
    else:
        head, left, right = frames
    if head is None or left is None or right is None:
        raise RuntimeError("Camera frame missing during correction recording")
    half = head.shape[1] // 2
    joint_q = hands.q if hand_joints is None else hand_joints
    state = {"left_arm": {"qpos": measured[:7].tolist(), "qvel": [], "torque": []},
             "right_arm": {"qpos": measured[7:].tolist(), "qvel": [], "torque": []},
             "left_ee": {"qpos": joint_q[0].tolist(), "qvel": [], "torque": []},
             "right_ee": {"qpos": joint_q[1].tolist(), "qvel": [], "torque": []},
             "body": {"qpos": gate.arm.get_current_head_q().tolist()}}
    target = {"left_arm": {"qpos": action[:7].tolist(), "qvel": [], "torque": []},
              "right_arm": {"qpos": action[7:14].tolist(), "qvel": [], "torque": []},
              "left_ee": {"qpos": [float(hands.grasp[0])], "qvel": [], "torque": []},
              "right_ee": {"qpos": [float(hands.grasp[1])], "qvel": [], "torque": []},
              "body": {"qpos": gate.arm.get_head_target().tolist()}}
    xr = None if tele is None else {"ready": bool(tele.motion_data_ready),
                                    "left_wrist": np.asarray(tele.left_wrist_pose).round(5).tolist(),
                                    "right_wrist": np.asarray(tele.right_wrist_pose).round(5).tolist(),
                                    "left_trigger": float(tele.left_ctrl_triggerValue),
                                    "right_trigger": float(tele.right_ctrl_triggerValue)}
    writer.add_item(colors={"color_0": head[:, :half].copy(), "color_1": head[:, half:].copy(),
                            "color_2": left.copy(), "color_3": right.copy()},
                    states=state, actions=target, t=observed_at or time.time(), source=source,
                    hand_grasp_state=hand_q.tolist(), xr=xr,
                    arm_cmd_sent=gate.arm.get_arm_q_cmd().tolist(),
                    hand_server_alive=bool(hands.enabled),
                    policy_action=None if policy_action is None else policy_action.tolist())
    gate.frames += 1
    if source == "human":
        gate.human_frames += 1


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--server", required=True)
    p.add_argument("--model", choices=("act", "gr00t"), required=True)
    p.add_argument("--dataset-dir", required=True)
    p.add_argument("--task-goal", required=True)
    p.add_argument("--operator", default="")
    p.add_argument("--camera-host", default="192.168.123.163")
    p.add_argument("--hand-host", default="192.168.123.163")
    p.add_argument("--iface", default="eth0")
    p.add_argument("--head-pose", default="35,0")
    p.add_argument("--timeout-ms", type=int, default=250)
    p.add_argument("--max-action-age-ms", type=float, default=150)
    p.add_argument("--max-action-step", type=float, default=0.04)
    p.add_argument("--max-tracking-error", type=float, default=0.35)
    p.add_argument("--web-port", type=int, default=8093)
    args = p.parse_args()
    disk_check(args.dataset_dir)
    gate = CorrectionGate(args.model, args.dataset_dir)
    image = ImageClient(host=args.camera_host, request_bgr=True)
    config = image.get_cam_config()
    if not config["head_camera"]["binocular"] or not config["left_wrist_camera"]["enable_zmq"] or not config["right_wrist_camera"]["enable_zmq"]:
        raise RuntimeError("Correction capture requires binocular head and both wrist cameras")
    # Spawn the PICO service before the web and keyboard threads exist.
    tv = TeleVuerWrapper(use_hand_tracking=False, binocular=True,
                         img_shape=config["head_camera"]["image_shape"],
                         display_mode="immersive", zmq=config["head_camera"]["enable_zmq"],
                         webrtc=config["head_camera"]["enable_webrtc"],
                         webrtc_url=f"https://{args.camera_host}:{config['head_camera']['webrtc_port']}/offer",
                         arm_reference_mode="head_yaw")
    hands = HandClient(args.hand_host, 47010)
    policy = PolicyClient(args.server, args.timeout_ms, args.model)
    gate.hands = hands
    writer = None
    sdk = None
    web = None
    stop_buttons = threading.Event()
    released = False
    episode_open = False
    try:
        web = start_correction_web(gate, port=args.web_port)
        server_info = policy.ping()
        if not server_info.get("record_dir"):
            raise RuntimeError("Policy server must record trials")
        gate.record_dir = server_info["record_dir"]
        writer = EpisodeWriter(args.dataset_dir, task_goal=args.task_goal,
                               frequency=30, rerun_log=False)
        ChannelFactoryInitialize(0, networkInterface=args.iface)
        sdk = H2ArmSdk()
        sdk.enable()  # requires standing FSM 4
        gate.ik = H2_ArmIK(hand_payload=True)
        gate.arm = H2_ArmController(motion_mode=True, simulation_mode=False, velocity_limit=3.0)
        pitch, yaw = map(float, args.head_pose.split(","))
        gate.arm.set_head_target(np.radians(pitch), np.radians(yaw))
        threading.Thread(target=button_loop, args=(gate, tv, stop_buttons), daemon=True).start()
        if sys.stdin.isatty():
            threading.Thread(target=keyboard, args=(gate,), daemon=True).start()
        signal.signal(signal.SIGINT, lambda *_: gate.latch("SIGINT"))
        signal.signal(signal.SIGTERM, lambda *_: gate.latch("SIGTERM"))
        signal.signal(signal.SIGHUP, lambda *_: gate.latch("SIGHUP"))
        for _ in range(70):
            hands.tick([0, 0])
            if time.monotonic() - hands.last_reply < 0.5 and hands.enabled:
                break
            time.sleep(0.03)
        if time.monotonic() - hands.last_reply >= 0.5 or not hands.enabled or not hands.supports_freeze or hands.latched_hold:
            raise RuntimeError("Sharpa hand server unavailable or prior HOLD latched")
        gate.phase = "waiting_prepare"
        while not gate.prepare.is_set() and not gate.stopped.is_set():
            hands.tick([0, 0])
            if time.time() - gate.arm.get_lowstate_time() > 0.2:
                gate.latch("arm feedback stale before prepare")
            time.sleep(DT)
        if not gate.stopped.is_set():
            move_to_prepare(gate, DEFAULT_HOME_Q, 0.5)
        if not gate.stopped.is_set():
            if args.model == "gr00t":
                head = image.get_head_frame().bgr
                left = image.get_left_wrist_frame().bgr
                right = image.get_right_wrist_frame().bgr
                if head is None or left is None or right is None:
                    raise RuntimeError("Camera missing at A pose")
                q = gate.arm.get_current_dual_arm_q()
                state = np.concatenate((q, hands.tick([0, 0])))
                policy.prime(state, letterbox_jpeg(head[:, :head.shape[1] // 2]),
                             letterbox_jpeg(left), letterbox_jpeg(right))
                deadline = time.monotonic() + 30
                while not gate.stopped.is_set() and time.monotonic() < deadline:
                    hands.tick([0, 0])
                    if policy.ping().get("primed"):
                        break
                    time.sleep(0.1)
                else:
                    if not gate.stopped.is_set():
                        raise RuntimeError("GR00T prime timed out")
        if not gate.stopped.is_set():
            gate.ready.set()
            gate.phase = "ready"
        last_q = DEFAULT_HOME_Q.copy()
        reset = True
        align_since = None
        human_started = None
        last_disk_check = time.monotonic()
        while not gate.exit.is_set():
            tick = time.monotonic()
            try:
                hand_q = hands.tick(hands.grasp if gate.phase not in ("waiting_prepare", "ready") else [0, 0])
                hand_joints = hands.q.copy()
                if gate.stopped.is_set():
                    if episode_open:
                        writer.save_episode(meta={"label": "interrupted", "model": args.model,
                                                  "task": args.task_goal, "source": "policy_to_human",
                                                  "intervention_at": gate.takeover_at,
                                                  "reason": gate.hold_reason})
                        episode_open = False
                    time.sleep(DT)
                    continue
                if time.time() - gate.arm.get_lowstate_time() > 0.2:
                    raise RuntimeError("arm feedback stale")
                if episode_open and time.monotonic() - last_disk_check > 10:
                    disk_check(args.dataset_dir)
                    if writer.item_data_queue.qsize() > 150:
                        raise RuntimeError("SSD writer is falling behind the control loop")
                    last_disk_check = time.monotonic()
                phase = gate.phase
                if phase == "ready" and gate.start.is_set():
                    if not gate.pico_fresh:
                        raise RuntimeError("PICO tracking is stale")
                    disk_check(args.dataset_dir)
                    if not writer.is_ready() or not writer.create_episode():
                        raise RuntimeError("Previous correction episode is still saving")
                    episode_open = True
                    gate.episode = writer.episode_id
                    gate.frames = gate.human_frames = 0
                    gate.running = True
                    gate.phase = "running"
                    phase = "running"
                if phase == "running":
                    if not gate.pico_fresh:
                        raise RuntimeError("PICO tracking lost during autonomous run")
                    if time.monotonic() - hands.last_reply > 0.5 or not hands.enabled or hands.latched_hold:
                        raise RuntimeError("hand feedback stale")
                    head = image.get_head_frame().bgr
                    left = image.get_left_wrist_frame().bgr
                    right = image.get_right_wrist_frame().bgr
                    if head is None or left is None or right is None:
                        raise RuntimeError("policy camera stale")
                    measured = gate.arm.get_current_dual_arm_q()
                    observed_at = time.time()
                    state = np.concatenate((measured, hand_q))
                    request_at = time.monotonic()
                    action = policy.action(state, letterbox_jpeg(head[:, :head.shape[1] // 2]),
                                           letterbox_jpeg(left), letterbox_jpeg(right), reset=reset)
                    if gate.phase != "running":
                        continue
                    if (time.monotonic() - request_at) * 1000 > args.max_action_age_ms:
                        raise RuntimeError("policy action arrived too late")
                    reset = False
                    limits = gate.ik.reduced_robot.model
                    if np.any(action[:14] < limits.lowerPositionLimit - 0.05) or np.any(action[:14] > limits.upperPositionLimit + 0.05):
                        raise RuntimeError("policy action exceeds URDF limits")
                    q = measured + np.clip(action[:14] - measured, -args.max_action_step, args.max_action_step)
                    if np.max(np.abs(last_q - measured)) > args.max_tracking_error:
                        raise RuntimeError("arm tracking error")
                    with gate.lock:
                        sent = gate.command(q, gate.ik.gravity_tau(q))
                        if sent and gate.phase == "running":
                            hands.tick(action[14:])
                    if sent:
                        record_frame(writer, image, measured, q, hand_q, hands, "policy", gate,
                                     policy_action=action, frames=(head, left, right), observed_at=observed_at,
                                     hand_joints=hand_joints)
                        last_q = q
                elif phase == "intervention_align":
                    if not gate.pico_fresh:
                        gate.align = None
                        if time.time() - gate.takeover_at > 5:
                            raise RuntimeError("PICO tracking lost during takeover alignment")
                        time.sleep(DT)
                        continue
                    tele = tv.get_tele_data()
                    errors = wrist_alignment(gate.ik, gate.hold_q, tele)
                    gate.align = errors
                    aligned = errors is not None and errors[0] < 6 and errors[2] < 6 and errors[1] < 40 and errors[3] < 40
                    align_since = (align_since or time.monotonic()) if aligned else None
                    if align_since is not None and time.monotonic() - align_since >= 0.3:
                        gate.ik.reset(gate.hold_q)
                        human_started = time.monotonic()
                        gate.phase = "human_control"
                elif phase == "human_control":
                    if not gate.pico_fresh:
                        raise RuntimeError("PICO tracking lost during correction")
                    tele = tv.get_tele_data()
                    head = image.get_head_frame().bgr
                    left = image.get_left_wrist_frame().bgr
                    right = image.get_right_wrist_frame().bgr
                    if head is None or left is None or right is None:
                        raise RuntimeError("correction camera stale")
                    measured = gate.arm.get_current_dual_arm_q()
                    dq = gate.arm.get_current_dual_arm_dq()
                    observed_at = time.time()
                    ik_q, ik_tau = gate.ik.solve_ik(tele.left_wrist_pose, tele.right_wrist_pose, measured, dq)
                    alpha = min_jerk(min(1.0, (time.monotonic() - human_started) / 0.6))
                    desired = gate.hold_q + alpha * (ik_q - gate.hold_q)
                    q = measured + np.clip(desired - measured, -args.max_action_step, args.max_action_step)
                    if np.max(np.abs(last_q - measured)) > args.max_tracking_error:
                        raise RuntimeError("arm tracking error during correction")
                    if not gate.human_command(q, gate.ik.gravity_tau(q) if alpha < 1 else ik_tau):
                        continue
                    hands.tick([trigger_to_grasp(tele.left_ctrl_triggerValue),
                                trigger_to_grasp(tele.right_ctrl_triggerValue)])
                    record_frame(writer, image, measured, q, hand_q, hands, "human", gate,
                                 tele=tele, frames=(head, left, right), observed_at=observed_at,
                                 hand_joints=hand_joints)
                    last_q = q
                    with gate.lock:
                        label = gate.label
                    if label is not None:
                        writer.save_episode(meta={"label": label, "model": args.model,
                                                  "model_path": server_info.get("model"),
                                                  "prompt": server_info.get("prompt"),
                                                  "task": args.task_goal, "operator": args.operator,
                                                  "source": "policy_to_human",
                                                  "intervention_at": gate.takeover_at,
                                                  "intervention_reason": gate.intervention_reason,
                                                  "policy_frames": gate.frames - gate.human_frames,
                                                  "human_frames": gate.human_frames},
                                            discard=label == "discard")
                        episode_open = False
                        gate.latch("correction " + label + " saved")
                elif phase == "ready":
                    if time.monotonic() - hands.last_reply > 0.5:
                        raise RuntimeError("hand feedback stale before start")
            except Exception as exc:
                gate.latch(str(exc))
            time.sleep(max(0.0, DT - (time.monotonic() - tick)))
        gate.arm.ctrl_dual_arm_go_home(target=gate.arm.park_q(), release=True)
        sdk.disable()
        released = True
    except Exception as exc:
        if gate.arm is None:
            if sdk is not None and sdk.enabled:
                sdk.disable()
            raise
        gate.latch(f"runtime error: {exc}")
        while not gate.exit.is_set():
            try:
                hands.tick(hands.grasp)
            except OSError:
                pass
            time.sleep(DT)
        gate.arm.ctrl_dual_arm_go_home(target=gate.arm.park_q(), release=True)
        sdk.disable()
        released = True
    finally:
        stop_buttons.set()
        if writer is not None:
            if episode_open:
                writer.save_episode(meta={"label": "interrupted", "model": args.model,
                                          "task": args.task_goal, "source": "policy_to_human"})
            writer.close()
        if web is not None:
            web.shutdown()
            web.server_close()
        policy.close()
        hands.close()
        tv.tvuer.close()
        image.close()
        if sdk is not None and sdk.enabled and not released:
            print("Correction runner remains enabled in HOLD; use Park to release.", flush=True)


if __name__ == "__main__":
    main()
