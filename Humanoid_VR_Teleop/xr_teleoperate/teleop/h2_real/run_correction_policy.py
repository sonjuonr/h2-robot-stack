"""Single-owner H2 policy-to-PICO correction capture. Run only in standing FSM 4.

Policy and teleoperation never publish from separate processes. PICO X freezes the
policy target immediately; PICO A begins a two-second motionless human standby.
Both processed PICO wrists must then align with the held robot wrists before
another A confirms readiness. Each grip anchors its own arm without a jump.
A second X hands control back to a reset policy from the corrected state. Per-frame source
and episode segments distinguish policy from human imitation data. Software HOLD
is not a physical emergency stop.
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
from teleop.utils.collect_session import draw_overlay
from teleop.utils.episode_writer import EpisodeWriter
from relative_clutch import CalibratedClutch, wrist_alignment_error


ALIGN_CM = 6.0
ALIGN_DEG = 40.0
ALIGN_DWELL_S = 0.3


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
        self.standby_until = None
        self.activate_human = threading.Event()
        self.alignment = None
        self.alignment_ready = False
        self.alignment_since = None
        self.left_clutch = False
        self.right_clutch = False
        self.frames = 0
        self.human_frames = 0
        self.episode = None
        self.takeover_at = None
        self.intervention_reason = None
        self.reset_requested = threading.Event()
        self.saved_label = None
        self.resume_count = 0
        self.interventions = []
        self.segments = []

    def status(self):
        result = super().status()
        with self.lock:
            result.update({"mode": "correction", "dataset_dir": self.dataset_dir,
                           "pico_fresh": self.pico_fresh, "pico_age_ms": self.pico_age_ms,
                           "standby_remaining_s": (max(0., self.standby_until - time.monotonic())
                                                    if self.phase == "human_standby" and self.standby_until else 0.),
                           "alignment": self.alignment, "alignment_ready": self.alignment_ready,
                           "alignment_tol_cm": ALIGN_CM, "alignment_tol_deg": ALIGN_DEG,
                           "left_clutch": self.left_clutch, "right_clutch": self.right_clutch,
                           "control_mode": "calibrated_teleop_clutch",
                           "frames": self.frames,
                           "human_frames": self.human_frames, "episode": self.episode,
                           "intervention_reason": self.intervention_reason,
                           "saved_label": self.saved_label,
                           "resume_count": self.resume_count,
                           "resume_supported": True})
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
            fresh = time.time() - self.arm.get_lowstate_time() < 0.2
            if not fresh:
                self.latch("arm feedback stale at intervention")
                return False
            self.intervened.set()
            self.running = False
            self.phase = "intervention_paused"
            self.standby_until = None
            self.activate_human.clear()
            self.alignment = None
            self.alignment_ready = False
            self.alignment_since = None
            self.left_clutch = self.right_clutch = False
            self.intervention_reason = reason
            self.takeover_at = time.time()
            self.interventions.append({"at": self.takeover_at, "frame": self.frames,
                                       "reason": reason})
            self.hold_q = self.arm.get_current_dual_arm_q()
            self.arm.ctrl_dual_arm(self.hold_q, self.ik.gravity_tau(self.hold_q))
            return True

    def request_begin_human(self):
        """Start a motionless two-second countdown before alignment confirmation."""
        with self.lock:
            if (self.stopped.is_set() or self.phase != "intervention_paused" or
                    not self.pico_fresh or
                    time.time() - self.arm.get_lowstate_time() >= 0.2):
                return False
            self.hold_q = self.arm.get_current_dual_arm_q()
            self.arm.ctrl_dual_arm(self.hold_q, self.ik.gravity_tau(self.hold_q))
            self.standby_until = time.monotonic() + 2.0
            self.phase = "human_standby"
            self.alignment = None
            self.alignment_ready = False
            self.alignment_since = None
            if self.interventions:
                self.interventions[-1]["standby_started_at"] = time.time()
            return True

    def request_activate_human(self):
        """Require measured alignment before allowing either arm to move."""
        with self.lock:
            if (self.stopped.is_set() or self.phase != "human_align" or
                    not self.alignment_ready or
                    not self.pico_fresh or
                    time.time() - self.arm.get_lowstate_time() >= 0.2):
                return False
            self.activate_human.set()
            return True

    def request_resume(self):
        """Freeze the corrected pose before resetting the policy at that state."""
        with self.lock:
            if self.stopped.is_set() or self.phase != "human_control" or not self.pico_fresh:
                return False
            if time.time() - self.arm.get_lowstate_time() >= 0.2:
                self.latch("arm feedback stale before policy resume")
                return False
            self.hold_q = self.arm.get_current_dual_arm_q()
            self.arm.ctrl_dual_arm(self.hold_q, self.ik.gravity_tau(self.hold_q))
            self.running = False
            self.phase = "resuming_policy"
            if self.interventions:
                self.interventions[-1]["human_end_exclusive_frame"] = self.frames
                self.interventions[-1]["resume_requested_at"] = time.time()
            return True

    def request_label(self, label):
        with self.lock:
            if self.stopped.is_set() or self.phase not in ("human_control", "running") or self.label is not None:
                return False
            if time.time() - self.arm.get_lowstate_time() >= 0.2:
                self.latch("arm feedback stale before episode label")
                return False
            self.label = label
            self.hold_q = self.arm.get_current_dual_arm_q()
            self.arm.ctrl_dual_arm(self.hold_q, self.ik.gravity_tau(self.hold_q))
            self.running = False
            self.phase = "label_pending"
            return True

    def request_reset(self):
        """A new trial requires an explicit operator request after the SSD save finishes."""
        with self.lock:
            if self.stopped.is_set() or self.phase != "episode_done" or not self.pico_fresh:
                return False
            self.ready.clear()
            self.reset_requested.set()
            self.phase = "resetting"
            return True

    def request_park(self):
        with self.lock:
            if self.phase == "episode_done" and not self.exit.is_set():
                self.phase = "parking"
                self.exit.set()
                return True
            return super().request_park()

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


class PicoButtonRouter:
    """Phase-specific controls; a held key never carries into the next phase."""
    def __init__(self):
        self.previous = {"x": False, "a": False, "b": False, "y": False}
        self.down_at = {"a": None, "y": None}
        self.down_phase = {"a": None, "y": None}
        self.fired = {"a": False, "y": False}

    def update(self, gate, current, fresh, now):
        phase = gate.phase
        for key in ("a", "y"):
            if not current[key]:
                self.down_at[key] = self.down_phase[key] = None
                self.fired[key] = False
            elif not fresh:
                # A tracking gap requires releasing and pressing again.
                self.down_at[key] = self.down_phase[key] = None
                self.fired[key] = True
            elif not self.previous[key]:
                self.down_at[key], self.down_phase[key], self.fired[key] = now, phase, False
        if fresh:
            a_edge = current["a"] and not self.previous["a"]
            x_edge = current["x"] and not self.previous["x"]
            b_edge = current["b"] and not self.previous["b"]
            if phase == "running":
                if x_edge or (a_edge and not gate.resume_count):
                    gate.request_intervene("PICO left X" if x_edge else "PICO right A")
                elif a_edge and gate.resume_count:
                    gate.request_label("success")
                elif b_edge:
                    gate.request_label("fail")
            elif phase == "human_control":
                if x_edge:
                    gate.request_resume()
                elif a_edge:
                    gate.request_label("success")
                elif b_edge:
                    gate.request_label("fail")
            elif phase == "intervention_paused":
                if a_edge:
                    gate.request_begin_human()
            elif phase == "human_align":
                if a_edge:
                    gate.request_activate_human()
            elif (phase, self.down_phase["a"]) in (("waiting_prepare", "waiting_prepare"),
                                                    ("ready", "ready"),
                                                    ("episode_done", "episode_done")):
                delay = 1.5 if phase == "episode_done" else 1.0
                if current["a"] and not self.fired["a"] and now - self.down_at["a"] >= delay:
                    self.fired["a"] = True
                    {"waiting_prepare": gate.request_prepare,
                     "ready": gate.request_start,
                     "episode_done": gate.request_reset}[phase]()
            if (current["y"] and self.down_phase["y"] == phase and
                    not self.fired["y"] and now - self.down_at["y"] >= 1.0):
                self.fired["y"] = True
                if phase == "human_control":
                    gate.request_label("discard")
                elif phase in ("waiting_prepare", "preparing", "ready", "running",
                               "intervention_paused", "human_standby", "human_align", "resuming_policy", "label_pending",
                               "saving", "episode_done", "resetting"):
                    gate.latch("PICO left Y")
        self.previous = current.copy()


def button_loop(gate, tv, stop):
    router = PicoButtonRouter()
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
            router.update(gate, current, fresh, time.monotonic())
        except Exception as exc:
            if gate.phase in ("running", "intervention_paused", "human_standby", "human_align", "human_control", "resuming_policy"):
                gate.latch(f"PICO input error: {exc}")
        stop.wait(0.02)


def correction_overlay_lines(status):
    """Short, phase-specific instructions that fit inside each PICO eye view."""
    phase = status.get("phase")
    if phase == "waiting_prepare":
        if not status.get("pico_fresh"):
            return ["AT SIDES - TRACKING STALE", "MOVE BOTH CONTROLLERS"]
        return ["AT SIDES - CHECK CLEAR PATH", "HOLD RIGHT A 1s: MOVE TO A"]
    if phase == "preparing":
        return ["MOVING TO A POSE", "KEEP ARM PATH CLEAR"]
    if phase == "ready":
        if not status.get("pico_fresh"):
            return ["A POSE - TRACKING STALE", "MOVE BOTH CONTROLLERS"]
        return ["A POSE - RESET THE SCENE", "HOLD RIGHT A 1s: START + REC"]
    if phase == "running":
        if status.get("resume_count"):
            return ["POLICY CONTINUING - REC", "LEFT X: TAKE OVER AGAIN",
                    "RIGHT A: SUCCESS  B: FAILURE", "HOLD LEFT Y 1s: HOLD"]
        return ["POLICY RUNNING - REC", "WRONG MOVE? RIGHT A OR LEFT X", "RIGHT B: FAILURE  Y HOLD"]
    if phase == "intervention_paused":
        if not status.get("pico_fresh"):
            return ["POLICY PAUSED - TRACKING STALE", "MOVE BOTH CONTROLLERS"]
        return ["POLICY PAUSED - ARMS HOLD", "RELEASE, TAP RIGHT A: STANDBY", "NO ARM MOVE UNTIL GRIP"]
    if phase == "human_standby":
        remaining = status.get("standby_remaining_s", 0.)
        return [f"HUMAN STANDBY - {remaining:.1f}s", "ARMS HOLD - RELEASE BOTH GRIPS",
                "NEXT: POSITION CONTROLLERS"]
    if phase == "human_align":
        if not status.get("pico_fresh"):
            return ["ARMS HOLD - TRACKING STALE", "MOVE BOTH CONTROLLERS"]
        align = status.get("alignment")
        if not align:
            return ["ARMS HOLD - ALIGN BOTH WRISTS", "WAIT FOR PICO TRACKING"]
        line = f"L {align['left_cm']:.0f}cm/{align['left_deg']:.0f}deg R {align['right_cm']:.0f}cm/{align['right_deg']:.0f}deg"
        if status.get("alignment_ready"):
            return ["BOTH WRISTS ALIGNED - ARMS HOLD", line, "TAP RIGHT A; THEN GRIP TO MOVE"]
        return ["ALIGN PICO TO ROBOT WRISTS", line,
                f"NEED <{ALIGN_CM:.0f}cm / <{ALIGN_DEG:.0f}deg EACH"]
    if phase == "human_control":
        left = "ON" if status.get("left_clutch") else "OFF"
        right = "ON" if status.get("right_clutch") else "OFF"
        return [f"CALIBRATED L {left} / R {right}", "GRIP: MOVE  RELEASE: FREEZE",
                "X: POLICY  A/B: LABEL  Y: DISCARD"]
    if phase == "resuming_policy":
        return ["HOLDING CORRECTED POSE", "RESETTING POLICY - WAIT"]
    if phase == "label_pending":
        return ["EPISODE LABEL RECEIVED", "SAVING TO SSD - WAIT"]
    if phase == "saving":
        return ["SAVING EPISODE TO SSD", "ARMS HOLDING - PLEASE WAIT"]
    if phase == "episode_done":
        label = (status.get("saved_label") or "").upper()
        result = "EPISODE DISCARDED" if label == "DISCARD" else f"EPISODE {label} SAVED"
        if not status.get("pico_fresh"):
            return [result, "TRACKING STALE - MOVE CONTROLLERS", "CLEAR ARM PATH BEFORE RESET"]
        return [result, "RESET SCENE; CLEAR ARM PATH",
                "HOLD RIGHT A 1.5s: A POSE", "WEB: PARK TO FINISH"]
    if phase == "resetting":
        return ["RESETTING TO A POSE", "KEEP ARM PATH CLEAR"]
    if phase == "hold":
        reason = status.get("hold_reason") or ""
        return ["HOLD - ARMS ENABLED", "WEB: PARK TO RELEASE"]
    if phase == "parking":
        return ["PARKING ARMS", "KEEP ARM PATH CLEAR"]
    return ["CORRECTION STARTING", "WAIT FOR READY"]


def video_loop(image, tv, gate, stop):
    """Keep the PICO head image live in every correction phase.

    The camera subscriber already runs in its own thread. Reading its latest
    decoded frame here leaves the arm control loop independent of video FPS.
    """
    warned_at = 0.0
    while not stop.is_set():
        try:
            frame = image.get_head_frame()
            if frame is not None and frame.bgr is not None:
                # Overlay only the headset copy; the camera frames written to the SSD
                # by record_frame() remain untouched for model training.
                try:
                    shown = draw_overlay(frame.bgr, correction_overlay_lines(gate.status()),
                                         True, top_fraction=0.12)
                except Exception as exc:
                    # A bad caption must never remove the operator's camera view.
                    if time.monotonic() - warned_at > 5.0:
                        print(f"PICO overlay error; showing raw camera: {exc}", flush=True)
                        warned_at = time.monotonic()
                    shown = frame.bgr
                tv.render_to_xr(shown)
            elif time.monotonic() - warned_at > 5.0:
                print("PICO video: waiting for a decoded head-camera frame", flush=True)
                warned_at = time.monotonic()
        except Exception as exc:
            if stop.is_set():
                break
            if time.monotonic() - warned_at > 5.0:
                print(f"PICO video error: {exc}", flush=True)
                warned_at = time.monotonic()
        stop.wait(1.0 / 30.0)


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
    frame_time = observed_at or time.time()
    writer.add_item(colors={"color_0": head[:, :half].copy(), "color_1": head[:, half:].copy(),
                            "color_2": left.copy(), "color_3": right.copy()},
                    states=state, actions=target, t=frame_time, source=source,
                    hand_grasp_state=hand_q.tolist(), xr=xr,
                    arm_cmd_sent=gate.arm.get_arm_q_cmd().tolist(),
                    hand_server_alive=bool(hands.enabled),
                    policy_action=None if policy_action is None else policy_action.tolist())
    if not gate.segments or gate.segments[-1]["source"] != source:
        if gate.segments:
            gate.segments[-1]["end_frame"] = gate.frames - 1
        gate.segments.append({"source": source, "start_frame": gate.frames,
                              "started_at": frame_time})
    gate.frames += 1
    if source == "human":
        gate.human_frames += 1


def episode_metadata(args, gate, server_info, label, reason=None):
    segments = [dict(segment) for segment in gate.segments]
    if segments:
        segments[-1]["end_frame"] = gate.frames - 1
    metadata = {"label": label, "model": args.model,
                "model_path": server_info.get("model"),
                "prompt": server_info.get("prompt"),
                "task": args.task_goal, "operator": args.operator,
                "source": "policy_human_policy" if gate.resume_count else "policy_to_human",
                "intervention_at": gate.takeover_at,
                "intervention_reason": gate.intervention_reason,
                "interventions": [dict(event) for event in gate.interventions],
                "segments": segments, "resume_count": gate.resume_count,
                "policy_frames": gate.frames - gate.human_frames,
                "human_frames": gate.human_frames}
    if reason:
        metadata["reason"] = reason
    return metadata


def prime_gr00t_at_pose(args, image, gate, hands, policy, grasp=(0, 0), maintain_hold=False):
    if args.model != "gr00t" or gate.stopped.is_set():
        return
    head_frame = image.get_head_frame()
    left_frame = image.get_left_wrist_frame()
    right_frame = image.get_right_wrist_frame()
    head = None if head_frame is None else head_frame.bgr
    left = None if left_frame is None else left_frame.bgr
    right = None if right_frame is None else right_frame.bgr
    if head is None or left is None or right is None:
        raise RuntimeError("Camera missing before GR00T prime")
    state = np.concatenate((gate.arm.get_current_dual_arm_q(), hands.tick(grasp)))
    policy.prime(state, letterbox_jpeg(head[:, :head.shape[1] // 2]),
                 letterbox_jpeg(left), letterbox_jpeg(right))
    deadline = time.monotonic() + 30
    while not gate.stopped.is_set() and time.monotonic() < deadline:
        hands.tick(grasp)
        if maintain_hold:
            with gate.lock:
                if gate.phase != "resuming_policy":
                    return
                if not gate.pico_fresh:
                    raise RuntimeError("PICO tracking lost during policy prime")
                if time.time() - gate.arm.get_lowstate_time() >= 0.2:
                    raise RuntimeError("arm feedback stale during policy prime")
                if time.monotonic() - hands.last_reply > 0.5 or not hands.enabled or hands.latched_hold:
                    raise RuntimeError("hand feedback stale during policy prime")
                gate.arm.ctrl_dual_arm(gate.hold_q, gate.ik.gravity_tau(gate.hold_q))
        if policy.ping().get("primed"):
            return
        time.sleep(0.1)
    if not gate.stopped.is_set():
        raise RuntimeError("GR00T prime timed out")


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
    p.add_argument("--max-human-action-step", type=float, default=0.02)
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
    stop_video = threading.Event()
    video_thread = threading.Thread(target=video_loop, args=(image, tv, gate, stop_video),
                                    name="pico-head-video", daemon=True)
    video_thread.start()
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
            prime_gr00t_at_pose(args, image, gate, hands, policy)
        if not gate.stopped.is_set():
            gate.ready.set()
            gate.phase = "ready"
        last_q = DEFAULT_HOME_Q.copy()
        reset = True
        clutches = [CalibratedClutch(), CalibratedClutch()]
        frozen_q = DEFAULT_HOME_Q.copy()
        last_disk_check = time.monotonic()
        save_started_at = None
        while not gate.exit.is_set():
            tick = time.monotonic()
            try:
                hand_q = hands.tick(hands.grasp if gate.phase not in ("waiting_prepare", "ready") else [0, 0])
                hand_joints = hands.q.copy()
                if gate.stopped.is_set():
                    if episode_open:
                        writer.save_episode(meta=episode_metadata(args, gate, server_info,
                                                                  "interrupted", gate.hold_reason))
                        episode_open = False
                    time.sleep(DT)
                    continue
                if time.time() - gate.arm.get_lowstate_time() > 0.2:
                    raise RuntimeError("arm feedback stale")
                if (episode_open or gate.phase == "saving") and time.monotonic() - last_disk_check > 10:
                    disk_check(args.dataset_dir)
                    if writer.item_data_queue.qsize() > 150:
                        raise RuntimeError("SSD writer is falling behind the control loop")
                    last_disk_check = time.monotonic()
                phase = gate.phase
                if phase in ("intervention_paused", "human_standby", "human_align", "human_control", "resuming_policy", "label_pending") and (
                        time.monotonic() - hands.last_reply > 0.5 or
                        not hands.enabled or hands.latched_hold):
                    raise RuntimeError("hand feedback stale during correction")
                if phase in ("saving", "episode_done") and (
                        time.monotonic() - hands.last_reply > 0.5 or
                        not hands.enabled or hands.latched_hold):
                    raise RuntimeError("hand feedback stale after correction")
                if phase == "ready" and gate.start.is_set():
                    if not gate.pico_fresh:
                        raise RuntimeError("PICO tracking is stale")
                    disk_check(args.dataset_dir)
                    if not writer.is_ready() or not writer.create_episode():
                        raise RuntimeError("Previous correction episode is still saving")
                    episode_open = True
                    gate.episode = writer.episode_id
                    gate.frames = gate.human_frames = 0
                    gate.resume_count = 0
                    gate.interventions = []
                    gate.segments = []
                    gate.takeover_at = None
                    gate.intervention_reason = None
                    gate.label = None
                    gate.running = True
                    gate.phase = "running"
                    gate.start.clear()
                    gate.saved_label = None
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
                            grasp_target = action[14:]
                            if gate.resume_count:
                                # Keep the handoff from jumping the grasp target in one tick.
                                grasp_target = np.clip(grasp_target, hands.grasp - 0.05,
                                                       hands.grasp + 0.05)
                            hands.tick(grasp_target)
                    if sent:
                        record_frame(writer, image, measured, q, hand_q, hands, "policy", gate,
                                     policy_action=action, frames=(head, left, right), observed_at=observed_at,
                                     hand_joints=hand_joints)
                        last_q = q
                elif phase == "intervention_paused":
                    # request_intervene already issued the measured hold target.
                    gate.arm.ctrl_dual_arm(gate.hold_q, gate.ik.gravity_tau(gate.hold_q))
                elif phase == "human_standby":
                    # The countdown and subsequent alignment are motionless.
                    gate.arm.ctrl_dual_arm(gate.hold_q, gate.ik.gravity_tau(gate.hold_q))
                    if time.monotonic() >= gate.standby_until:
                        with gate.lock:
                            if gate.phase == "human_standby" and not gate.stopped.is_set():
                                gate.phase = "human_align"
                                gate.alignment = None
                                gate.alignment_ready = False
                                gate.alignment_since = None
                elif phase == "human_align":
                    gate.arm.ctrl_dual_arm(gate.hold_q, gate.ik.gravity_tau(gate.hold_q))
                    if not gate.pico_fresh:
                        with gate.lock:
                            gate.alignment = None
                            gate.alignment_ready = False
                            gate.alignment_since = None
                            gate.activate_human.clear()
                        continue
                    tele = tv.get_tele_data()
                    measured = gate.arm.get_current_dual_arm_q()
                    measured_fk = gate.ik.fk_wrists(measured)
                    left_cm, left_deg = wrist_alignment_error(tele.left_wrist_pose, measured_fk[0])
                    right_cm, right_deg = wrist_alignment_error(tele.right_wrist_pose, measured_fk[1])
                    aligned = (left_cm < ALIGN_CM and right_cm < ALIGN_CM and
                               left_deg < ALIGN_DEG and right_deg < ALIGN_DEG)
                    with gate.lock:
                        gate.alignment = {"left_cm": round(left_cm, 1), "left_deg": round(left_deg, 1),
                                          "right_cm": round(right_cm, 1), "right_deg": round(right_deg, 1)}
                        if aligned:
                            gate.alignment_since = gate.alignment_since or time.monotonic()
                        else:
                            gate.alignment_since = None
                        gate.alignment_ready = bool(aligned and gate.alignment_since and
                                                    time.monotonic() - gate.alignment_since >= ALIGN_DWELL_S)
                        if not gate.alignment_ready:
                            gate.activate_human.clear()
                    if gate.activate_human.is_set():
                        with gate.lock:
                            if (gate.phase == "human_align" and gate.alignment_ready and
                                    gate.pico_fresh and not gate.stopped.is_set()):
                                frozen_q = measured.copy()
                                gate.hold_q = frozen_q.copy()
                                gate.ik.reset(frozen_q)
                                for clutch in clutches:
                                    clutch.reset()
                                gate.left_clutch = gate.right_clutch = False
                                last_q = frozen_q.copy()
                                gate.activate_human.clear()
                                gate.phase = "human_control"
                                if gate.interventions:
                                    gate.interventions[-1]["human_started_at"] = time.time()
                                    gate.interventions[-1]["control_mode"] = "calibrated_teleop_clutch"
                                    gate.interventions[-1]["alignment_at_activate"] = dict(gate.alignment)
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
                    measured_fk = gate.ik.fk_wrists(measured)
                    inputs = ((tele.left_ctrl_squeezeValue, tele.left_wrist_pose,
                               tele.left_ctrl_triggerValue),
                              (tele.right_ctrl_squeezeValue, tele.right_wrist_pose,
                               tele.right_ctrl_triggerValue))
                    targets = []
                    grasps = hands.grasp.copy()
                    engaged = []
                    new_press = []
                    for side, (grip, controller, trigger) in enumerate(inputs):
                        was_engaged = clutches[side].engaged
                        target, hand_target, is_engaged, just_pressed = clutches[side].update(
                            grip, controller, measured_fk[side], hands.grasp[side],
                            trigger_to_grasp(trigger))
                        targets.append(target)
                        engaged.append(is_engaged)
                        new_press.append(just_pressed)
                        if (just_pressed or was_engaged and not is_engaged) and gate.interventions:
                            gate.interventions[-1].setdefault("clutch_events", []).append({
                                "at": time.time(), "frame": gate.frames,
                                "side": "left" if side == 0 else "right",
                                "action": "engage" if just_pressed else "release"})
                        if is_engaged:
                            grasps[side] = hand_target
                        elif was_engaged:
                            part = slice(side * 7, side * 7 + 7)
                            frozen_q[part] = measured[part]
                    with gate.lock:
                        gate.left_clutch, gate.right_clutch = engaged
                    if any(engaged):
                        ik_q, _ = gate.ik.solve_ik(targets[0], targets[1], measured, dq)
                        limits = gate.ik.reduced_robot.model
                        if (not np.isfinite(ik_q).all() or
                                np.any(ik_q < limits.lowerPositionLimit - 0.05) or
                                np.any(ik_q > limits.upperPositionLimit + 0.05)):
                            raise RuntimeError("human IK target invalid or outside arm limits")
                        desired = ik_q.copy()
                        for side in range(2):
                            part = slice(side * 7, side * 7 + 7)
                            if not engaged[side]:
                                desired[part] = frozen_q[part]
                            elif new_press[side]:
                                # The press itself is an anchor, never a move.
                                desired[part] = measured[part]
                    else:
                        desired = frozen_q.copy()
                    human_step = min(args.max_action_step, args.max_human_action_step)
                    q = measured + np.clip(desired - measured, -human_step, human_step)
                    if np.max(np.abs(last_q - measured)) > args.max_tracking_error:
                        raise RuntimeError("arm tracking error during correction")
                    with gate.lock:
                        if not gate.human_command(q, gate.ik.gravity_tau(q)):
                            continue
                        # Grip also gates fingers. Press captures the current
                        # trigger as a zero-change baseline; release freezes.
                        grasp_cmd = np.clip(grasps, hands.grasp - 0.05, hands.grasp + 0.05)
                        hands.tick(grasp_cmd)
                    if any(engaged):
                        record_frame(writer, image, measured, q, hand_q, hands, "human", gate,
                                     tele=tele, frames=(head, left, right), observed_at=observed_at,
                                     hand_joints=hand_joints)
                    last_q = q
                elif phase == "resuming_policy":
                    if not gate.pico_fresh:
                        raise RuntimeError("PICO tracking stale before policy resume")
                    if time.monotonic() - hands.last_reply > 0.5 or not hands.enabled or hands.latched_hold:
                        raise RuntimeError("hand feedback stale before policy resume")
                    disk_check(args.dataset_dir)
                    policy.ping()
                    prime_gr00t_at_pose(args, image, gate, hands, policy,
                                        grasp=hands.grasp.copy(), maintain_hold=True)
                    with gate.lock:
                        if gate.stopped.is_set() or gate.phase != "resuming_policy":
                            continue
                        if not gate.pico_fresh:
                            raise RuntimeError("PICO tracking stale after policy prime")
                        last_q = gate.arm.get_current_dual_arm_q()
                        reset = True
                        gate.resume_count += 1
                        if gate.interventions:
                            gate.interventions[-1]["resumed_at"] = time.time()
                        gate.running = True
                        gate.phase = "running"
                elif phase == "label_pending":
                    with gate.lock:
                        label = gate.label
                    if label is None:
                        raise RuntimeError("episode label missing")
                    writer.save_episode(meta=episode_metadata(args, gate, server_info, label),
                                        discard=label == "discard")
                    episode_open = False
                    save_started_at = time.monotonic()
                    with gate.lock:
                        if not gate.stopped.is_set():
                            gate.saved_label = label
                            gate.phase = "saving"
                elif phase == "saving":
                    if writer.is_ready():
                        with gate.lock:
                            if gate.phase == "saving":
                                gate.phase = "episode_done"
                    elif time.monotonic() - save_started_at > 120:
                        raise RuntimeError("correction SSD save timed out")
                elif phase == "resetting":
                    disk_check(args.dataset_dir)
                    if not gate.pico_fresh:
                        raise RuntimeError("PICO tracking stale before A-pose reset")
                    if time.monotonic() - hands.last_reply > 0.5 or not hands.enabled or hands.latched_hold:
                        raise RuntimeError("hand feedback stale before A-pose reset")
                    with gate.lock:
                        if gate.stopped.is_set():
                            continue
                        gate.phase = "preparing"
                        gate.reset_requested.clear()
                        gate.start.clear()
                    for _ in range(10):
                        if gate.stopped.is_set():
                            break
                        hands.tick([0, 0])
                        time.sleep(DT)
                    if not gate.stopped.is_set():
                        move_to_prepare(gate, DEFAULT_HOME_Q, 0.5)
                    if not gate.stopped.is_set():
                        prime_gr00t_at_pose(args, image, gate, hands, policy)
                    if not gate.stopped.is_set():
                        last_q = gate.arm.get_current_dual_arm_q()
                        reset = True
                        for clutch in clutches:
                            clutch.reset()
                        with gate.lock:
                            gate.label = None
                            gate.intervened.clear()
                            gate.standby_until = None
                            gate.activate_human.clear()
                            gate.alignment = None
                            gate.alignment_ready = False
                            gate.alignment_since = None
                            gate.left_clutch = gate.right_clutch = False
                            gate.intervention_reason = None
                            gate.takeover_at = None
                            gate.ready.set()
                            gate.phase = "ready"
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
        last_hand_warning = 0.0
        while not gate.exit.is_set():
            try:
                hands.tick(hands.grasp)
            except Exception as hand_error:
                # Never abandon arm control before an explicit Park because a
                # malformed hand reply or a dead hand service raised here.
                if time.monotonic() - last_hand_warning >= 5.0:
                    print(f"Hand feedback unavailable in HOLD: {hand_error}", flush=True)
                    last_hand_warning = time.monotonic()
            time.sleep(DT)
        gate.arm.ctrl_dual_arm_go_home(target=gate.arm.park_q(), release=True)
        sdk.disable()
        released = True
    finally:
        stop_buttons.set()
        stop_video.set()
        video_thread.join(timeout=1.0)
        if writer is not None:
            if episode_open:
                writer.save_episode(meta=episode_metadata(args, gate, server_info,
                                                          "interrupted", gate.hold_reason))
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
