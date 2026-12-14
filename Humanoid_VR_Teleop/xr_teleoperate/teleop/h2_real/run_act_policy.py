"""Run ACT or GR00T on a standing H2 from PC2, with a latched keyboard hold.

Start the matching ACT or GR00T GPU server first. This file runs on PC2 in
the h2tele environment. It never changes the H2 FSM. The keyboard must remain
attached to this terminal: r starts policy, SPACE/s/Ctrl-C freezes arms and hands,
x deliberately parks and releases arm_sdk after the hold. A physical e-stop remains
necessary; keyboard hold is a software stop, not a safety-rated stop.
"""
import argparse
import json
import os
import select
import signal
import socket
import sys
import termios
import threading
import time
import tty

import cv2
import numpy as np
import zmq

HERE = os.path.dirname(os.path.abspath(__file__))
TELEOP = os.path.dirname(HERE)
sys.path.insert(0, os.path.dirname(TELEOP))
sys.path.insert(0, TELEOP)
sys.path.insert(0, os.path.join(TELEOP, "teleimager", "src"))
os.chdir(TELEOP)  # H2 IK loads assets relative to teleop/
xml = os.path.join(os.path.dirname(TELEOP), "cyclonedds.xml")
if os.path.exists(xml):
    os.environ["CYCLONEDDS_URI"] = xml

from teleimager.image_client import ImageClient  # noqa: E402
from teleop.robot_control.robot_arm import H2_ArmController, side_waypoints  # noqa: E402
from teleop.robot_control.robot_arm_ik import H2_ArmIK  # noqa: E402
from teleop.utils.collect_session import DEFAULT_HOME_Q, min_jerk  # noqa: E402
from teleop.utils.motion_switcher import H2ArmSdk  # noqa: E402
from unitree_sdk2py.core.channel import ChannelFactoryInitialize  # noqa: E402
from act_web import start_web  # noqa: E402

SHARPA_CLOSE = np.radians([50, 0, 45, 0, 50, 70, 0, 80, 60, 70, 0, 80, 60,
                           70, 0, 80, 60, 10, 70, 0, 80, 60])
DT = 1.0 / 30.0


def letterbox_jpeg(bgr):
    if bgr is None or bgr.ndim != 3 or bgr.shape[2] != 3:
        raise RuntimeError("camera image missing")
    h, w = bgr.shape[:2]
    scale = min(320 / w, 320 / h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    resized = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA)
    out = np.zeros((320, 320, 3), np.uint8)
    out[(320 - nh) // 2:(320 - nh) // 2 + nh, (320 - nw) // 2:(320 - nw) // 2 + nw] = resized
    ok, jpeg = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return jpeg.tobytes()


class HandClient:
    def __init__(self, host, port):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setblocking(False)
        self.addr = (socket.gethostbyname(host), port)
        self.seq = 0
        self.last_reply = 0.0
        self.q = np.zeros((2, 22))
        self.grasp = np.zeros(2)
        self.enabled = False
        self.supports_freeze = False
        self.latched_hold = False
        self.frozen = False
        self.bad_replies = 0
        self.foreign_replies = 0
        self.lock = threading.Lock()

    def _send(self):
        self.seq += 1
        self.sock.sendto(json.dumps({"seq": self.seq, "left": float(self.grasp[0]),
                                     "right": float(self.grasp[1]), "hold": self.frozen}).encode(), self.addr)

    def freeze(self):
        with self.lock:
            self.frozen = True
            self._send()

    def tick(self, grasp):
        with self.lock:
            if not self.frozen:
                self.grasp = np.clip(np.asarray(grasp, float), 0.0, 1.0)
            self._send()
        while True:
            try:
                packet, sender = self.sock.recvfrom(65536)
            except BlockingIOError:
                break
            if sender != self.addr:
                self.foreign_replies += 1
                continue
            try:
                reply = json.loads(packet)
            except (UnicodeDecodeError, json.JSONDecodeError):
                self.bad_replies += 1
                continue
            if not isinstance(reply, dict) or not isinstance(reply.get("hands"), dict):
                self.bad_replies += 1
                continue
            hands = reply["hands"]
            self.supports_freeze = "hold_measured" in reply.get("features", [])
            self.latched_hold = bool(reply.get("hold", False))
            if "left" in hands and "right" in hands:
                q = np.array([hands["left"]["q"], hands["right"]["q"]], float)
                if q.shape == (2, 22) and np.isfinite(q).all():
                    self.q = q
                    self.enabled = bool(hands["left"].get("enabled") and hands["right"].get("enabled"))
                    self.last_reply = time.monotonic()
        return np.clip(self.q @ SHARPA_CLOSE / (SHARPA_CLOSE @ SHARPA_CLOSE), 0.0, 1.0)

    def close(self):
        self.sock.close()


class PolicyClient:
    def __init__(self, endpoint, timeout_ms, model="act"):
        self.timeout_ms = timeout_ms
        self.model = model
        self.cameras = ("head_left", "wrist_left")
        self.ctx = zmq.Context()
        self.sock = self.ctx.socket(zmq.REQ)
        self.sock.setsockopt(zmq.LINGER, 0)
        self.sock.setsockopt(zmq.SNDTIMEO, timeout_ms)
        self.sock.setsockopt(zmq.RCVTIMEO, timeout_ms)
        self.sock.connect(endpoint)
        self.seq = 0

    def ping(self):
        self.sock.send_json({"ping": True})
        reply = self.sock.recv_json()
        if not reply.get("ok"):
            raise RuntimeError(f"Policy server preflight: {reply}")
        if reply.get("model_type", "act") != self.model:
            raise RuntimeError(f"Selected {self.model.upper()}, but inference server reports {reply.get('model_type', 'act').upper()}")
        cameras = tuple(reply.get("cameras", ("head_left", "wrist_left") if self.model == "act" else ()))
        if cameras not in (("head_left", "wrist_left"),
                           ("head_left", "wrist_left", "wrist_right")):
            raise RuntimeError(f"Policy checkpoint cameras are unsupported: {cameras}")
        self.cameras = cameras
        return reply

    def _request(self, state, head_jpeg, wrist_jpeg, right_jpeg=None, reset=False, prime=False):
        self.seq += 1
        if "wrist_right" in self.cameras and right_jpeg is None:
            raise ValueError("Policy requires the right wrist camera")
        try:
            header = json.dumps({"seq": self.seq, "state": state.tolist(),
                                 "reset": reset, "prime": prime}).encode()
            parts = [header, head_jpeg, wrist_jpeg]
            if "wrist_right" in self.cameras:
                parts.append(right_jpeg)
            self.sock.send_multipart(parts)
        except zmq.Again as exc:
            raise RuntimeError(f"Policy request send timed out after {self.timeout_ms} ms") from exc
        try:
            reply = self.sock.recv_json()
        except zmq.Again as exc:
            raise RuntimeError(f"Policy reply timed out after {self.timeout_ms} ms") from exc
        if reply.get("seq") != self.seq or "error" in reply:
            raise RuntimeError(f"Policy reply: {reply}")
        return reply

    def prime(self, state, head_jpeg, wrist_jpeg, right_jpeg=None):
        reply = self._request(state, head_jpeg, wrist_jpeg, right_jpeg, prime=True)
        if not reply.get("priming"):
            raise RuntimeError("GR00T server did not accept the A-pose preflight")

    def action(self, state, head_jpeg, wrist_jpeg, right_jpeg=None, reset=False):
        reply = self._request(state, head_jpeg, wrist_jpeg, right_jpeg, reset=reset)
        action = np.asarray(reply["action"], float)
        if action.shape != (16,) or not np.isfinite(action).all():
            raise RuntimeError("Policy action must be 16 finite numbers")
        return action

    def close(self):
        self.sock.close()
        self.ctx.term()


class StopGate:
    def __init__(self, model="act"):
        self.model = model
        self.arm = None
        self.ik = None
        self.hands = None
        self.lock = threading.RLock()
        self.stopped = threading.Event()
        self.start = threading.Event()
        self.prepare = threading.Event()
        self.exit = threading.Event()
        self.running = False
        self.hold_q = None
        self.ready = threading.Event()
        self.phase = "initializing"
        self.hold_reason = None
        self.record_dir = None

    def status(self):
        with self.lock:
            return {"phase": self.phase, "model": self.model, "hold_reason": self.hold_reason,
                    "record_dir": self.record_dir,
                    "ready": self.ready.is_set(), "running": self.running,
                    "stopped": self.stopped.is_set()}

    def request_start(self):
        with self.lock:
            if self.stopped.is_set() or not self.ready.is_set() or self.phase != "ready":
                return False
            self.start.set()
            return True

    def request_prepare(self):
        with self.lock:
            if self.stopped.is_set() or self.phase != "waiting_prepare":
                return False
            self.prepare.set()
            self.phase = "preparing"
            return True

    def request_park(self):
        with self.lock:
            if not self.stopped.is_set() or self.exit.is_set():
                return False
            self.phase = "parking"
            self.exit.set()
            return True

    def latch(self, reason):
        with self.lock:
            if self.stopped.is_set():
                return
            self.stopped.set()
            self.running = False
            self.phase = "hold"
            self.hold_reason = reason
            if self.hands is not None:
                try:
                    self.hands.freeze()
                except OSError:
                    pass
            if self.arm is not None:
                # Freeze the measured position while the publish thread remains enabled.
                fresh = time.time() - self.arm.get_lowstate_time() < 0.2
                self.hold_q = self.arm.get_current_dual_arm_q() if fresh else self.arm.get_arm_q_cmd()
                try:
                    tau = self.ik.gravity_tau(self.hold_q)
                except Exception:
                    tau = self.arm.tauff_target.copy()
                self.arm.ctrl_dual_arm(self.hold_q, tau)
            print(f"\nHOLD latched ({reason}): arm_sdk remains enabled, hands keep last grasp. Press x to park/release.", flush=True)

    def command(self, q, tau):
        with self.lock:
            if self.stopped.is_set():
                return False
            self.arm.ctrl_dual_arm(q, tau)
            return True


def keyboard(gate):
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setraw(fd)
        while not gate.exit.is_set():
            ready, _, _ = select.select([fd], [], [], 0.1)
            if not ready:
                continue
            key = os.read(fd, 1)
            if not key:
                gate.latch("terminal closed")
                return
            if key in (b" ", b"s", b"\x03"):
                gate.latch("keyboard")
            elif key == b"r":
                gate.request_start()
            elif key == b"p":
                gate.request_prepare()
            elif key == b"x":
                gate.request_park()
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)


def move_to_prepare(gate, target, vmax):
    arm, ik = gate.arm, gate.ik
    a = arm.get_current_dual_arm_q()
    for b in side_waypoints(a, target):
        T = max(0.8, 1.875 * float(np.max(np.abs(b - a))) / vmax)
        t0 = time.monotonic()
        while not gate.stopped.is_set():
            s = min_jerk((time.monotonic() - t0) / T)
            q = a + s * (b - a)
            gate.command(q, ik.gravity_tau(q))
            if s >= 1.0:
                break
            time.sleep(0.02)
        a = b
        if gate.stopped.is_set():
            return


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--server", required=True, help="selected GPU policy server")
    p.add_argument("--model", choices=("act", "gr00t"), default="act")
    p.add_argument("--camera-host", default="192.168.123.163")
    p.add_argument("--hand-host", default="192.168.123.163")
    p.add_argument("--iface", default="eth0")
    p.add_argument("--head-pose", default="35,0", help="pitch,yaw degrees, same as collection")
    p.add_argument("--home-pose", default=None, help="optional 14-joint JSON; default is training A pose")
    p.add_argument("--vmax", type=float, default=0.5, help="prepare pose peak speed, rad/s")
    p.add_argument("--max-action-step", type=float, default=0.04, help="max arm target change per policy frame, rad")
    p.add_argument("--max-tracking-error", type=float, default=0.35, help="stop if measured arm error exceeds this, rad")
    p.add_argument("--max-run-seconds", type=float, default=0.0, help="automatically HOLD after this policy duration; 0 (default) disables the duration limit")
    p.add_argument("--timeout-ms", type=int, default=250)
    p.add_argument("--max-action-age-ms", type=float, default=150.0, help="HOLD if request-to-action delay exceeds this")
    p.add_argument("--web-host", default="127.0.0.1", help="bind locally; access from parklab through an SSH tunnel")
    p.add_argument("--web-port", type=int, default=8091, help="web controls; set 0 to disable")
    p.add_argument("--manual-prepare", action="store_true", help="wait for web Prepare (or keyboard p) before raising arms")
    p.add_argument("--require-recording", action="store_true", help="refuse to take arm control unless the selected server records trials")
    args = p.parse_args()
    if not sys.stdin.isatty() and args.web_port == 0:
        p.error("need an attached terminal or web controls for HOLD")
    if args.vmax <= 0 or args.max_action_step <= 0 or args.timeout_ms <= 0 or args.max_run_seconds < 0 or args.max_action_age_ms <= 0:
        p.error("speed, action step, timeout and action age must be positive; duration must be nonnegative")
    if args.home_pose:
        with open(args.home_pose) as f:
            home = np.asarray(json.load(f)["q"], float)
    else:
        home = DEFAULT_HOME_Q.copy()
    if home.shape != (14,) or not np.isfinite(home).all():
        p.error("home pose must have 14 finite joint angles")
    if np.max(np.abs(home - DEFAULT_HOME_Q)) > 0.05:
        p.error("home pose differs from the A pose used in all 39 training episodes")
    pitch, yaw = map(float, args.head_pose.split(","))

    gate = StopGate(args.model)
    image = ImageClient(host=args.camera_host, request_bgr=True)
    config = image.get_cam_config()
    if not config["head_camera"]["binocular"] or not config["left_wrist_camera"]["enable_zmq"]:
        raise RuntimeError("Policy needs binocular head-left and left wrist camera")
    hands = HandClient(args.hand_host, 47010)
    gate.hands = hands
    policy = PolicyClient(args.server, args.timeout_ms, args.model)
    sdk = None
    released = False
    thread = None
    web = None
    try:
        if args.web_port:
            web = start_web(gate, args.web_host, args.web_port)
        server_info = policy.ping()
        needs_right = "wrist_right" in policy.cameras
        if needs_right and not config["right_wrist_camera"]["enable_zmq"]:
            raise RuntimeError("Policy checkpoint also needs the right wrist camera")
        print(f"{args.model.upper()} server:", server_info["model"], flush=True)
        if args.require_recording and not server_info.get("record_dir"):
            raise RuntimeError("Selected policy server is not recording trials")
        if server_info.get("record_dir"):
            gate.record_dir = server_info["record_dir"]
            print("Policy recording to:", server_info["record_dir"], flush=True)
        for _ in range(20):
            head = image.get_head_frame().bgr
            wrist = image.get_left_wrist_frame().bgr
            right = image.get_right_wrist_frame().bgr if needs_right else wrist
            if head is not None and wrist is not None and right is not None:
                break
            time.sleep(0.05)
        else:
            raise RuntimeError("required policy camera is not streaming")
        ChannelFactoryInitialize(0, networkInterface=args.iface)
        sdk = H2ArmSdk()
        print("H2 standing FSM", sdk.enable(), "arm_sdk enabled", flush=True)
        gate.ik = H2_ArmIK(hand_payload=True)
        gate.arm = H2_ArmController(motion_mode=True, simulation_mode=False, velocity_limit=3.0)
        if sys.stdin.isatty():
            thread = threading.Thread(target=keyboard, args=(gate,), daemon=True)
            thread.start()
        signal.signal(signal.SIGINT, lambda *_: gate.latch("SIGINT"))
        signal.signal(signal.SIGTERM, lambda *_: gate.latch("SIGTERM"))
        signal.signal(signal.SIGHUP, lambda *_: gate.latch("SIGHUP"))
        for _ in range(70):
            hands.tick([0, 0])
            if time.monotonic() - hands.last_reply < 0.5 and hands.enabled:
                break
            time.sleep(0.03)
        if time.monotonic() - hands.last_reply >= 0.5 or not hands.enabled or not hands.supports_freeze or hands.latched_hold:
            raise RuntimeError("Sharpa server unavailable, motors disabled, HOLD protocol missing, or prior HOLD latched")
        gate.phase = "waiting_prepare"
        if not args.manual_prepare:
            gate.request_prepare()
        else:
            print("Holding arms at the side. Press web Prepare or p to raise to A; web/SPACE/s/Ctrl-C = HOLD.", flush=True)
        while not gate.prepare.is_set() and not gate.stopped.is_set():
            hands.tick([0, 0])
            if time.time() - gate.arm.get_lowstate_time() > 0.2:
                gate.latch("arm feedback stale while waiting to prepare")
            elif time.monotonic() - hands.last_reply > 0.5:
                gate.latch("hand feedback stale while waiting to prepare")
            time.sleep(DT)
        if not gate.stopped.is_set():
            gate.arm.set_head_target(np.radians(pitch), np.radians(yaw))
            print("Moving to training A prepare pose; SPACE/s/Ctrl-C or web = HOLD", flush=True)
            move_to_prepare(gate, home, args.vmax)
        if not gate.stopped.is_set():
            if args.model == "gr00t":
                head = image.get_head_frame().bgr
                wrist = image.get_left_wrist_frame().bgr
                right = image.get_right_wrist_frame().bgr if needs_right else None
                if head is None or wrist is None or (needs_right and right is None):
                    raise RuntimeError("GR00T camera stale at A pose")
                measured = gate.arm.get_current_dual_arm_q()
                grasp_q = hands.tick([0, 0])
                state = np.concatenate((measured, grasp_q)).astype(float)
                policy.prime(state, letterbox_jpeg(head[:, :head.shape[1] // 2]),
                             letterbox_jpeg(wrist), letterbox_jpeg(right) if right is not None else None)
                deadline = time.monotonic() + 30
                while not gate.stopped.is_set() and time.monotonic() < deadline:
                    hands.tick([0, 0])
                    if time.time() - gate.arm.get_lowstate_time() > 0.2:
                        raise RuntimeError("arm feedback stale during GR00T priming")
                    info = policy.ping()
                    if info.get("error"):
                        raise RuntimeError(info["error"])
                    if info.get("primed"):
                        break
                    time.sleep(0.1)
                else:
                    if not gate.stopped.is_set():
                        raise RuntimeError("GR00T did not prepare an action chunk within 30 seconds")
        if not gate.stopped.is_set():
            gate.ready.set()
            gate.phase = "ready"
            print(f"READY: arms raised at A pose. Press r or web Start to run {args.model.upper()}; SPACE/s/Ctrl-C or web to HOLD.", flush=True)
        last_q = home.copy()
        reset = True
        run_started = None
        while not gate.exit.is_set():
            tick = time.monotonic()
            try:
                # On hold, keep the last hand command alive. The Thor server also holds on stream loss.
                grasp_q = hands.tick(hands.grasp if gate.stopped.is_set() else ([0, 0] if not gate.running else hands.grasp))
                if gate.stopped.is_set():
                    time.sleep(DT)
                    continue
                if time.time() - gate.arm.get_lowstate_time() > 0.2:
                    raise RuntimeError("arm feedback stale")
                if not gate.start.is_set():
                    time.sleep(DT)
                    continue
                if not gate.running:
                    if time.monotonic() - hands.last_reply > 0.5 or not hands.enabled or hands.latched_hold:
                        raise RuntimeError("Sharpa hand server has no feedback")
                    if np.max(np.abs(gate.arm.get_current_dual_arm_q() - home)) > 0.15:
                        raise RuntimeError("arm not at prepare pose")
                    gate.running = True
                    gate.phase = "running"
                    run_started = time.monotonic()
                    print(f"{args.model.upper()} running; SPACE/s/Ctrl-C = HOLD", flush=True)
                if args.max_run_seconds > 0 and time.monotonic() - run_started > args.max_run_seconds:
                    raise RuntimeError("policy duration limit reached")
                if time.monotonic() - hands.last_reply > 0.5 or not hands.enabled or hands.latched_hold:
                    raise RuntimeError("Sharpa hand feedback stale")
                head = image.get_head_frame().bgr
                wrist = image.get_left_wrist_frame().bgr
                right = image.get_right_wrist_frame().bgr if needs_right else None
                if head is None or wrist is None or (needs_right and right is None):
                    raise RuntimeError("required policy camera stale")
                head_left = head[:, :head.shape[1] // 2]
                measured = gate.arm.get_current_dual_arm_q()
                state = np.concatenate((measured, grasp_q)).astype(float)
                request_at = time.monotonic()
                action = policy.action(state, letterbox_jpeg(head_left), letterbox_jpeg(wrist),
                                       letterbox_jpeg(right) if right is not None else None, reset=reset)
                if (time.monotonic() - request_at) * 1000 > args.max_action_age_ms:
                    raise RuntimeError("policy action arrived too late")
                reset = False
                limits = gate.ik.reduced_robot.model
                if np.any(action[:14] < limits.lowerPositionLimit - 0.05) or np.any(action[:14] > limits.upperPositionLimit + 0.05):
                    raise RuntimeError("policy requested an arm joint outside URDF limits")
                q = measured + np.clip(action[:14] - measured, -args.max_action_step, args.max_action_step)
                if np.max(np.abs(last_q - measured)) > args.max_tracking_error:
                    raise RuntimeError("arm tracking error")
                if not gate.command(q, gate.ik.gravity_tau(q)):
                    continue
                if not gate.stopped.is_set():
                    hands.tick(action[14:])
                    last_q = q
            except (Exception, zmq.ZMQError) as exc:
                gate.latch(str(exc))
            time.sleep(max(0.0, DT - (time.monotonic() - tick)))
        print("Deliberate exit: park arms via side path, then release arm_sdk.", flush=True)
        gate.arm.ctrl_dual_arm_go_home(target=gate.arm.park_q(), release=True)
        sdk.disable()
        released = True
    except Exception as exc:
        if gate.arm is None:
            if sdk is not None and sdk.enabled:
                sdk.disable()
            raise
        gate.latch(f"runtime error: {exc}")
        if thread is None and sys.stdin.isatty():
            thread = threading.Thread(target=keyboard, args=(gate,), daemon=True)
            thread.start()
        last_hand_warning = 0.0
        while not gate.exit.is_set():
            try:
                hands.tick(hands.grasp)
            except Exception as hand_error:
                # Preserve the HOLD loop and arm publisher even if hand telemetry fails.
                if time.monotonic() - last_hand_warning >= 5.0:
                    print(f"Hand feedback unavailable in HOLD: {hand_error}", flush=True)
                    last_hand_warning = time.monotonic()
            time.sleep(DT)
        gate.arm.ctrl_dual_arm_go_home(target=gate.arm.park_q(), release=True)
        sdk.disable()
        released = True
    finally:
        if web is not None:
            web.shutdown()
            web.server_close()
        policy.close()
        hands.close()
        image.close()
        if sdk is not None and sdk.enabled and not released:
            print("Arm SDK remains enabled in HOLD. Keep this process alive; use x after stop to park/release.", flush=True)


if __name__ == "__main__":
    main()
