"""Shared constants and message helpers for the H2 Plus digital twin (stdlib only).

Processes and links (all JSON over UDP unless noted; one message per datagram):

  real_joint_tap.py / fake_real.py --joints--> h2_twin.py   UDP :47010  {"t", "names", "q"}
  mission.py  --cmd-->  h2_twin.py                          UDP :47011  {"cmd": "goto"|"stand"|"mirror"|"status", ...}
  h2_twin.py  --evt-->  mission.py                          UDP :47012  {"evt": "arrived"|"left"|"fell"|"status", ...}
  h2_twin.py  --pose--> Sionna bridge (+ mission)           UDP :47020  {"t", "sim_t", "x", "y", "yaw", "vx", "vy", "wz", ...}
  mission.py  --channel--> Sionna bridge                    UDP :47021  {"channel": "off"|"sionna", "action", "station"}
  robot_agent.py <==TCP :47030 (over the 5G link)==> mission.py   newline-delimited JSON:
      agent -> mission  {"msg": "hello"} / {"msg": "done", "action": k}      ("PRACH": robot side announces itself)
      mission -> agent  {"msg": "go", "action": k, "station": "P1", "channel": "off"}   ("RAR": network answers)

Frame: Isaac world == Sionna scene frame (x, y in m, z up, floor z = 0); see digital_twin/twin_stations_fig.py.
"""
import json
import socket
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
STATIONS_JSON = HERE / "stations.json"

PORT_JOINTS = 47010
PORT_TWIN_CMD = 47011
PORT_MISSION_EVT = 47012
PORT_POSE = 47020
PORT_CHANNEL = 47021
PORT_AGENT = 47030

# Unitree H2 LowState / LowCmd motor slot -> joint name (same as Humanoid_VR_Teleop sim/h2_dds_sim_bridge.py
# and H2_JointIndex in teleop/robot_control/robot_arm.py). 35 slots, 31 used.
MOTORS = [
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint",
    "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint", "right_knee_joint",
    "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint",
    "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint",
    "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
    "head_pitch_joint", "head_yaw_joint",
]
ARM_JOINTS = MOTORS[15:29]
HEAD_JOINTS = MOTORS[29:31]
# Joints the twin copies from the real robot at a station. The locomotion policy owns the legs and
# waist roll/pitch; waist yaw was held still in training, so it is mirrored only with --mirror_waist_yaw.
MIRROR_JOINTS = ARM_JOINTS + HEAD_JOINTS


def load_stations(path=STATIONS_JSON):
    return json.loads(Path(path).read_text())


def addr(s, default_host="127.0.0.1"):
    """'host:port' or 'port' -> (host, port)"""
    s = str(s)
    if ":" in s:
        h, p = s.rsplit(":", 1)
        return h or default_host, int(p)
    return default_host, int(s)


class Udp:
    """Non-blocking JSON-over-UDP endpoint."""

    def __init__(self, bind_port=None, bind_host="0.0.0.0"):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        if bind_port is not None:
            self.sock.bind((bind_host, bind_port))
        self.sock.setblocking(False)

    def send(self, msg, to):
        try:
            self.sock.sendto(json.dumps(msg).encode(), to)
        except OSError:
            pass  # receiver not up yet; datagrams are fire-and-forget

    def recv_all(self):
        """All pending messages as [(msg, sender_addr)]."""
        out = []
        while True:
            try:
                data, a = self.sock.recvfrom(65536)
            except (BlockingIOError, InterruptedError):
                return out
            try:
                out.append((json.loads(data), a))
            except ValueError:
                pass


def now():
    return time.time()
