"""Local H2 operator dashboard for ACT/GR00T evaluation and raw data collection.

The dashboard binds to loopback and talks to PC2 and Thor over SSH. Physical
conditions are explicitly acknowledged by the on-site operator; software
status is never used as evidence that a robot is suspended or grounded.
"""

import argparse
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import hmac
import hashlib
import json
import math
import os
from pathlib import Path
import re
import secrets
import shlex
import socket
import subprocess
import threading
import time
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, urlsplit
from urllib.request import Request, urlopen
from pico_headset import connect_usb_vr, connect_wifi_vr, enable_wifi_adb, headset_status


HERE = Path(__file__).resolve().parent
MODEL = HERE / "runs/coffee_box_act_all127_3cam_20261204/final_model"
RECORD_DIR = MODEL.parent / "live_trials"
MODEL_PORTS = {"act": 47020, "gr00t": 47021}
SELECTED_MODEL_FILE = Path.home() / ".config/h2_act/selected_model"
GR00T_HOST = os.environ.get("H2_GR00T_HOST", "parclab@100.68.14.12")
GR00T_MODEL = os.environ.get(
    "H2_GR00T_MODEL",
    "/data/h2_gr00t/runs/coffee_box_gr00t_n17_all127_3cam_20261204/checkpoint-2000")
GR00T_PROMPT = os.environ.get("H2_GR00T_PROMPT", "Place the coffee bottle into the box.")
GR00T_REPO = "/data/h2_gr00t/gr00t_prep/vendor/Isaac-GR00T"
GR00T_SCRIPT = "/data/h2_gr00t/serve_gr00t_policy.py"
GR00T_RECORD_DIR = str(Path(GR00T_MODEL).parent / "live_trials")
GR00T_NVRTC = "/usr/local/cuda-12.9/targets/sbsa-linux/lib/libnvrtc.so.12.9.86"
TEMPERATURE_LOG_DIR = HERE / "runs/h2_temperature_logs"
TEMPERATURE_INTERVAL_S = 10
TOKEN_FILE = Path.home() / ".config/h2_act/dashboard_token"
HAND_RESET_MARKER = Path.home() / ".config/h2_act/hand_reset_required"
PC2 = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=4", "-J",
       "unitree@10.1.100.213", "unitree@192.168.123.162"]
THOR = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=4", "unitree@10.1.100.213"]
RUNNER_BASE = "http://127.0.0.1:8091"
CORRECTION_PROCESS = "^python -u h2_real/run_correction_policy.py"
COLLECTOR_MARKER = "/tmp/h2_collect_dashboard_release"
COLLECTOR_PROCESS = "^python -u teleop_hand_and_arm.py .*--collect"
FSM_READ = """from unitree_sdk2py.core.channel import ChannelFactoryInitialize
from unitree_sdk2py.h2.loco.h2_loco_client import LocoClient
ChannelFactoryInitialize(0, networkInterface='eth0')
c=LocoClient(); c.SetTimeout(5); c.Init()
ret,fsm=c.GetFsmId(); print(f'FSM:{ret}:{fsm}',flush=True)
"""
TEMPERATURE_READ = """import json,time
from unitree_sdk2py.core.channel import ChannelFactoryInitialize,ChannelSubscriber
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_
ChannelFactoryInitialize(0,networkInterface='eth0')
latest=[None]
sub=ChannelSubscriber('rt/lowstate',LowState_)
sub.Init(lambda message:latest.__setitem__(0,message),10)
deadline=time.monotonic()+3
while latest[0] is None and time.monotonic()<deadline:
 time.sleep(.05)
if latest[0] is None:raise RuntimeError('No fresh H2 lowstate received')
motors=[]
for index,motor in enumerate(latest[0].motor_state):
 motors.append({'id':index,'case_c':int(motor.temperature[0]),
                'winding_c':int(motor.temperature[1]),
                'voltage_v':round(float(motor.vol),2),
                'motorstate':int(motor.motorstate)})
print(json.dumps({'pc2_at':time.time(),'motors':motors}),flush=True)
"""


def remote(base, command, timeout=12):
    return subprocess.run(base + [command], text=True, capture_output=True, timeout=timeout)


def pc2_python(code, timeout=12):
    script = ("source ~/anaconda3/etc/profile.d/conda.sh && conda activate h2tele && "
              "cd ~/h2_teleop/xr_teleoperate/teleop && python - <<'PY'\n" + code + "\nPY")
    return remote(PC2, "bash -lc " + shlex.quote(script), timeout)


def port_open(port, host="127.0.0.1"):
    try:
        with socket.create_connection((host, port), timeout=0.25):
            return True
    except OSError:
        return False


def policy_ping(port, expected):
    """A TCP listener is not enough: require a matching policy protocol reply."""
    if not port_open(port):
        return None
    try:
        result = subprocess.run([str(HERE / ".venv/bin/python"), str(HERE / "policy_probe.py"),
                                 "--port", str(port)], capture_output=True, text=True, timeout=2)
        if result.returncode:
            return None
        info = json.loads(result.stdout)
        if not info.get("ok") or info.get("model_type", "act") != expected or not info.get("record_dir"):
            return None
        if expected == "act" and (info.get("model") != str(MODEL) or
                                  tuple(info.get("cameras", ())) !=
                                  ("head_left", "wrist_left", "wrist_right")):
            return None
        if expected == "gr00t" and (info.get("error") or info.get("model") != GR00T_MODEL or
                                    info.get("prompt") != GR00T_PROMPT or
                                    tuple(info.get("cameras", ())) !=
                                    ("head_left", "wrist_left", "wrist_right")):
            return None
        return info
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return None


def pc2_usb():
    """Find the known recording drive through PC2's USB bus, not local disks."""
    result = remote(PC2, "lsblk -J -o NAME,PATH,FSTYPE,LABEL,SIZE,MOUNTPOINTS,TRAN", timeout=6)
    if result.returncode != 0:
        raise RuntimeError("Cannot read PC2 USB devices")
    matches = []
    for disk in json.loads(result.stdout).get("blockdevices", []):
        if disk.get("tran") != "usb":
            continue
        for partition in disk.get("children", []):
            if partition.get("label") == "thinkplus" and partition.get("fstype") == "exfat":
                matches.append(partition)
    if len(matches) > 1:
        raise RuntimeError("More than one matching USB partition is connected to PC2")
    if not matches:
        return None
    partition = matches[0]
    mountpoints = [p for p in partition.get("mountpoints", []) if p]
    return {"device": partition["path"], "label": partition["label"],
            "filesystem": partition["fstype"], "size": partition.get("size"),
            "mountpoint": mountpoints[0] if mountpoints else None}


def pc2_collect_disk(mountpoint):
    """Check the exact PC2 mount used by the collector before launching it."""
    code = ("import json,os,shutil,sys\n"
            "p=sys.argv[1]\n"
            "v=shutil.disk_usage(p)\n"
            "print(json.dumps({'free_gb':round(v.free/1e9,1),"
            "'writable':os.access(p,os.W_OK),'on_root':os.stat(p).st_dev==os.stat('/').st_dev}))")
    out = remote(PC2, "python3 -c " + shlex.quote(code) + " " + shlex.quote(mountpoint), timeout=6)
    if out.returncode != 0:
        raise RuntimeError("Cannot check collection disk on PC2")
    return json.loads(out.stdout)


def local_recording_drive():
    """Locate the same labeled SSD when the operator plugged it into parklab."""
    out = subprocess.run(["lsblk", "-J", "-o", "NAME,PATH,FSTYPE,LABEL,MOUNTPOINTS,TRAN"],
                         text=True, capture_output=True, timeout=3)
    if out.returncode:
        return None
    for disk in json.loads(out.stdout).get("blockdevices", []):
        if disk.get("tran") != "usb":
            continue
        for part in disk.get("children", []):
            if part.get("label") == "thinkplus" and part.get("fstype") == "exfat":
                mounts = [p for p in part.get("mountpoints", []) if p]
                if mounts:
                    mount = Path(mounts[0])
                    usage = os.statvfs(mount)
                    return {"mountpoint": str(mount), "device": part.get("path"),
                            "free_gb": round(usage.f_bavail * usage.f_frsize / 1e9, 1),
                            "writable": os.access(mount, os.W_OK)}
    return None


def get_or_create_token():
    TOKEN_FILE.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    try:
        fd = os.open(TOKEN_FILE, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        return TOKEN_FILE.read_text().strip()
    token = secrets.token_urlsafe(32)
    with os.fdopen(fd, "w") as out:
        out.write(token + "\n")
    return token


class Dashboard:
    def __init__(self, grounded=False):
        self.lock = threading.RLock()
        self.probe_lock = threading.Lock()
        self.cached = None
        self.cached_at = 0.0
        self.busy = None
        self.last_action = None
        self.lift_confirmed = False
        self.ground_confirmed = grounded
        self.runner_token = None
        self.hand_reset_required = HAND_RESET_MARKER.exists()
        self.recovery_cancel = threading.Event()
        self.temperature_latest = None
        self.temperature_error = "Waiting for first H2 temperature sample"
        self.temperature_attempt_at = None
        try:
            selected = SELECTED_MODEL_FILE.read_text().strip()
        except OSError:
            selected = "act"
        self.selected_model = selected if selected in MODEL_PORTS else "act"

    def temperature_log_path(self):
        return TEMPERATURE_LOG_DIR / (datetime.now().strftime("%Y-%m-%d") + ".jsonl")

    def temperature_status(self):
        with self.lock:
            return {"latest": self.temperature_latest,
                    "error": self.temperature_error,
                    "attempt_at": self.temperature_attempt_at,
                    "interval_s": TEMPERATURE_INTERVAL_S,
                    "log_path": str(self.temperature_log_path())}

    def temperature_loop(self):
        """Subscribe to H2 state on PC2; never publish commands or change FSM."""
        while True:
            started = time.monotonic()
            attempted_at = time.time()
            try:
                result = pc2_python(TEMPERATURE_READ, timeout=10)
                if result.returncode != 0:
                    raise RuntimeError((result.stderr or result.stdout).strip()[-250:] or "PC2 temperature probe failed")
                sample = json.loads(result.stdout.strip().splitlines()[-1])
                if not sample.get("motors"):
                    raise RuntimeError("H2 lowstate contains no motors")
                sample["at"] = time.time()
                record = sample
                error = None
            except (OSError, ValueError, IndexError, RuntimeError, subprocess.TimeoutExpired) as exc:
                error = str(exc)
                record = {"at": time.time(), "error": error}
            try:
                path = self.temperature_log_path()
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("a", encoding="utf-8") as out:
                    out.write(json.dumps(record, separators=(",", ":")) + "\n")
                    out.flush()
            except OSError as exc:
                error = f"Temperature log write failed: {exc}"
            with self.lock:
                self.temperature_attempt_at = attempted_at
                self.temperature_error = error
                if "motors" in record:
                    self.temperature_latest = record
            time.sleep(max(1, TEMPERATURE_INTERVAL_S - (time.monotonic() - started)))

    def require_hand_reset(self):
        with self.lock:
            if not self.hand_reset_required:
                HAND_RESET_MARKER.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                HAND_RESET_MARKER.touch(mode=0o600)
                self.hand_reset_required = True

    def invalidate(self):
        with self.lock:
            self.cached_at = 0.0

    def _runner_token(self):
        if self.runner_token:
            return self.runner_token
        result = remote(PC2, "cat ~/.config/h2_act/web_token", timeout=6)
        if result.returncode == 0 and result.stdout.strip():
            self.runner_token = result.stdout.strip()
        return self.runner_token

    def runner_request(self, path, method="GET"):
        token = self._runner_token()
        if not token:
            raise RuntimeError("PC2 control token unavailable")
        req = Request(RUNNER_BASE + path, method=method,
                      headers={"X-Act-Token": token, "Cache-Control": "no-store"})
        try:
            with urlopen(req, timeout=2) as response:
                return json.load(response)
        except HTTPError as exc:
            try:
                detail = json.load(exc).get("error", str(exc))
            except Exception:
                detail = str(exc)
            raise RuntimeError(detail) from exc
        except (URLError, TimeoutError, OSError) as exc:
            raise RuntimeError("PC2 control page is unreachable") from exc

    def correction_request(self, path, method="GET"):
        """Reach the correction runner on PC2 loopback without exposing its token."""
        code = ("import json,pathlib,sys,urllib.error,urllib.request\n"
                "token=pathlib.Path.home().joinpath('.config/h2_act/web_token').read_text().strip()\n"
                "req=urllib.request.Request('http://127.0.0.1:8093'+sys.argv[1],"
                "method=sys.argv[2],headers={'X-Act-Token':token})\n"
                "try:\n"
                " r=urllib.request.urlopen(req,timeout=2); print(r.read().decode())\n"
                "except urllib.error.HTTPError as e:\n"
                " print(e.read().decode()); sys.exit(2)\n")
        out = remote(PC2, "python3 -c " + shlex.quote(code) + " " + shlex.join([path, method]), timeout=7)
        if out.returncode:
            try:
                detail = json.loads(out.stdout).get("error")
            except ValueError:
                detail = None
            raise RuntimeError(detail or "PC2 correction control unavailable: " + (out.stderr or out.stdout).strip()[-200:])
        return json.loads(out.stdout)

    def collector_request(self, cmd=None):
        """Use PC2 loopback so the collector token never reaches the browser."""
        code = ("import json,pathlib,sys,urllib.parse,urllib.request\n"
                "token=pathlib.Path.home().joinpath('.config/h2_collect/token').read_text().strip()\n"
                "url='http://127.0.0.1:8090/api/'+('cmd' if len(sys.argv)>1 else 'state')+'?'+"
                "urllib.parse.urlencode({'t':token})\n"
                "body=json.dumps({'cmd':sys.argv[1]}).encode() if len(sys.argv)>1 else None\n"
                "r=urllib.request.urlopen(urllib.request.Request(url,data=body,"
                "headers={'Content-Type':'application/json'}),timeout=2)\n"
                "print(r.read().decode())")
        command = "python3 -c " + shlex.quote(code)
        if cmd:
            command += " " + shlex.quote(cmd)
        out = remote(PC2, command, timeout=6)
        if out.returncode != 0:
            raise RuntimeError("PC2 collection control is unavailable: " + (out.stderr or out.stdout).strip()[-200:])
        value = json.loads(out.stdout)
        if value.get("ok") is False:
            raise RuntimeError(value.get("error", "Collection command rejected"))
        return value

    def collector_ipc(self, command):
        code = ("import json,uuid,zmq\n"
                "c=zmq.Context();s=c.socket(zmq.REQ);s.setsockopt(zmq.LINGER,0)\n"
                "s.connect('ipc://@xr_teleoperate_data.ipc')\n"
                f"s.send_json({{'reqid':str(uuid.uuid4()),'cmd':{command!r}}})\n"
                "assert s.poll(2500), 'Collector IPC did not respond'\n"
                "r=s.recv_json();print(json.dumps(r));s.close();c.term()")
        out = pc2_python(code, timeout=8)
        if out.returncode != 0:
            raise RuntimeError("Collector IPC failed: " + (out.stderr or out.stdout).strip()[-300:])
        reply = json.loads(out.stdout.strip().splitlines()[-1])
        if reply.get("status") != "ok":
            raise RuntimeError(reply.get("msg", "Collector command rejected"))

    def collector_heartbeat(self):
        """Read the PC2 start gate; a new session says home_move before CMD_START."""
        code = ("import json,zmq\n"
                "c=zmq.Context();s=c.socket(zmq.SUB);s.setsockopt(zmq.SUBSCRIBE,b'')\n"
                "s.connect('ipc://@xr_teleoperate_hb.ipc')\n"
                "print(json.dumps(s.recv_json()) if s.poll(1200) else '{}')\n"
                "s.close();c.term()")
        out = pc2_python(code, timeout=4)
        if out.returncode != 0:
            return {}
        try:
            return json.loads(out.stdout.strip().splitlines()[-1])
        except (ValueError, IndexError):
            return {}

    def _collector_probe(self):
        probe = remote(PC2, "pgrep -f " + shlex.quote(COLLECTOR_PROCESS) +
                       " >/dev/null; p=$?; test -f " + shlex.quote(COLLECTOR_MARKER + ".parked") +
                       "; k=$?; test -f " + shlex.quote(COLLECTOR_MARKER + ".fault") +
                       "; f=$?; echo COLLECT:$p:$k:$f", timeout=6)
        if probe.returncode != 0 or "COLLECT:0:" not in probe.stdout:
            return None
        parked = "COLLECT:0:0:" in probe.stdout
        fault = "COLLECT:0:1:0" in probe.stdout
        collector = {"phase": "fault" if fault else "parked" if parked else "starting", "session": None}
        if not parked and not fault:
            try:
                collector["session"] = self.collector_request().get("status")
                collector["phase"] = collector["session"].get("state", "starting")
                if collector["phase"] == "home_move":
                    heartbeat = self.collector_heartbeat()
                    collector["heartbeat"] = heartbeat
                    if heartbeat.get("START") is False and heartbeat.get("STOP") is False:
                        collector["phase"] = "starting"
            except (RuntimeError, ValueError, OSError, subprocess.TimeoutExpired):
                pass
        code = ("import glob,json,os,subprocess\n"
                f"p=subprocess.check_output(['pgrep','-f',{COLLECTOR_PROCESS!r}],text=True).splitlines()[0]\n"
                "a=open('/proc/'+p+'/cmdline','rb').read().decode().split('\\0')\n"
                "v=lambda k:a[a.index(k)+1] if k in a else ''\n"
                "d=os.path.join(v('--task-dir'),v('--task-name'))\n"
                "counts={'success':0,'fail':0,'pending':0}\n"
                "for ep in glob.glob(os.path.join(d,'episode_*')):\n"
                " if not os.path.isdir(ep):continue\n"
                " m=os.path.join(ep,'meta.json')\n"
                " if not os.path.isfile(m):counts['pending']+=1;continue\n"
                " try:\n"
                "  label=json.load(open(m)).get('label')\n"
                "  if label in counts:counts[label]+=1\n"
                " except (OSError,ValueError):counts['pending']+=1\n"
                "print(json.dumps({'path':d,**counts}))")
        files = remote(PC2, "python3 -c " + shlex.quote(code), timeout=6)
        if files.returncode == 0:
            try:
                collector["files"] = json.loads(files.stdout)
            except ValueError:
                pass
        return collector

    def _probe(self):
        with self.lock:
            selected_model = self.selected_model
        port = MODEL_PORTS[selected_model]
        server_info = policy_ping(port, selected_model)
        result = {"pc2": False, "thor": False, "fsm": None, "thor_initialized": False,
                  "camera": False, "hands": False, "inference": bool(server_info),
                  "selected_model": selected_model, "inference_info": server_info,
                  "act_checkpoint": str(MODEL),
                  "gr00t_checkpoint": GR00T_MODEL, "gr00t_prompt": GR00T_PROMPT,
                  "tunnel": False, "runner": None, "correction": None,
                  "record_dir": server_info.get("record_dir") if server_info else None,
                  "usb_present": False, "usb_mounted": False, "usb_device": None,
                  "usb_label": None, "usb_filesystem": None, "usb_size": None,
                  "usb_mountpoint": None, "usb_error": None,
                  "collect_disk": None, "collector": None, "pico_tunnel": port_open(8012),
                  "local_usb": None, "pico_headset": None, "pico_service": False}
        try:
            result["local_usb"] = local_recording_drive()
        except (OSError, ValueError, subprocess.TimeoutExpired):
            pass
        result["pico_headset"] = headset_status()
        pc2_online = remote(PC2, "true", timeout=6)
        result["pc2"] = pc2_online.returncode == 0
        if result["pc2"]:
            try:
                usb = pc2_usb()
                if usb:
                    result.update({"usb_present": True,
                                   "usb_mounted": bool(usb["mountpoint"]),
                                   "usb_device": usb["device"],
                                   "usb_label": usb["label"],
                                   "usb_filesystem": usb["filesystem"],
                                   "usb_size": usb["size"],
                                   "usb_mountpoint": usb["mountpoint"]})
                    if usb["mountpoint"]:
                        result["collect_disk"] = pc2_collect_disk(usb["mountpoint"])
            except (RuntimeError, ValueError, KeyError, subprocess.TimeoutExpired) as exc:
                result["usb_error"] = str(exc)
            result["collector"] = self._collector_probe()
            correction_process = remote(PC2, "pgrep -f " + shlex.quote(CORRECTION_PROCESS), timeout=6)
            if correction_process.returncode == 0:
                try:
                    result["correction"] = self.correction_request("/api/status")
                except RuntimeError as exc:
                    result["correction"] = {"phase": "starting", "error": str(exc)}
            service = remote(PC2, "python3 -c 'import socket; s=socket.socket(); s.settimeout(.3); print(int(s.connect_ex((\"127.0.0.1\",8012))==0))'", timeout=6)
            result["pico_service"] = service.returncode == 0 and service.stdout.strip() == "1"
        fsm = pc2_python(FSM_READ, timeout=8) if result["pc2"] else None
        if fsm is not None and fsm.returncode == 0:
            for line in fsm.stdout.splitlines():
                if line.startswith("FSM:"):
                    _, ret, mode = line.split(":", 2)
                    if ret == "0":
                        result["fsm"] = int(mode)
        thor_cmd = ("test -e /dev/video0 && test -e /dev/video1 && test -e /dev/video2 && "
                    "test -e /dev/video3 && ip -4 addr show | grep -q '192.168.123.240' && "
                    "ip -4 addr show | grep -q '192.168.124.240'; echo INIT:$?; "
                    "pgrep -f '^venv/bin/python -u thor_head_cam_server.py --wrist$' >/dev/null; echo CAM:$?; "
                    "pgrep -f '^python3 /home/unitree/h2_teleop/thor_sharpa_hand_server.py --tactile$' >/dev/null "
                    "&& grep -q 'ready on udp' /tmp/h2_act_hands_web.log; echo HAND:$?")
        thor = remote(THOR, thor_cmd, timeout=6)
        if thor.returncode == 0:
            result["thor"] = True
            flags = dict(line.split(":", 1) for line in thor.stdout.splitlines() if ":" in line)
            result["thor_initialized"] = flags.get("INIT") == "0"
            result["camera"] = flags.get("CAM") == "0"
            result["hands"] = flags.get("HAND") == "0"
        if result["pc2"]:
            tunnel = remote(PC2, "python3 -c 'import socket; s=socket.socket(); s.settimeout(.3); print(int(s.connect_ex((\"127.0.0.1\"," + str(port) + "))==0))'", timeout=6)
            result["tunnel"] = tunnel.returncode == 0 and tunnel.stdout.strip() == "1"
        if port_open(8091):
            try:
                result["runner"] = self.runner_request("/api/status")
            except RuntimeError:
                pass
        if result["runner"] and result["runner"].get("phase") == "hold":
            self.require_hand_reset()
        if result["correction"] and result["correction"].get("phase") == "hold":
            self.require_hand_reset()
        if result["fsm"] == 0:
            with self.lock:
                self.lift_confirmed = False
                self.ground_confirmed = False
        with self.lock:
            result.update({"lift_confirmed": self.lift_confirmed,
                           "ground_confirmed": self.ground_confirmed,
                           "hand_reset_required": self.hand_reset_required,
                           "busy": self.busy, "last_action": self.last_action})
        result["checked_at"] = time.time()
        return result

    def status(self, fresh=False):
        with self.lock:
            if not fresh and self.cached and time.monotonic() - self.cached_at < 2.5:
                return self.cached
        with self.probe_lock:
            with self.lock:
                if not fresh and self.cached and time.monotonic() - self.cached_at < 2.5:
                    return self.cached
            try:
                result = self._probe()
            except (OSError, subprocess.TimeoutExpired, ValueError) as exc:
                result = {"error": str(exc), "checked_at": time.time()}
            with self.lock:
                self.cached = result
                self.cached_at = time.monotonic()
            return result

    @staticmethod
    def require_checks(checks, names):
        if not all(checks.get(name) is True for name in names):
            raise RuntimeError("Confirm every physical safety item shown for this step")

    def transition_fsm(self, expected, target, pause):
        code = FSM_READ + (f"\nif ret != 0 or fsm != {expected}: raise RuntimeError('Expected FSM {expected}')\n"
                           f"ret=c.SetFsmId({target}); print(f'SET:{{ret}}',flush=True)\n"
                           f"if ret != 0: raise RuntimeError('SetFsmId failed')\n"
                           f"import time; time.sleep({pause})\n"
                           f"ret,fsm=c.GetFsmId(); print(f'AFTER:{{ret}}:{{fsm}}',flush=True)\n"
                           f"if ret != 0 or fsm != {target}: raise RuntimeError('FSM verification failed')")
        result = pc2_python(code, timeout=14)
        if result.returncode != 0 or f"AFTER:0:{target}" not in result.stdout:
            raise RuntimeError((result.stderr or result.stdout).strip()[-500:] or "FSM transition failed")
        return f"FSM {expected} → {target} verified"

    def _start_thor(self, kind):
        if kind == "camera":
            process = "^venv/bin/python -u thor_head_cam_server.py --wrist$"
            cmd = ("cd ~/h2_teleop && setsid -f venv/bin/python -u thor_head_cam_server.py --wrist "
                   "> /tmp/h2_act_cam_web.log 2>&1 < /dev/null")
        else:
            process = "^python3 /home/unitree/h2_teleop/thor_sharpa_hand_server.py --tactile$"
            cmd = ("cd ~/sharpa-hands/scripts && setsid -f bash sharpa-python.sh "
                   "~/h2_teleop/thor_sharpa_hand_server.py --tactile "
                   "> /tmp/h2_act_hands_web.log 2>&1 < /dev/null")
        existing = remote(THOR, "pgrep -f " + shlex.quote(process), timeout=6)
        if existing.returncode == 0:
            return f"{kind.capitalize()} service is already starting; check its status"
        result = remote(THOR, cmd, timeout=8)
        if result.returncode != 0:
            raise RuntimeError((result.stderr or result.stdout).strip()[-500:])
        return f"{kind.capitalize()} service launch requested"

    def _start_inference(self):
        model = self.selected_model
        port = MODEL_PORTS[model]
        if policy_ping(port, model):
            return model.upper() + " inference is ready and recording"
        if model == "gr00t":
            python = GR00T_REPO + "/.venv/bin/python"
            for required in (GR00T_MODEL + "/config.json", GR00T_SCRIPT, python, GR00T_NVRTC):
                check = remote(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", GR00T_HOST],
                               "test -f " + shlex.quote(required), timeout=8)
                if check.returncode:
                    raise RuntimeError(f"GB300 is unavailable or missing {required}")
            command = ["env", "CUDA_VISIBLE_DEVICES=1", "LD_PRELOAD=" + GR00T_NVRTC,
                       "HF_HUB_OFFLINE=1", python, "-u", GR00T_SCRIPT,
                       "--gr00t-repo", GR00T_REPO, "--model", GR00T_MODEL,
                       "--device", "cuda:0", "--bind", "tcp://127.0.0.1:47021",
                       "--prompt", GR00T_PROMPT, "--record-dir", GR00T_RECORD_DIR]
            pattern = "^" + re.escape(python + " -u " + GR00T_SCRIPT)
            launch = ("pgrep -f " + shlex.quote(pattern) + " >/dev/null || "
                      "setsid -f " + shlex.join(command) +
                      " > /tmp/h2_gr00t_inference_dashboard.log 2>&1 < /dev/null")
            result = remote(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", GR00T_HOST],
                            launch, timeout=10)
            if result.returncode:
                raise RuntimeError("GB300 GR00T launch failed: " + (result.stderr or result.stdout).strip()[-400:])
            if not port_open(port):
                log = open("/tmp/h2_gr00t_tunnel_dashboard.log", "ab", buffering=0)
                subprocess.Popen(["ssh", "-N", "-L", "127.0.0.1:47021:127.0.0.1:47021",
                                  "-o", "BatchMode=yes", "-o", "ExitOnForwardFailure=yes",
                                  "-o", "ServerAliveInterval=3", "-o", "ServerAliveCountMax=3",
                                  GR00T_HOST], stdin=subprocess.DEVNULL, stdout=log,
                                 stderr=subprocess.STDOUT, start_new_session=True)
                log.close()
            return "Loading the selected GB300 GR00T checkpoint and connecting its tunnel; wait for the checkpoint and prompt to appear"
        if port_open(47020):
            raise RuntimeError("ACT port 47020 is occupied by a different or unresponsive server; stop it before loading the latest checkpoint")
        existing = subprocess.run(["pgrep", "-f", "serve_act_policy.py.*--bind tcp://127.0.0.1:47020"],
                                  text=True, capture_output=True, timeout=2)
        if existing.returncode == 0:
            return "Inference server is already loading; check its status"
        if not (MODEL / "model.safetensors").is_file():
            raise RuntimeError("ACT checkpoint missing. Run ./fetch_act.py in the project root, then try again.")
        log = open("/tmp/h2_act_inference_dashboard.log", "ab", buffering=0)
        subprocess.Popen([str(HERE / ".venv/bin/python"), "-u", "serve_act_policy.py",
                          "--model", str(MODEL), "--bind", "tcp://127.0.0.1:47020",
                          "--record-dir", str(RECORD_DIR)],
                         cwd=HERE, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                         start_new_session=True)
        log.close()
        return "Inference server is loading; watch its status above"

    def _reset_hands(self):
        runner = remote(PC2, "pgrep -f '^python -u h2_real/run_act_policy.py'", timeout=6)
        if runner.returncode == 0:
            raise RuntimeError("Park and exit the PC2 runner before resetting hands")
        correction = remote(PC2, "pgrep -f " + shlex.quote(CORRECTION_PROCESS), timeout=6)
        if correction.returncode == 0:
            raise RuntimeError("Park and exit Model Correction before resetting hands")
        collector = remote(PC2, "pgrep -f '^python -u teleop_hand_and_arm.py .*--collect'", timeout=6)
        if collector.returncode == 0:
            raise RuntimeError("Park and release the data collector before resetting hands")
        command = ("pid=$(pgrep -f '^python3 /home/unitree/h2_teleop/thor_sharpa_hand_server.py --tactile$' | head -n 1); "
                   "test -n \"$pid\" || exit 0; kill -TERM \"$pid\"; "
                   "for i in $(seq 1 30); do kill -0 \"$pid\" 2>/dev/null || exit 0; sleep 1; done; "
                   "exit 3")
        result = remote(THOR, command, timeout=38)
        if result.returncode != 0:
            raise RuntimeError("Hand service did not stop cleanly; check Thor and physical controls")
        self._start_thor("hands")
        # The new server checks both hands are disabled before it announces ready.
        # That is stronger than searching a reused log for shutdown messages.
        deadline = time.monotonic() + 25
        while time.monotonic() < deadline:
            ready = remote(THOR,
                           "pgrep -f '^python3 /home/unitree/h2_teleop/thor_sharpa_hand_server.py --tactile$' "
                           ">/dev/null && grep -q 'ready on udp' /tmp/h2_act_hands_web.log",
                           timeout=6)
            if ready.returncode == 0:
                break
            time.sleep(1)
        else:
            raise RuntimeError("Hand service did not restart with both motors disabled; check Thor log")
        HAND_RESET_MARKER.unlink(missing_ok=True)
        self.hand_reset_required = False
        return "Hand service restarted; both motors passed the disabled-state startup check"

    def _start_tunnels(self):
        model = self.selected_model
        port = MODEL_PORTS[model]
        if not policy_ping(port, model):
            raise RuntimeError(model.upper() + " inference is not responding with a matching recorded policy")
        paths = []
        if not port_open(8091):
            paths.append(["-L", "127.0.0.1:8091:127.0.0.1:8091"])
        # A local listener alone does not prove that the reverse tunnel exists.
        reverse = remote(PC2, "python3 -c 'import socket; s=socket.socket(); s.settimeout(.3); print(int(s.connect_ex((\"127.0.0.1\"," + str(port) + "))==0))'", timeout=6)
        if reverse.returncode != 0 or reverse.stdout.strip() != "1":
            paths.append(["-R", f"{port}:127.0.0.1:{port}"])
        for path in paths:
            log = open("/tmp/h2_act_tunnel_dashboard.log", "ab", buffering=0)
            subprocess.Popen(["ssh", "-N", "-o", "BatchMode=yes", "-o", "ExitOnForwardFailure=yes",
                              "-o", "ServerAliveInterval=3", "-o", "ServerAliveCountMax=3",
                              "-J", "unitree@10.1.100.213"] + path + ["unitree@192.168.123.162"],
                             stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                             start_new_session=True)
            log.close()
        return "Tunnel connections requested" if paths else "Tunnel connections are already present"

    def _start_runner(self):
        if not self.ground_confirmed:
            raise RuntimeError("Confirm that both feet are firmly on the floor first")
        state = self.status(fresh=True)
        if state.get("collector") or state.get("correction"):
            raise RuntimeError("Park and release the data collector before connecting the ACT runner")
        if self.hand_reset_required:
            raise RuntimeError("Park the HOLD runner and reset the hand service before reconnecting")
        if state.get("runner"):
            return "PC2 runner is already active"
        model = self.selected_model
        port = MODEL_PORTS[model]
        existing = remote(PC2, "pgrep -f '^python -u h2_real/run_act_policy.py'", timeout=6)
        if existing.returncode == 0:
            return "PC2 runner is already starting; check its status"
        missing = [name for name in ("camera", "hands", "inference", "tunnel") if not state.get(name)]
        if state.get("fsm") != 4 or missing:
            raise RuntimeError("Need FSM 4 and active " + ", ".join(missing or ["services"]))
        cmd = ("source ~/anaconda3/etc/profile.d/conda.sh && conda activate h2tele && "
               "cd ~/h2_teleop/xr_teleoperate/teleop && "
               f"setsid -f python -u h2_real/run_act_policy.py --model {model} --server tcp://127.0.0.1:{port} "
               "--manual-prepare --require-recording --max-run-seconds 0 "
               "> /tmp/h2_act_web_runner_dashboard.log 2>&1 < /dev/null")
        result = remote(PC2, "bash -lc " + shlex.quote(cmd), timeout=12)
        if result.returncode != 0:
            raise RuntimeError((result.stderr or result.stdout).strip()[-500:])
        return "Runner is starting with arms at the sides; wait for 'Ready to prepare'"

    def _create_correction_dataset(self, state, settings):
        if state.get("runner") or state.get("collector") or state.get("correction"):
            raise RuntimeError("Park the active arm controller before creating a correction dataset")
        if not state.get("usb_mounted") or not (state.get("collect_disk") or {}).get("writable"):
            raise RuntimeError("Mount the thinkplus SSD on PC2 first")
        name = (settings.get("correction_name") or "").strip()
        goal = (settings.get("correction_goal") or "").strip()
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", name):
            raise RuntimeError("Correction dataset name must use letters, digits, underscores, or hyphens")
        if not goal or len(goal) > 200:
            raise RuntimeError("Enter a correction task instruction up to 200 characters")
        metadata = {"dataset": name, "kind": "policy_to_human_correction", "task_goal": goal,
                    "created_at": datetime.now().astimezone().isoformat(),
                    "operator": (settings.get("correction_operator") or "").strip()[:80],
                    "model": self.selected_model}
        code = ("import json,os,sys\n"
                "mount,name,metadata=sys.argv[1:]\n"
                "root=os.path.join(mount,'h2_corrections')\n"
                "os.makedirs(root,exist_ok=True)\n"
                "folder=os.path.join(root,name)\n"
                "wanted=json.loads(metadata)\n"
                "if os.path.exists(folder):\n"
                " p=os.path.join(folder,'dataset.json')\n"
                " if not os.path.isfile(p):raise SystemExit('Folder exists without dataset.json; choose a new name')\n"
                " try:\n"
                "  with open(p) as f: existing=json.load(f)\n"
                " except (OSError,ValueError):raise SystemExit('Existing dataset.json is unreadable; choose a new name')\n"
                " if any(existing.get(k)!=wanted.get(k) for k in ('dataset','kind','task_goal','model')):\n"
                "  raise SystemExit('Dataset name already belongs to a different task or model; choose a new name')\n"
                " print('EXISTING '+folder)\n"
                "else:\n"
                " os.mkdir(folder)\n"
                " with open(os.path.join(folder,'dataset.json'),'x') as f:json.dump(wanted,f,indent=2)\n"
                " print('CREATED '+folder)")
        out = remote(PC2, "python3 -c " + shlex.quote(code) + " " +
                     shlex.join([state["usb_mountpoint"], name, json.dumps(metadata)]), timeout=10)
        if out.returncode:
            raise RuntimeError((out.stderr or out.stdout).strip()[-300:] or "Correction dataset creation failed")
        outcome, folder = out.stdout.strip().split(" ", 1)
        return (("Existing correction dataset is ready: " if outcome == "EXISTING" else
                 "Created independent correction dataset: ") + folder)

    def correction_dataset_info(self, name):
        """Read-only validation of a selected correction folder on the PC2 SSD."""
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", name or ""):
            return {"exists": False, "valid": False, "reason": "Enter a valid dataset name"}
        state = self.status()
        if not state.get("usb_mounted"):
            return {"exists": False, "valid": False, "reason": "Mount the PC2 SSD first"}
        path = state["usb_mountpoint"].rstrip("/") + "/h2_corrections/" + name
        code = ("import json,os,sys\n"
                "p=sys.argv[1]\n"
                "if not os.path.isdir(p):print(json.dumps({'exists':False}))\n"
                "else:\n"
                " f=os.path.join(p,'dataset.json')\n"
                " try:\n"
                "  with open(f) as h:m=json.load(h)\n"
                "  print(json.dumps({'exists':True,'metadata':m}))\n"
                " except (OSError,ValueError):print(json.dumps({'exists':True,'metadata':None}))")
        out = remote(PC2, "python3 -c " + shlex.quote(code) + " " + shlex.quote(path), timeout=6)
        if out.returncode:
            raise RuntimeError("Could not inspect correction dataset on PC2")
        info = json.loads(out.stdout)
        metadata = info.get("metadata")
        info["valid"] = bool(isinstance(metadata, dict) and
                             metadata.get("kind") == "policy_to_human_correction" and
                             metadata.get("dataset") == name)
        return info

    def correction_datasets(self):
        """List existing correction datasets without changing SSD contents."""
        state = self.status()
        if not state.get("usb_mounted"):
            return []
        root = state["usb_mountpoint"].rstrip("/") + "/h2_corrections"
        code = ("import json,os,sys\n"
                "root=sys.argv[1];items=[]\n"
                "if os.path.isdir(root):\n"
                " for name in os.listdir(root):\n"
                "  p=os.path.join(root,name,'dataset.json')\n"
                "  if not os.path.isfile(p):continue\n"
                "  try:\n"
                "   with open(p) as f:m=json.load(f)\n"
                "   if m.get('kind')!='policy_to_human_correction' or m.get('dataset')!=name:continue\n"
                "   items.append({'name':name,'model':m.get('model'),'task_goal':m.get('task_goal'),\n"
                "    'created_at':m.get('created_at'),'modified_at':os.stat(p).st_mtime})\n"
                "  except (OSError,ValueError,TypeError):continue\n"
                "print(json.dumps(sorted(items,key=lambda x:x['modified_at'],reverse=True)))")
        out = remote(PC2, "python3 -c " + shlex.quote(code) + " " + shlex.quote(root), timeout=6)
        if out.returncode:
            raise RuntimeError("Could not list correction datasets on PC2")
        return json.loads(out.stdout)

    def _start_correction(self, state, settings):
        if state.get("runner") or state.get("collector") or state.get("correction"):
            raise RuntimeError("Park and release the other arm controller first")
        if self.hand_reset_required:
            raise RuntimeError("Reset the hand service after the previous HOLD before starting correction")
        required = ("pc2", "camera", "hands", "inference", "tunnel", "pico_tunnel", "usb_mounted")
        missing = [name for name in required if not state.get(name)]
        if state.get("fsm") != 4 or not state.get("ground_confirmed") or missing:
            raise RuntimeError("Need grounded FSM 4 and active " + ", ".join(missing or ["services"]))
        disk = state.get("collect_disk") or {}
        if disk.get("on_root") or not disk.get("writable") or disk.get("free_gb", 0) < 20:
            raise RuntimeError("Correction capture needs at least 20 GB free on the mounted PC2 SSD")
        name = (settings.get("correction_name") or "").strip()
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", name):
            raise RuntimeError("Choose a valid correction dataset name")
        dataset = state["usb_mountpoint"].rstrip("/") + "/h2_corrections/" + name
        code = "import json,os,sys;p=sys.argv[1];m=json.load(open(os.path.join(p,'dataset.json')));print(json.dumps(m))"
        check = remote(PC2, "python3 -c " + shlex.quote(code) + " " + shlex.quote(dataset), timeout=6)
        if check.returncode:
            raise RuntimeError("Create the correction dataset on the mounted SSD first")
        metadata = json.loads(check.stdout)
        if metadata.get("kind") != "policy_to_human_correction" or metadata.get("dataset") != name:
            raise RuntimeError("Selected folder is not a valid correction dataset")
        if metadata.get("model") != self.selected_model:
            raise RuntimeError("Correction dataset model does not match the selected policy")
        if metadata.get("task_goal") != (settings.get("correction_goal") or "").strip():
            raise RuntimeError("Correction dataset task instruction does not match the selected dataset")
        existing = remote(PC2, "pgrep -f '^python -u h2_real/run_act_policy.py|^python -u h2_real/run_correction_policy.py|^python -u teleop_hand_and_arm.py .*--collect'", timeout=6)
        if existing.returncode == 0:
            raise RuntimeError("Another PC2 arm controller is still running")
        self._deploy_correction_source()
        model = self.selected_model
        argv = ["python", "-u", "h2_real/run_correction_policy.py", "--model", model,
                "--server", f"tcp://127.0.0.1:{MODEL_PORTS[model]}",
                "--dataset-dir", dataset, "--task-goal", metadata["task_goal"],
                "--operator", metadata.get("operator", "")]
        command = ("source ~/anaconda3/etc/profile.d/conda.sh && conda activate h2tele && "
                   "cd ~/h2_teleop/xr_teleoperate/teleop && setsid -f " + shlex.join(argv) +
                   " > /tmp/h2_correction_dashboard.log 2>&1 < /dev/null")
        out = remote(PC2, "bash -lc " + shlex.quote(command), timeout=12)
        if out.returncode:
            raise RuntimeError((out.stderr or out.stdout).strip()[-500:])
        # A launched runner may enable the hands and exit before the next status poll.
        # Require a verified hand-service reset before any later arm-owner launch.
        self.require_hand_reset()
        return "Correction runner starting at side pose; PICO service should appear on port 8012"

    @staticmethod
    def _deploy_correction_source():
        """Sync the exact reviewed files before launch; keep PC2's previous copies."""
        root = HERE.parent / "Humanoid_VR_Teleop/xr_teleoperate/teleop"
        names = ("h2_real/run_act_policy.py", "h2_real/act_web.py",
                 "h2_real/run_correction_policy.py", "h2_real/relative_clutch.py",
                 "h2_real/correction_web.py",
                 "televuer/src/televuer/televuer.py", "utils/collect_session.py")
        target_root = "/home/unitree/h2_teleop/xr_teleoperate/teleop"
        for name in names:
            source = root / name
            target = target_root + "/" + name
            if not source.is_file():
                raise RuntimeError("Correction source missing: " + str(source))
            backup = remote(PC2, "test ! -e " + target + " || cp -n " + target + " " +
                            target + ".pre-correction.bak", timeout=6)
            if backup.returncode:
                raise RuntimeError("Could not back up PC2 source: " + name)
            copy = subprocess.run(["scp", "-q", "-o", "BatchMode=yes", "-o", "ConnectTimeout=4",
                                   "-J", "unitree@10.1.100.213", str(source),
                                   "unitree@192.168.123.162:" + target],
                                  capture_output=True, text=True, timeout=15)
            if copy.returncode:
                raise RuntimeError("Could not sync " + name + ": " + copy.stderr.strip()[-200:])
            remote_hash = remote(PC2, "sha256sum " + target, timeout=6)
            local_hash = hashlib.sha256(source.read_bytes()).hexdigest()
            if remote_hash.returncode or not remote_hash.stdout.startswith(local_hash + " "):
                raise RuntimeError("PC2 source checksum mismatch: " + name)

    def _mount_usb(self):
        usb = pc2_usb()
        if not usb:
            raise RuntimeError("PC2 does not see the thinkplus exFAT USB drive")
        if usb["mountpoint"]:
            return "USB drive already mounted at " + usb["mountpoint"]
        device = usb["device"]
        result = remote(PC2, "udisksctl mount --block-device " + shlex.quote(device) +
                        " --no-user-interaction", timeout=25)
        if result.returncode != 0:
            detail = (result.stderr or result.stdout).strip()[-300:]
            raise RuntimeError("USB mount needs PC2 authorization. Use the terminal command shown in the USB card, then Recheck status. " + detail)
        mounted = pc2_usb()
        if not mounted or not mounted["mountpoint"]:
            raise RuntimeError("Mount command finished, but PC2 did not report a mountpoint")
        return "USB drive mounted on PC2 at " + mounted["mountpoint"]

    def _start_pico_tunnel(self):
        if port_open(8012):
            return "PICO tunnel is already listening"
        script = HERE.parent / "Humanoid_VR_Teleop/xr_teleoperate/teleop/h2_real/pico_tunnel.sh"
        log = open("/tmp/h2_collect_pico_dashboard.log", "ab", buffering=0)
        subprocess.Popen(["bash", str(script), "wifi"], stdin=subprocess.DEVNULL,
                         stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                         env={**os.environ, "THOR": "unitree@10.1.100.213"})
        log.close()
        return "PICO tunnel launch requested; wait for the status indicator"

    def _connect_pico_headset(self, state, mode="adb"):
        collector = state.get("collector") or {}
        if collector.get("phase") in ("record", "align", "home_move"):
            raise RuntimeError("Finish the current episode or movement before reloading PICO VR")
        correction = state.get("correction") or {}
        if correction.get("phase") in ("preparing", "running", "intervention_paused", "human_standby", "human_align", "human_control",
                                       "resuming_policy", "label_pending", "parking"):
            raise RuntimeError("HOLD and finish Model Correction before reloading PICO VR")
        if not state.get("pc2"):
            raise RuntimeError("PC2 is offline")
        if not state.get("pico_service"):
            raise RuntimeError("PC2 PICO service on port 8012 is offline. Start the collector, correction runner, or view test first, then open PICO VR")
        if not state.get("pico_tunnel"):
            self._start_pico_tunnel()
            for _ in range(20):
                if port_open(8012):
                    break
                time.sleep(0.25)
        if not port_open(8012):
            raise RuntimeError("PICO tunnel is not listening; check /tmp/h2_collect_pico_dashboard.log")
        if mode == "wifi":
            headset = headset_status()
            if not headset.get("adb_connected"):
                return ("PC2 PICO service and Wi-Fi tunnel are ready. No ADB transport is available to open "
                        "the headset browser remotely. Open https://10.1.100.29:8012/?ws=wss://10.1.100.29:8012 "
                        "in PICO, enter Virtual Reality, then confirm both eyes and controller tracking.")
            if headset.get("physical_usb_connected") and not headset.get("wifi_adb_connected"):
                enable_wifi_adb()
        return connect_wifi_vr() if mode == "wifi" else connect_usb_vr()

    def _create_dataset(self, state, settings):
        if state.get("collector") or state.get("runner") or state.get("correction"):
            raise RuntimeError("Park the active controller before creating a dataset")
        task = (settings.get("task_name") or "").strip()
        goal = (settings.get("task_goal") or "").strip()
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", task):
            raise RuntimeError("Dataset name must use 1–64 letters, digits, underscores, or hyphens")
        if not goal or len(goal) > 200:
            raise RuntimeError("Enter a task instruction up to 200 characters")
        metadata = {"dataset": task, "task_goal": goal,
                    "operator": (settings.get("operator") or "").strip()[:80],
                    "station": (settings.get("station") or "").strip()[:80],
                    "scene": (settings.get("scene") or "").strip()[:80],
                    "created_at": datetime.now().astimezone().isoformat(),
                    "created_by": "H2 operator dashboard"}
        local = state.get("local_usb")
        remote_disk = state.get("collect_disk") or {}
        if local and local.get("writable"):
            root = Path(local["mountpoint"]) / "h2_data"
            root.mkdir(exist_ok=True)
            folder = root / task
            try:
                folder.mkdir(exist_ok=False)
            except FileExistsError as exc:
                raise RuntimeError(f"Dataset {task} already exists; choose a new name") from exc
            (folder / "dataset.json").write_text(json.dumps(metadata, indent=2) + "\n")
            return f"Created {folder} on the SSD attached to this computer. Move the SSD to PC2 before collecting."
        if not state.get("usb_mounted") or not remote_disk.get("writable") or remote_disk.get("on_root"):
            raise RuntimeError("Attach and mount the thinkplus SSD on this computer or PC2 first")
        root = state["usb_mountpoint"].rstrip("/") + "/h2_data"
        code = ("import json,os,sys\n"
                "root,name,payload=sys.argv[1:]\n"
                "os.makedirs(root,exist_ok=True)\n"
                "folder=os.path.join(root,name)\n"
                "if os.path.exists(folder):raise SystemExit('Dataset already exists; choose a new name')\n"
                "os.mkdir(folder)\n"
                "with open(os.path.join(folder,'dataset.json'),'x') as f:f.write(json.dumps(json.loads(payload),indent=2)+'\\n')\n"
                "print(folder)")
        out = remote(PC2, "python3 -c " + shlex.quote(code) + " " +
                     shlex.join([root, task, json.dumps(metadata)]), timeout=10)
        if out.returncode:
            raise RuntimeError((out.stderr or out.stdout).strip()[-300:] or "Dataset creation failed")
        return "Created new dataset on PC2 SSD: " + out.stdout.strip()

    def _start_collector(self, settings):
        state = self.status(fresh=True)
        if state.get("runner") or state.get("collector") or state.get("correction"):
            raise RuntimeError("Park the current arm controller before starting data collection")
        if state.get("hand_reset_required"):
            raise RuntimeError("Reset the hand service after the previous ACT HOLD before collecting data")
        if state.get("fsm") != 4 or not state.get("ground_confirmed"):
            raise RuntimeError("Standing FSM 4 and grounded confirmation are required")
        if not state.get("camera") or not state.get("hands"):
            raise RuntimeError("Camera and hand services must be running")
        if not state.get("pico_tunnel"):
            raise RuntimeError("Connect the PICO tunnel first")
        disk = state.get("collect_disk") or {}
        if (not state.get("usb_mounted") or disk.get("on_root") or
                not disk.get("writable") or disk.get("free_gb", 0) < 20):
            raise RuntimeError("Mount the PC2 USB drive with at least 20 GB free and write access")
        task = (settings.get("task_name") or "").strip()
        goal = (settings.get("task_goal") or "").strip()
        operator = (settings.get("operator") or "").strip()
        station = (settings.get("station") or "").strip()
        scene = (settings.get("scene") or "").strip()
        head_pose = (settings.get("head_pose") or "35,0").strip()
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", task):
            raise RuntimeError("Task name must use 1–64 letters, digits, underscores, or hyphens")
        if not goal or len(goal) > 200 or any(len(x) > 80 for x in (operator, station, scene)):
            raise RuntimeError("Provide a task goal (up to 200 characters); metadata fields may be up to 80 characters")
        try:
            pitch, yaw = [float(value.strip()) for value in head_pose.split(",")]
        except ValueError as exc:
            raise RuntimeError("Head pose must be pitch,yaw in degrees") from exc
        if (not math.isfinite(pitch) or not math.isfinite(yaw) or
                not -25 <= pitch <= 43 or not -45 <= yaw <= 45):
            raise RuntimeError("Head pose outside H2 limits: pitch -25..43, yaw -45..45 degrees")
        head_pose = f"{pitch:g},{yaw:g}"
        # A previous parked process must never be silently released or replaced.
        process = remote(PC2, "pgrep -f '^python -u teleop_hand_and_arm.py|^python -u h2_real/run_act_policy.py|^python -u h2_real/run_correction_policy.py'", timeout=6)
        if process.returncode == 0:
            raise RuntimeError("Another PC2 arm controller is still running")
        mountpoint = state["usb_mountpoint"]
        if not mountpoint.startswith("/") or "'" in mountpoint:
            raise RuntimeError("Unexpected PC2 USB mountpoint")
        argv = ["python", "-u", "teleop_hand_and_arm.py", "--arm", "H2", "--ee", "sharpa",
                "--input-mode", "controller", "--network-interface", "eth0",
                "--img-server-ip", "192.168.123.163", "--arm-vel-limit", "3",
                "--head-pose", head_pose, "--headless", "--motion", "--ipc", "--record", "--collect",
                "--task-dir", mountpoint.rstrip("/") + "/h2_data", "--task-name", task,
                "--task-goal", goal, "--tactile", "192.168.123.163:47011",
                "--operator", operator, "--station", station, "--scene", scene,
                "--web-park-release-file", COLLECTOR_MARKER]
        command = ("rm -f " + shlex.quote(COLLECTOR_MARKER) + " " + shlex.quote(COLLECTOR_MARKER + ".parked") +
                   " && source ~/anaconda3/etc/profile.d/conda.sh && conda activate h2tele && "
                   "cd ~/h2_teleop/xr_teleoperate/teleop && setsid -f " + shlex.join(argv) +
                   " > /tmp/h2_collect_dashboard.log 2>&1 < /dev/null")
        out = remote(PC2, "bash -lc " + shlex.quote(command), timeout=12)
        if out.returncode != 0:
            raise RuntimeError((out.stderr or out.stdout).strip()[-500:])
        return "Collector launch requested. It will wait for Move to A; no episode is recording yet."

    def _collector_command(self, cmd):
        state = self.status(fresh=True)
        collector = state.get("collector")
        if not collector:
            raise RuntimeError("Data collector is not connected")
        phase = collector["phase"]
        allowed = {"START": ("home",), "FORCE": ("home", "align"),
                   "CANCEL": ("align",), "SAVE_OK": ("record",),
                   "SAVE_FAIL": ("record",), "DISCARD": ("record",),
                   "MARK": ("record",)}
        if phase not in allowed[cmd]:
            raise RuntimeError("Collection command is unavailable in state " + phase)
        self.collector_request(cmd)
        return cmd.replace("_", " ") + " sent to the collector; watch the live state for completion"

    def _collector_park(self):
        state = self.status(fresh=True)
        collector = state.get("collector")
        if not collector:
            raise RuntimeError("Data collector is not running")
        if collector["phase"] == "parked":
            return "Collector is already parked; arm control remains enabled"
        if collector["phase"] == "fault":
            raise RuntimeError("Collector parking failed; inspect PC2 log and robot before further commands")
        if collector["phase"] == "record":
            raise RuntimeError("Save or discard the current episode before parking")
        self.collector_ipc("CMD_STOP")
        return "Park requested. Wait for the parked status; arm control stays enabled."

    def _collector_release(self):
        state = self.status(fresh=True)
        if not state.get("collector") or state["collector"]["phase"] != "parked":
            raise RuntimeError("Collector must finish parking before release")
        out = remote(PC2, "touch " + shlex.quote(COLLECTOR_MARKER), timeout=6)
        if out.returncode != 0:
            raise RuntimeError("Could not signal collector release")
        return "Release requested; verify PC2 collector exit and the robot's physical state"

    def _recovery_step(self, description):
        if self.recovery_cancel.is_set():
            raise RuntimeError("Return to A cancelled by HOLD")
        with self.lock:
            self.busy = "Return to A · " + description
            self.cached_at = 0.0

    def _wait_recovery(self, target, timeout):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            state = self.status(fresh=True)
            runner = state.get("runner")
            phase = runner.get("phase") if runner else None
            if self.recovery_cancel.is_set():
                if runner and phase not in ("hold", "parking"):
                    try:
                        self.runner_request("/api/hold", "POST")
                    except RuntimeError:
                        pass
                raise RuntimeError("Return to A cancelled by HOLD")
            if runner and phase == "hold":
                raise RuntimeError("Runner entered HOLD during recovery: " + str(runner.get("hold_reason")))
            if target == "runner_exited":
                process = remote(PC2, "pgrep -f '^python -u h2_real/run_act_policy.py'", timeout=6)
                if not runner and process.returncode == 1:
                    if state.get("fsm") != 4:
                        raise RuntimeError("Park finished, but FSM 4 is not verified")
                    return state
            elif target == "hands_ready":
                if state.get("hands"):
                    return state
            elif phase == target:
                return state
            time.sleep(0.5)
        raise RuntimeError("Timed out waiting for " + target.replace("_", " "))

    def _return_to_a(self, checks):
        self.require_checks(checks, ("recovery_grounded", "recovery_arms", "recovery_hands", "recovery_estop"))
        state = self.status(fresh=True)
        runner = state.get("runner") or {}
        if state.get("fsm") != 4 or not state.get("ground_confirmed"):
            raise RuntimeError("Standing FSM 4 and grounded confirmation are required")
        missing = [name for name in ("camera", "hands", "inference", "tunnel") if not state.get(name)]
        if missing:
            raise RuntimeError("Return to A needs active " + ", ".join(missing))
        if runner:
            if runner.get("phase") != "hold":
                raise RuntimeError("Return to A is available only after HOLD")
            if runner.get("hold_reason") not in ("web button", "keyboard", "SIGINT"):
                raise RuntimeError("This HOLD was caused by a fault; Park and inspect before reconnecting")
            self._recovery_step("1/4 Parking arms and releasing arm control")
            self.runner_request("/api/park", "POST")
            self._wait_recovery("runner_exited", 45)
        else:
            self.require_checks(checks, ("recovery_parked",))
            if not self.hand_reset_required:
                raise RuntimeError("No HOLD recovery is pending; use Connect runner")
            process = remote(PC2, "pgrep -f '^python -u h2_real/run_act_policy.py'", timeout=6)
            if process.returncode != 1:
                raise RuntimeError("PC2 runner exit is not verified")
            self._recovery_step("1/4 Side pose confirmed by on-site operator")
        self._recovery_step("2/4 Resetting hand service")
        self._reset_hands()
        self._wait_recovery("hands_ready", 20)
        self._recovery_step("3/4 Connecting runner at the side pose")
        self._start_runner()
        self._wait_recovery("waiting_prepare", 45)
        self._recovery_step("4/4 Moving arms to A pose")
        self.runner_request("/api/prepare", "POST")
        self._wait_recovery("ready", 45)
        if self.recovery_cancel.is_set():
            raise RuntimeError("Return to A cancelled by HOLD")
        return "A pose ready. Policy will start only when you press Start policy + record."

    def action(self, name, checks, settings=None):
        settings = settings or {}
        if name == "select_model":
            requested = settings.get("model")
            if requested not in MODEL_PORTS:
                raise RuntimeError("Choose ACT or GR00T")
            state = self.status(fresh=True)
            process = remote(PC2, "pgrep -f '^python -u h2_real/run_act_policy.py'", timeout=6)
            with self.lock:
                if self.busy or state.get("runner") or state.get("collector") or state.get("correction") or process.returncode == 0:
                    raise RuntimeError("Park and release the active controller before changing models")
                SELECTED_MODEL_FILE.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                SELECTED_MODEL_FILE.write_text(requested + "\n")
                SELECTED_MODEL_FILE.chmod(0o600)
                self.selected_model = requested
                self.cached_at = 0.0
            return {"message": requested.upper() + " selected. Connect its inference server before connecting the runner"}
        if name in ("prepare", "start", "hold", "park"):
            with self.lock:
                recovering = bool(self.busy and self.busy.startswith("Return to A"))
            if recovering and name != "hold":
                raise RuntimeError("Return to A is in progress; use HOLD to cancel it")
            if name == "park":
                self.require_checks(checks, ("recovery_grounded", "recovery_arms", "recovery_hands", "recovery_estop"))
            if name in ("prepare", "start") and not self.ground_confirmed:
                raise RuntimeError("Confirm that both feet are firmly on the floor first")
            try:
                if name == "hold" and recovering:
                    self.recovery_cancel.set()
                    try:
                        self.runner_request("/api/hold", "POST")
                    except RuntimeError:
                        pass
                    message = "Return to A cancellation requested; HOLD sent if a runner is connected"
                else:
                    self.runner_request("/api/" + name, "POST")
                    message = name.capitalize() + " command accepted"
                with self.lock:
                    self.last_action = {"name": name, "ok": True, "message": message, "at": time.time()}
                return {"message": message}
            except Exception as exc:
                with self.lock:
                    self.last_action = {"name": name, "ok": False, "message": str(exc), "at": time.time()}
                raise
            finally:
                self.invalidate()
        if name.startswith("correction_") and name.removeprefix("correction_") in (
                "prepare", "start", "reset", "intervene", "begin_human", "activate_human", "resume", "hold",
                "success", "failure", "discard", "park"):
            command = name.removeprefix("correction_")
            if command == "failure":
                command = "failure"
            if command in ("prepare", "start") and not self.ground_confirmed:
                raise RuntimeError("Confirm both feet are firmly grounded first")
            if command in ("prepare", "start", "reset", "begin_human", "activate_human", "resume",
                           "success", "failure", "discard", "park"):
                self.require_checks(checks, ("correction_grounded", "correction_arms", "correction_hands", "correction_estop"))
            if command == "start":
                self.require_checks(checks, ("correction_video_verified",))
            result = self.correction_request("/api/" + command, "POST")
            self.invalidate()
            return {"message": "Correction " + command + " accepted · " + result.get("phase", "")}
        with self.lock:
            if self.busy:
                raise RuntimeError("Another setup step is still running")
            if name == "return_a":
                self.recovery_cancel.clear()
            self.busy = "Return to A · starting" if name == "return_a" else name
        try:
            state = self.status(fresh=True)
            if name == "enter_damp":
                self.require_checks(checks, ("feet_clear", "rope_loaded", "estop"))
                if state.get("runner") or state.get("collector") or state.get("correction"):
                    raise RuntimeError("Park and stop the current runner first")
                message = self.transition_fsm(0, 1, 2)
                self.lift_confirmed = True
            elif name == "enter_standup":
                self.require_checks(checks, ("feet_clear", "rope_loaded", "estop"))
                message = self.transition_fsm(1, 4, 3)
            elif name == "confirm_grounded":
                self.require_checks(checks, ("feet_planted", "rope_slack", "estop_ground"))
                if state.get("fsm") != 4:
                    raise RuntimeError("Standing FSM 4 must be verified first")
                self.ground_confirmed = True
                message = "Grounded condition acknowledged by the on-site operator"
            elif name == "start_camera":
                if not state.get("thor_initialized"):
                    raise RuntimeError("Initialize Thor camera devices first")
                message = "Camera service is already active" if state.get("camera") else self._start_thor("camera")
            elif name == "start_hands":
                if not state.get("thor_initialized"):
                    raise RuntimeError("Initialize Thor network and hand devices first")
                message = "Hand service is already active" if state.get("hands") else self._start_thor("hands")
            elif name == "reset_hands":
                self.require_checks(checks, ("hands_clear",))
                if state.get("runner"):
                    raise RuntimeError("Park and exit the PC2 runner first")
                message = self._reset_hands()
            elif name == "start_inference":
                message = self._start_inference()
            elif name == "connect_tunnels":
                if not state.get("pc2"):
                    raise RuntimeError("PC2 is offline")
                message = self._start_tunnels()
            elif name == "start_runner":
                message = self._start_runner()
            elif name == "create_correction_dataset":
                message = self._create_correction_dataset(state, settings)
            elif name == "start_correction":
                self.require_checks(checks, ("correction_grounded", "correction_arms", "correction_hands", "correction_estop"))
                message = self._start_correction(state, settings)
            elif name == "mount_usb":
                if not state.get("pc2"):
                    raise RuntimeError("PC2 is offline")
                message = self._mount_usb()
            elif name == "connect_pico":
                message = self._start_pico_tunnel()
            elif name == "connect_pico_headset":
                message = self._connect_pico_headset(state, mode="adb")
            elif name == "connect_pico_wifi":
                message = self._connect_pico_headset(state, mode="wifi")
            elif name == "enable_pico_wifi_adb":
                message = enable_wifi_adb()
            elif name == "create_dataset":
                message = self._create_dataset(state, settings)
            elif name == "start_collector":
                self.require_checks(checks, ("collect_grounded", "collect_arms", "collect_hands", "collect_estop"))
                message = self._start_collector(settings)
            elif name == "collector_move_a":
                self.require_checks(checks, ("collect_grounded", "collect_arms", "collect_hands", "collect_estop"))
                collector = state.get("collector") or {}
                if collector.get("phase") != "starting":
                    raise RuntimeError("Move to A is available only before collection starts")
                self.collector_ipc("CMD_START")
                message = "Move to A requested; wait for Ready before recording"
            elif name.startswith("collector_") and name.removeprefix("collector_") in (
                    "start_episode", "force", "cancel", "success", "failure", "discard", "mark"):
                if name in ("collector_start_episode", "collector_force", "collector_success",
                            "collector_failure", "collector_discard"):
                    self.require_checks(checks, ("collect_grounded", "collect_arms", "collect_hands", "collect_estop"))
                if name in ("collector_start_episode", "collector_force"):
                    self.require_checks(checks, ("pico_video_verified",))
                    if not state.get("pico_service") or not state.get("pico_tunnel"):
                        raise RuntimeError("PICO service or tunnel is offline; reconnect and verify live video before recording")
                cmd = {"start_episode": "START", "force": "FORCE", "cancel": "CANCEL",
                       "success": "SAVE_OK", "failure": "SAVE_FAIL", "discard": "DISCARD", "mark": "MARK"}[
                           name.removeprefix("collector_")]
                message = self._collector_command(cmd)
            elif name == "collector_park":
                self.require_checks(checks, ("collect_grounded", "collect_arms", "collect_hands", "collect_estop"))
                message = self._collector_park()
            elif name == "collector_release":
                self.require_checks(checks, ("release_feet_clear", "release_rope_loaded", "release_estop"))
                message = self._collector_release()
            elif name == "return_a":
                message = self._return_to_a(checks)
            else:
                raise RuntimeError("Unknown action")
            with self.lock:
                self.last_action = {"name": name, "ok": True, "message": message, "at": time.time()}
            return {"message": message}
        except Exception as exc:
            if name == "return_a":
                self.recovery_cancel.set()
                try:
                    self.runner_request("/api/hold", "POST")
                except RuntimeError:
                    pass
            with self.lock:
                self.last_action = {"name": name, "ok": False, "message": str(exc), "at": time.time()}
            raise
        finally:
            with self.lock:
                self.busy = None
            self.invalidate()


def make_handler(dashboard, token):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def reply(self, code, body, kind="application/json; charset=utf-8"):
            data = json.dumps(body).encode() if isinstance(body, (dict, list)) else body.encode()
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def authorized(self, page_request=False):
            given = (parse_qs(urlsplit(self.path).query).get("t", [""])[0] if page_request
                     else self.headers.get("X-Act-Token", ""))
            return hmac.compare_digest(given, token)

        def do_GET(self):
            path = urlsplit(self.path).path
            if path == "/":
                if not self.authorized(True):
                    return self.reply(403, {"error": "Invalid dashboard token"})
                return self.reply(200, (HERE / "act_dashboard.html").read_text(),
                                  "text/html; charset=utf-8")
            if path == "/api/status":
                if not self.authorized():
                    return self.reply(403, {"error": "Invalid dashboard token"})
                return self.reply(200, dashboard.status())
            if path == "/api/correction-dataset":
                if not self.authorized():
                    return self.reply(403, {"error": "Invalid dashboard token"})
                name = parse_qs(urlsplit(self.path).query).get("name", [""])[0]
                try:
                    return self.reply(200, dashboard.correction_dataset_info(name))
                except (RuntimeError, ValueError, subprocess.TimeoutExpired, OSError) as exc:
                    return self.reply(503, {"error": str(exc)})
            if path == "/api/correction-datasets":
                if not self.authorized():
                    return self.reply(403, {"error": "Invalid dashboard token"})
                try:
                    return self.reply(200, dashboard.correction_datasets())
                except (RuntimeError, ValueError, subprocess.TimeoutExpired, OSError) as exc:
                    return self.reply(503, {"error": str(exc)})
            if path == "/api/temperature":
                if not self.authorized():
                    return self.reply(403, {"error": "Invalid dashboard token"})
                return self.reply(200, dashboard.temperature_status())
            if path == "/api/temperature/log":
                if not self.authorized():
                    return self.reply(403, {"error": "Invalid dashboard token"})
                log_path = dashboard.temperature_log_path()
                if not log_path.is_file():
                    return self.reply(404, {"error": "No temperature log for today"})
                data = log_path.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson")
                self.send_header("Content-Disposition", f'attachment; filename="h2-temperature-{log_path.stem}.jsonl"')
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return
            self.reply(404, {"error": "Not found"})

        def do_POST(self):
            if not self.authorized():
                return self.reply(403, {"error": "Invalid dashboard token"})
            if urlsplit(self.path).path != "/api/action":
                return self.reply(404, {"error": "Not found"})
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if size < 1 or size > 4096:
                    raise RuntimeError("Invalid request size")
                body = json.loads(self.rfile.read(size))
                return self.reply(200, dashboard.action(body.get("action"), body.get("checks") or {}, body.get("settings") or {}))
            except (RuntimeError, ValueError, subprocess.TimeoutExpired, OSError) as exc:
                return self.reply(409, {"error": str(exc)})

    return Handler


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--host", default="127.0.0.1",
                   help="listen address; use 0.0.0.0 only on a trusted local network")
    p.add_argument("--port", type=int, default=8092)
    p.add_argument("--grounded-confirmed", action="store_true",
                   help="use only after the on-site operator confirmed grounded conditions in this session")
    args = p.parse_args()
    token = get_or_create_token()
    dashboard = Dashboard(grounded=args.grounded_confirmed)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(dashboard, token))
    threading.Thread(target=dashboard.temperature_loop, name="h2-temperature-log", daemon=True).start()
    print(f"H2 dashboard: http://127.0.0.1:{args.port}/?t={token}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
