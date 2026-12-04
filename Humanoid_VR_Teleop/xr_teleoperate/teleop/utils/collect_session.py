"""Episode-collection session for H2 teleop (--collect): fixed home pose, start gate, save / discard, auto return.

States (one robot, one operator in the headset):

    home_move --> home --[START]--> align --(both wrists within tolerance, or FORCE)--> record
        ^                    ^          |[CANCEL]                                          |
        |                    +----------+                    [SAVE_OK | SAVE_FAIL | DISCARD]
        +-------------------------------------------------------------------------------- +

  home_move  min-jerk move from the last command to the home pose; hands open
  home       hold the home pose; hands open; waits for START (operator resets the scene)
  align      hold home; the operator puts their hands where the robot's hands are. Recording
             starts once both XR wrists stay within --align-cm / --align-deg of the home wrist
             poses for 0.3 s, so every episode starts from the same pose without a jump
  record     normal teleop (IK); the first --blend-s blend from home into the IK target

Inputs, all mapped to the same commands:
  PICO controllers  right A: start (home) / save as success (record)
                    right B: save as failure (record) / cancel (align)
                    left X : mark a perturbation (record)
                    left Y : hold 1 s to discard (record)
  keyboard          a start, g success, f failure, x discard, m mark, c capture home, b cancel
  web remote        http://<host>:8090/?t=<token> (phone or Mac browser); it also speaks every
                    announcement (speechSynthesis, zh-CN), so earbuds on the phone give voice prompts
"""
import json
import os
import queue
import secrets
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import numpy as np
import logging_mp
logger_mp = logging_mp.getLogger(__name__)

# H2 arm joint order (H2_JointArmIndex): left shoulder pitch/roll/yaw, elbow, wrist roll/pitch/yaw, then right.
# Default "chest" pose: shoulders pitched 20 deg forward, forearms raised ~45 deg, hands ~9 cm below the
# shoulders and ~28 cm in front of the torso, 28 cm apart (FK on assets/h2/H2.urdf). All-zeros (the teleop
# exit pose) has the forearms level at waist height. Override with h2_real/home_pose.json or capture one live.
DEFAULT_HOME_Q = np.array([-0.35, 0.20, -0.20, -0.40, 0.0, 0.0, 0.0,
                           -0.35, -0.20, 0.20, -0.40, 0.0, 0.0, 0.0])

CMDS = ("START", "FORCE", "CANCEL", "SAVE_OK", "SAVE_FAIL", "DISCARD", "MARK", "CAPTURE_HOME")
KEY_CMDS = {"a": "START", "g": "SAVE_OK", "f": "SAVE_FAIL", "x": "DISCARD", "m": "MARK", "c": "CAPTURE_HOME",
            "b": "CANCEL"}


def min_jerk(s):
    s = min(max(s, 0.0), 1.0)
    return s * s * s * (10.0 + s * (-15.0 + 6.0 * s))


def load_home_q(path):
    if path and os.path.exists(path):
        with open(path) as f:
            q = np.array(json.load(f)["q"], dtype=float)
        if q.shape != (14,):
            raise ValueError(f"{path}: expected 14 arm joint angles, got {q.shape}")
        logger_mp.info(f"[collect] home pose from {path}")
        return q
    logger_mp.info("[collect] home pose: built-in chest pose (DEFAULT_HOME_Q)")
    return DEFAULT_HOME_Q.copy()


def save_home_q(path, q):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump({"q": [round(float(v), 4) for v in q], "saved": time.strftime("%Y-%m-%d %H:%M:%S"),
                   "order": "H2_JointArmIndex: L sh pitch/roll/yaw, elbow, wr roll/pitch/yaw, then R"}, f, indent=1)


def remote_token(path=os.path.expanduser("~/.config/h2_collect/token")):
    """Persistent random token, so the phone bookmark keeps working across runs."""
    if os.path.exists(path):
        with open(path) as f:
            tok = f.read().strip()
        if tok:
            return tok
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tok = secrets.token_urlsafe(6)
    with open(path, "w") as f:
        f.write(tok + "\n")
    return tok


def _rot_angle_deg(Ra, Rb):
    c = (np.trace(Ra.T @ Rb) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


class _Button:
    """Rising-edge / hold detector for one controller button."""
    def __init__(self, hold_s=0.0):
        self.hold_s, self.down_since, self.fired = hold_s, None, False

    def update(self, pressed, now):
        if not pressed:
            self.down_since, self.fired = None, False
            return False
        if self.down_since is None:
            self.down_since = now
        if not self.fired and now - self.down_since >= self.hold_s:
            self.fired = True
            return True
        return False


class CollectSession:
    def __init__(self, arm_ik, recorder, home_q, home_path, task_goal, meta_extra=None,
                 align_cm=6.0, align_deg=40.0, blend_s=0.6, home_vmax=0.6, frequency=30.0,
                 min_free_gb=20.0, allow_root_fs=False):
        self.arm_ik, self.recorder = arm_ik, recorder
        self.home_q, self.home_path = np.array(home_q, float), home_path
        self.task_goal, self.meta_extra = task_goal, dict(meta_extra or {})
        self.align_m, self.align_deg = align_cm / 100.0, align_deg
        self.blend_s, self.home_vmax, self.dt = blend_s, home_vmax, 1.0 / frequency
        self.home_tf = arm_ik.fk_wrists(self.home_q)
        self.cmds = queue.Queue()
        self.lock = threading.Lock()
        self.events, self.next_event_id = [], 1
        self.warn_last = {}
        self.state = "home_move"
        self.q_last = None                      # last commanded arm target
        self.traj = None                        # (q0, q1, t0, T)
        self.t_state = time.time()
        self.align_ok_since = None
        self.align_err = (None, None, None, None)
        self.last_align_say = 0.0
        self.ep = None                          # current episode bookkeeping
        self.n_ok = self.n_fail = self.n_discard = 0
        self.buttons = {"rA": _Button(), "rB": _Button(), "lX": _Button(), "lY": _Button(hold_s=1.0)}
        self.min_free_gb, self.allow_root_fs = min_free_gb, allow_root_fs
        self.last_disk_check, self.disk = 0.0, self.disk_status()
        if self.disk["error"]:
            self.say(self.disk["error"], "warn")
        else:
            logger_mp.info(f"[collect] data dir {recorder.task_dir}: {self.disk['free_gb']:.0f} GB free, "
                           f"{'ROOT filesystem' if self.disk['on_root'] else 'separate drive'}")

    # ---------- data disk (external USB drive) ----------
    def disk_status(self):
        d = self.recorder.task_dir
        try:
            st = os.statvfs(d)
            free = st.f_bavail * st.f_frsize / 1e9
            on_root = os.stat(d).st_dev == os.stat("/").st_dev
            writable = os.access(d, os.W_OK)
        except OSError as e:
            return {"free_gb": 0.0, "on_root": False, "error": f"数据目录不可用：{e}"}
        err = None
        if not writable:
            err = "数据目录不能写入，检查移动硬盘"
        elif on_root and not self.allow_root_fs:
            err = "数据目录在系统盘上，移动硬盘可能没挂载"
        elif free < self.min_free_gb:
            err = f"硬盘只剩 {free:.0f} GB"
        return {"free_gb": free, "on_root": on_root, "error": err}

    # ---------- announcements ----------
    def say(self, text, level="info"):
        with self.lock:
            self.events.append({"id": self.next_event_id, "t": time.time(), "text": text, "level": level})
            self.next_event_id += 1
            self.events = self.events[-50:]
        (logger_mp.warning if level == "warn" else logger_mp.info)(f"[collect] {text}")

    def warn(self, key, text, every_s=8.0):
        now = time.time()
        if now - self.warn_last.get(key, 0.0) >= every_s:
            self.warn_last[key] = now
            self.say(text, "warn")

    def push(self, cmd):
        if cmd in CMDS:
            self.cmds.put(cmd)

    # ---------- helpers ----------
    def _enter(self, state):
        self.state, self.t_state = state, time.time()

    def _start_home_move(self, q_from, side=False):
        """Min-jerk move to home. side=True (first move, from Unitree's rest pose): via the side waypoints so the
        hands (wrist cameras face the body) never sweep across the torso."""
        q0 = np.array(q_from, float)
        if side:
            from teleop.robot_control.robot_arm import side_waypoints
            pts = side_waypoints(q0, self.home_q)
        else:
            pts = [self.home_q.copy()]
        segs, a = [], q0
        for b in pts:
            T = max(1.0 if side else 1.5, 1.875 * float(np.max(np.abs(b - a))) / self.home_vmax)   # min-jerk peak = 1.875 dq / T
            segs.append((a, b, T))
            a = b
        self.traj = (segs, time.time())
        self._enter("home_move")

    def _wrist_errors(self, tele_data):
        out = []
        for tf_x, tf_h in ((tele_data.left_wrist_pose, self.home_tf[0]), (tele_data.right_wrist_pose, self.home_tf[1])):
            tf_x = np.asarray(tf_x)
            out.append(float(np.linalg.norm(tf_x[:3, 3] - tf_h[:3, 3])))
            out.append(_rot_angle_deg(tf_x[:3, :3], tf_h[:3, :3]))
        return tuple(out)                        # (L m, L deg, R m, R deg)

    def _begin_record(self, forced):
        if not self.recorder.create_episode():
            self.say("上一条还在保存，请稍等再开始", "warn")
            self._enter("home")
            return
        self.arm_ik.reset(self.home_q)
        self.ep = {"t0": time.time(), "events": [], "forced_start": forced,
                   "align_err": {"left_cm": round(self.align_err[0] * 100, 1), "left_deg": round(self.align_err[1], 1),
                                 "right_cm": round(self.align_err[2] * 100, 1), "right_deg": round(self.align_err[3], 1)}
                   if self.align_err[0] is not None else None}
        self._enter("record")
        self.say(f"开始录制，第 {self.recorder.episode_id + 1} 条")

    def _end_record(self, label):
        t1 = time.time()
        idx = self.recorder.episode_id
        n = self.recorder.item_id + 1
        meta = {"episode_id": idx, "label": label, "task": self.task_goal,
                "start_time": self.ep["t0"], "end_time": t1, "duration_s": round(t1 - self.ep["t0"], 3),
                "num_frames": n, "events": self.ep["events"], "forced_start": self.ep["forced_start"],
                "align_err": self.ep["align_err"], "home_q": self.home_q.tolist(), **self.meta_extra}
        self.recorder.save_episode(meta=meta, discard=(label == "discard"))
        dur = t1 - self.ep["t0"]
        if label == "success":
            self.n_ok += 1
            self.say(f"成功，已保存第 {idx + 1} 条，{dur:.0f} 秒。回到初始位置")
        elif label == "fail":
            self.n_fail += 1
            self.say(f"失败，已保存第 {idx + 1} 条。回到初始位置")
        else:
            self.n_discard += 1
            self.say("已丢弃。回到初始位置")
        self.ep = None

    def _poll_buttons(self, tele_data, now):
        b = self.buttons
        rA = b["rA"].update(tele_data.right_ctrl_aButton, now)
        rB = b["rB"].update(tele_data.right_ctrl_bButton, now)
        lX = b["lX"].update(tele_data.left_ctrl_aButton, now)
        lY = b["lY"].update(tele_data.left_ctrl_bButton, now)
        if self.state == "home" and rA:
            self.push("START")
        elif self.state == "align" and rB:
            self.push("CANCEL")
        elif self.state == "record":
            if rA:
                self.push("SAVE_OK")
            if rB:
                self.push("SAVE_FAIL")
            if lX:
                self.push("MARK")
            if lY:
                self.push("DISCARD")

    # ---------- main-loop step ----------
    @property
    def hands_open(self):
        return self.state != "record"

    @property
    def recording(self):
        return self.state == "record"

    def step(self, tele_data, arm_q, arm_dq, buttons=True):
        """One control cycle. Returns (q_target, tauff, info) for arm_ctrl.ctrl_dual_arm and the recorder.
        info["ik_q"] is the raw IK solution while recording, else None."""
        now = time.time()
        if self.q_last is None:
            self.q_last = np.array(arm_q, float)
            self._start_home_move(arm_q, side=True)
            self.say("回到初始位置")
        if buttons:
            self._poll_buttons(tele_data, now)
        cmds = []
        while True:
            try:
                cmds.append(self.cmds.get_nowait())
            except queue.Empty:
                break

        ik_q = None
        for c in cmds:
            if c in ("START", "FORCE") and self.state in ("home", "align"):
                self.disk = self.disk_status()
                if self.disk["error"]:
                    self.say(self.disk["error"] + "，不能开始录制", "warn")
                    continue
            if c == "START" and self.state == "home":
                self.align_ok_since = None
                self._enter("align")
                self.say("请把双手放到初始位置")
            elif c == "FORCE" and self.state in ("home", "align"):
                self._begin_record(forced=True)
            elif c == "CANCEL" and self.state == "align":
                self._enter("home")
                self.say("已取消")
            elif c in ("SAVE_OK", "SAVE_FAIL", "DISCARD") and self.state == "record":
                self._end_record({"SAVE_OK": "success", "SAVE_FAIL": "fail", "DISCARD": "discard"}[c])
                self._start_home_move(self.q_last)
            elif c == "MARK" and self.state == "record":
                self.ep["events"].append({"type": "perturb", "frame": self.recorder.item_id + 1,
                                          "t": now, "t_rel": round(now - self.ep["t0"], 3)})
                self.say("已标记扰动")
            elif c == "CAPTURE_HOME" and self.state == "record":
                self.home_q = np.array(arm_q, float)
                self.home_tf = self.arm_ik.fk_wrists(self.home_q)
                if self.home_path:
                    save_home_q(self.home_path, self.home_q)
                self._end_record("discard")
                self.say("已把当前姿态设为初始位置")
                self._start_home_move(self.q_last)
            else:
                self.say(f"现在不能执行 {c}（状态 {self.state}）", "warn")

        if self.state == "home_move":
            segs, t0 = self.traj
            t, s = now - t0, 1.0
            for qa, qb, T in segs:
                if t < T:
                    s = min_jerk(t / T)
                    break
                t -= T
            q = qa + s * (qb - qa)
            done = qb is segs[-1][1] and s >= 1.0
            s = 1.0 if done else 0.0
            if s >= 1.0 and np.max(np.abs(np.asarray(arm_q) - self.home_q)) < 0.06:
                self._enter("home")
                self.say(f"已就绪，成功 {self.n_ok} 条，失败 {self.n_fail} 条。复位物体后按 A 开始")
            elif s >= 1.0 and now - t0 > sum(T for _, _, T in segs) + 3.0:
                self.warn("home_err", "手臂没有到达初始位置，请检查", 5.0)
        elif self.state in ("home", "align"):
            q = self.home_q
            if self.state == "align":
                if not tele_data.motion_data_ready:
                    self.warn("xr", "头显没有数据，请戴上并保持手柄在视野里", 5.0)
                    self.align_ok_since = None
                else:
                    e = self.align_err = self._wrist_errors(tele_data)
                    ok = e[0] < self.align_m and e[2] < self.align_m and e[1] < self.align_deg and e[3] < self.align_deg
                    if ok:
                        self.align_ok_since = self.align_ok_since or now
                        if now - self.align_ok_since >= 0.3:
                            self._begin_record(forced=False)
                    else:
                        self.align_ok_since = None
                        if now - self.last_align_say > 3.0:
                            self.last_align_say = now
                            self.say(f"左 {e[0] * 100:.0f} 厘米，右 {e[2] * 100:.0f} 厘米")
        if self.state == "record" and now - self.last_disk_check > 10.0:
            self.last_disk_check = now
            self.disk = self.disk_status()
            if self.disk["free_gb"] < self.min_free_gb / 2:
                self.warn("disk", f"硬盘只剩 {self.disk['free_gb']:.0f} GB，这条录完就停", 20.0)
        if self.state == "record":
            ik_q, ik_tau = self.arm_ik.solve_ik(tele_data.left_wrist_pose, tele_data.right_wrist_pose, arm_q, arm_dq)
            a = min(1.0, (now - self.t_state) / self.blend_s) if self.blend_s > 0 else 1.0
            q = self.home_q + min_jerk(a) * (ik_q - self.home_q)
            tau = ik_tau if a >= 1.0 else self.arm_ik.gravity_tau(q)
        else:
            tau = self.arm_ik.gravity_tau(q)
        self.q_last = np.array(q, float)
        return self.q_last, tau, {"ik_q": ik_q}

    # ---------- status for the remote page and the XR overlay ----------
    def status(self):
        now = time.time()
        e = self.align_err
        st = {"state": self.state, "t_state": round(now - self.t_state, 1),
              "episode": self.recorder.episode_id, "n_ok": self.n_ok, "n_fail": self.n_fail, "n_discard": self.n_discard,
              "rec_s": round(now - self.ep["t0"], 1) if self.ep else None,
              "marks": len(self.ep["events"]) if self.ep else 0,
              "align": None if e[0] is None or self.state != "align" else
                       {"l_cm": round(e[0] * 100, 1), "l_deg": round(e[1]), "r_cm": round(e[2] * 100, 1), "r_deg": round(e[3])},
              "align_tol_cm": self.align_m * 100, "task": self.task_goal,
              "disk_free_gb": round(self.disk["free_gb"], 1), "disk_error": self.disk["error"]}
        return st

    def overlay_lines(self):
        s = self.status()
        if s["state"] == "record":
            return [f"REC #{s['episode'] + 1}  {s['rec_s']:.0f}s" + (f"  marks {s['marks']}" if s["marks"] else ""),
                    "A ok   B fail   X mark   hold Y discard"]
        if s["state"] == "align":
            a = s["align"]
            if a is None:
                return ["ALIGN: no XR data"]
            return [f"ALIGN  L {a['l_cm']:.0f}cm {a['l_deg']}deg   R {a['r_cm']:.0f}cm {a['r_deg']}deg",
                    f"match the robot hands (< {s['align_tol_cm']:.0f} cm)   B cancel"]
        if s["state"] == "home":
            return [f"READY  ok {s['n_ok']}  fail {s['n_fail']}", "reset the scene, then A to start"]
        return ["moving home..."]


def draw_overlay(img, lines, binocular):
    """Status text on a COPY of the head image (only for the headset; the recorded frame stays clean)."""
    import cv2
    out = img.copy()
    h, w = out.shape[:2]
    eyes = [(0, w // 2), (w // 2, w)] if binocular else [(0, w)]
    scale = max(0.45, h / 720.0)
    for x0, x1 in eyes:
        y = int(0.28 * h)                       # upper-middle: readable without looking at the edge
        for i, text in enumerate(lines):
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
            x = x0 + (x1 - x0 - tw) // 2
            yy = y + i * int(th * 1.8)
            cv2.rectangle(out, (x - 6, yy - th - 6), (x + tw + 6, yy + 8), (0, 0, 0), -1)
            color = (0, 0, 255) if (i == 0 and text.startswith("REC")) else (255, 255, 255)
            cv2.putText(out, text, (x, yy), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)
    return out


# ---------------------------------------------------------------- web remote
_PAGE = r"""<!doctype html><html lang="zh"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,maximum-scale=1">
<title>H2 采集遥控</title><style>
:root{--bg:#111;--fg:#eee;--mut:#999;--ok:#1f9d55;--bad:#c0392b;--warn:#d68910;--acc:#2e86de}
body{margin:0;background:var(--bg);color:var(--fg);font:16px -apple-system,system-ui,sans-serif}
main{max-width:520px;margin:0 auto;padding:12px 16px}
#st{font-size:28px;font-weight:700;margin:6px 0}#sub{color:var(--mut);min-height:22px}
.rec{color:#ff5a5a}.grid{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin:14px 0}
button{font-size:20px;padding:20px 8px;border:0;border-radius:12px;color:#fff;background:#333}
button:disabled{opacity:.25}.ok{background:var(--ok)}.bad{background:var(--bad)}.acc{background:var(--acc)}
.warn{background:var(--warn)}.wide{grid-column:1/3}#log{font-size:14px;color:var(--mut);max-height:40vh;overflow:auto}
#log .w{color:#f5b041}#voice{width:100%;margin-top:4px}small{color:var(--mut)}
</style></head><body><main>
<div id="st">连接中…</div><div id="sub"></div>
<button id="voice" class="acc" onclick="enableVoice()">🔊 点这里开启语音（手机需要先点一下）</button>
<div class="grid">
<button id="START" class="acc wide" onclick="cmd('START')">开始（对齐后自动录制）</button>
<button id="SAVE_OK" class="ok" onclick="cmd('SAVE_OK')">✔ 成功 保存</button>
<button id="SAVE_FAIL" class="bad" onclick="cmd('SAVE_FAIL')">✘ 失败 保存</button>
<button id="MARK" class="warn" onclick="cmd('MARK')">标记扰动</button>
<button id="DISCARD" onclick="if(confirm('丢弃这一条？'))cmd('DISCARD')">丢弃</button>
<button id="FORCE" onclick="cmd('FORCE')">跳过对齐直接录</button>
<button id="CANCEL" onclick="cmd('CANCEL')">取消对齐</button>
<button id="CAPTURE_HOME" class="wide" onclick="if(confirm('把机器人当前手臂姿态设为初始位置？（会丢弃当前这条）'))cmd('CAPTURE_HOME')">把当前姿态设为初始位置</button>
</div><div id="log"></div>
<small>这不是急停。紧急情况请用机器人遥控器 / 急停按钮。</small></main><script>
const T=new URLSearchParams(location.search).get('t')||'';let since=0,voice=false;
const NAMES={home_move:'回到初始位置…',home:'就绪',align:'对齐中',record:'● 录制中'};
const EN={home:['START','FORCE'],align:['CANCEL','FORCE'],record:['SAVE_OK','SAVE_FAIL','MARK','DISCARD','CAPTURE_HOME'],home_move:[]};
function enableVoice(){voice=true;speak('语音已开启');document.getElementById('voice').textContent='🔊 语音已开启';}
function speak(t){if(!voice||!window.speechSynthesis)return;const u=new SpeechSynthesisUtterance(t);u.lang='zh-CN';u.rate=1.15;speechSynthesis.speak(u);}
function beep(f){try{const c=new (window.AudioContext||window.webkitAudioContext)(),o=c.createOscillator();o.frequency.value=f;o.connect(c.destination);o.start();o.stop(c.currentTime+0.15);}catch(e){}}
async function cmd(c){if(navigator.vibrate)navigator.vibrate(40);
 await fetch('/api/cmd?t='+T,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({cmd:c})});}
async function poll(){try{const r=await fetch('/api/state?t='+T+'&since='+since);if(r.status==403){st.textContent='token 不对';return;}
 const j=await r.json(),s=j.status;st.textContent=(NAMES[s.state]||s.state)+(s.rec_s!=null?'  '+Math.round(s.rec_s)+' 秒':'');
 st.className=s.state=='record'?'rec':'';
 let sub=(s.state=='record'?'第 '+(s.episode+1)+' 条 · ':'')+'成功 '+s.n_ok+' · 失败 '+s.n_fail+' · 丢弃 '+s.n_discard;
 if(s.align)sub+='<br>左 '+s.align.l_cm+' cm / '+s.align.l_deg+'° · 右 '+s.align.r_cm+' cm / '+s.align.r_deg+'° (要 < '+s.align_tol_cm+' cm)';
 if(s.marks)sub+=' · 扰动标记 '+s.marks;sub+='<br>硬盘剩余 '+s.disk_free_gb+' GB'+(s.disk_error?' · <b style="color:#f5b041">'+s.disk_error+'</b>':'');document.getElementById('sub').innerHTML=sub;
 for(const b of ['START','FORCE','CANCEL','SAVE_OK','SAVE_FAIL','MARK','DISCARD','CAPTURE_HOME'])
   document.getElementById(b).disabled=!(EN[s.state]||[]).includes(b);
 for(const e of j.events){since=Math.max(since,e.id);const d=document.createElement('div');if(e.level=='warn')d.className='w';
   d.textContent=new Date(e.t*1000).toLocaleTimeString()+'  '+e.text;log.prepend(d);
   if(j.first)continue;if(e.text.startsWith('开始录制'))beep(880);speak(e.text);}
}catch(e){st.textContent='连接断开，重试中…';}setTimeout(poll,300);}
const st=document.getElementById('st'),log=document.getElementById('log');poll();
</script></body></html>"""


class RemoteServer:
    """Tiny HTTP remote: GET / (page), GET /api/state, POST /api/cmd. Token-protected via ?t=."""
    def __init__(self, session, port=8090, token=None):
        self.session, self.port, self.token = session, port, token or remote_token()
        sess, tok = session, self.token

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _ok_token(self, q):
                if q.get("t", [""])[0] != tok:
                    self.send_response(403)
                    self.end_headers()
                    return False
                return True

            def _json(self, obj):
                body = json.dumps(obj, ensure_ascii=False).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                u = urlparse(self.path)
                q = parse_qs(u.query)
                if u.path == "/":
                    body = _PAGE.encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                elif u.path == "/api/state":
                    if not self._ok_token(q):
                        return
                    since = int(q.get("since", ["0"])[0] or 0)
                    with sess.lock:
                        ev = [e for e in sess.events if e["id"] > since]
                    # first poll: show history but do not speak it
                    self._json({"status": sess.status(), "events": ev, "first": since == 0})
                else:
                    self.send_response(404)
                    self.end_headers()

            def do_POST(self):
                u = urlparse(self.path)
                if u.path != "/api/cmd" or not self._ok_token(parse_qs(u.query)):
                    if u.path != "/api/cmd":
                        self.send_response(404)
                        self.end_headers()
                    return
                n = int(self.headers.get("Content-Length", 0))
                try:
                    c = json.loads(self.rfile.read(n) or b"{}").get("cmd", "")
                except ValueError:
                    c = ""
                if c in CMDS:
                    sess.push(c)
                    self._json({"ok": True})
                else:
                    self._json({"ok": False, "error": f"unknown cmd {c!r}"})

        self.httpd = ThreadingHTTPServer(("0.0.0.0", port), H)
        self.httpd.daemon_threads = True
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def start(self):
        self.thread.start()
        logger_mp.info(f"[collect] web remote on :{self.port}  ->  open  http://<parklab>:{self.port}/?t={self.token}  "
                       f"(via h2_real/pico_tunnel.sh; FCCLab WiFi: http://10.1.100.29:{self.port}/?t={self.token})")

    def stop(self):
        self.httpd.shutdown()
