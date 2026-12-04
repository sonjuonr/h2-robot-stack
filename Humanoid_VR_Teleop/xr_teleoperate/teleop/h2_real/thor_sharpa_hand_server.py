#!/usr/bin/env python3
"""Real Sharpa Wave hands for H2 teleop: one grasp scalar per hand over UDP -> SDK position targets.

Runs on the Thor (the verified SDK 5.1.0 install in ~/sharpa-hands):
    cd ~/sharpa-hands/scripts && bash sharpa-python.sh ~/h2_teleop/thor_sharpa_hand_server.py [--dry-run]

Protocol (UDP, port 47010):
  PC2 -> Thor  {"seq": int, "left": g, "right": g, "hold": bool}  g in [0, 1]: 0 = open, 1 = SHARPA_CLOSE
                hold=true latches measured-pose hold until explicit resume=true or server restart
  Thor -> PC2  {"t", "seq", "hands": {side: {"q": [22 rad], "target": [22 rad], "enabled": bool}},
                "warnings": [...]}                         sent to the last command sender

Tactile (--tactile): fingertip tactile frames of both hands are polled at --tactile-hz and streamed over TCP
:47011 to whoever connects (PC2 teleop --tactile), format in tactile_wire.py. Needs the firmware's tactile
destination addresses on the Thor first (sudo, see RUNBOOK): 192.168.123.240 on eth10, 192.168.124.240 on eth11.
Tactile is sensor acquisition only; it never enables motors (checked after the tactile start).

Safety behaviour:
  - Refuses to start unless each hand is disabled, in POSITION mode, SDK control source, with fresh
    feedback and no error-level fault. Warnings (e.g. JOINT_LIMIT_EXCEEDED on relaxed fingers) are logged.
  - Motors are enabled only when the first command arrives, seeded at the measured pose (no jump).
  - Targets lie on the open->SHARPA_CLOSE line (the guide's tested conservative close pose) and every
    joint is rate limited to --max-joint-vel. Speed/current coefficients are capped, collision protection on.
  - No command for --cmd-timeout: hold the current target (do not drop a held bottle).
  - The ACT runner's hold=true packet freezes at measured position while leaving motors enabled.
  - Error-level fault or feedback older than 0.3 s: disable and exit.
  - Exit (Ctrl-C, SIGTERM, SIGHUP, error): restore previous coefficients, then disable motors LAST and
    verify, since restoring settings can re-enable the hand on this installation. Disabled fingers relax.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import signal
import socket
import subprocess
import sys
import threading
import time

import numpy as np

HANDS = {"right": "C755983AC757", "left": "C65C903AC65F"}   # serials, see ~/Downloads/H2_Sharpa_Hands_Guide.md
NUM_JOINTS = 22
# Conservative curled pose from the hands guide, tested on both hands (degrees, SDK joint order).
SHARPA_CLOSE = np.radians([50, 0, 45, 0, 50,
                           70, 0, 80, 60,
                           70, 0, 80, 60,
                           70, 0, 80, 60,
                           10, 70, 0, 80, 60])
STALE_FEEDBACK_S = 0.3
HOT_WARNINGS = {"ERROR_TEMP_HOT", "ERROR_TEMP_VERY_HOT"}    # warnings we still stop on


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def severity(code_value: int) -> str:
    low = code_value & 0xFF                                  # SDK: 0x01-0x3F warning, 0x40-0x7F error, 0x80+ critical
    return "warning" if low < 0x40 else ("error" if low < 0x80 else "critical")


def faults_of(wave):
    out = []
    for code, joints in wave.get_fault_code().items():
        name, value = str(getattr(code, "name", code)), int(getattr(code, "value", 0))
        if value == 0:
            continue
        out.append((name, value, list(joints)))
    return out


class Hand:
    def __init__(self, sharpa, manager, config, side, serial):
        self.side, self.serial, self.sharpa = side, serial, sharpa
        infos = [i for i in manager.get_all_devices() if str(i.sn) == serial]
        if len(infos) != 1:
            raise RuntimeError(f"{side}: serial {serial} not discovered exactly once")
        info = infos[0]
        want_side = sharpa.HandSide.RIGHT if side == "right" else sharpa.HandSide.LEFT
        if info.device_type != sharpa.DeviceType.HAND or info.hand_side != want_side:
            raise RuntimeError(f"{side}: serial {serial} does not advertise as a {side} HAND")
        self.wave = manager.connect(serial, config)
        self.enabled = False
        self.saved = None
        self.target = None
        self.last_key, self.last_change = None, time.monotonic()

    def check(self, err, what):
        if int(err.code) != 0:
            raise RuntimeError(f"{self.side}: {what} failed: {err.message}")

    def read_q(self):
        s = self.wave.get_states()
        key = (s.timestamp, s.host_recv_time_us, s.sequence)
        now = time.monotonic()
        if key != self.last_key:
            self.last_key, self.last_change = key, now
        q = np.asarray(s.angles, dtype=float)
        if q.shape != (NUM_JOINTS,) or not np.all(np.isfinite(q)):
            raise RuntimeError(f"{self.side}: invalid joint feedback")
        return q, now - self.last_change

    def preflight(self):
        err, enabled = self.wave.get_enable_state(); self.check(err, "get_enable_state")
        if enabled:
            raise RuntimeError(f"{self.side}: motors already enabled; another controller may own this hand")
        err, mode = self.wave.get_control_mode(); self.check(err, "get_control_mode")
        if mode != self.sharpa.ControlMode.POSITION:
            raise RuntimeError(f"{self.side}: control mode {mode} != POSITION (not changed here: it can enable motors)")
        err, src = self.wave.get_control_source(); self.check(err, "get_control_source")
        if src != self.sharpa.ControlSource.SDK:
            raise RuntimeError(f"{self.side}: control source {src} != SDK")
        time.sleep(0.1)
        _, age = self.read_q()
        if age > STALE_FEEDBACK_S:
            raise RuntimeError(f"{self.side}: joint feedback is stale")
        for name, value, joints in faults_of(self.wave):
            sev = severity(value)
            if sev != "warning" or name in HOT_WARNINGS:
                raise RuntimeError(f"{self.side}: {sev} fault {name} on joints {joints}")
            log(f"{self.side}: warning {name} on joints {joints} (tolerated)")

    def enable(self, speed, current):
        q, _ = self.read_q()
        e1, sp = self.wave.get_speed_coeff(); e2, cu = self.wave.get_current_coeff()
        self.check(e1, "get_speed_coeff"); self.check(e2, "get_current_coeff")
        self.saved = (sp, cu, self.wave.is_collision_protection_enabled())
        self.check(self.wave.set_speed_coeff(speed), "set_speed_coeff")
        self.check(self.wave.set_current_coeff(current), "set_current_coeff")
        self.check(self.wave.enable_collision_protection(True), "enable_collision_protection")
        self.target = q.copy()
        self.check(self.wave.set_joint_position(self.target.tolist(), True), "seed set_joint_position")
        self.check(self.wave.set_enable_state(True), "set_enable_state(True)")
        self.enabled = True                                  # from here on, shutdown must disable
        deadline = time.monotonic() + 0.5
        while time.monotonic() < deadline:
            err, on = self.wave.get_enable_state()
            if int(err.code) == 0 and on:
                log(f"{self.side}: enabled (speed {speed}, current {current}, seeded at measured pose)")
                return
            time.sleep(0.02)
        raise RuntimeError(f"{self.side}: enable not confirmed")

    def step(self, grasp, max_step):
        goal = grasp * SHARPA_CLOSE
        self.target = self.target + np.clip(goal - self.target, -max_step, max_step)
        self.check(self.wave.set_joint_position(self.target.tolist(), True), "set_joint_position")

    def shutdown(self):
        if self.saved is not None:
            sp, cu, coll = self.saved
            for fn, arg in ((self.wave.set_speed_coeff, sp), (self.wave.set_current_coeff, cu),
                            (self.wave.enable_collision_protection, coll)):
                try:
                    fn(arg)
                except Exception as e:
                    log(f"{self.side}: restore setting failed: {e}")
        if self.enabled or self.saved is not None:
            for _ in range(3):                               # disable LAST, then verify
                try:
                    self.wave.set_enable_state(False)
                    time.sleep(0.15)
                    err, on = self.wave.get_enable_state()
                    if int(err.code) == 0 and not on:
                        log(f"{self.side}: motors disabled (verified)")
                        break
                except Exception as e:
                    log(f"{self.side}: disable attempt failed: {e}")
            else:
                log(f"{self.side}: !!! could NOT verify motor disable - use the robot's physical controls")


class TactileStreamer:
    """Polls fetch_tactile_frame for each hand's channels and sends tactile_wire messages to TCP clients."""
    def __init__(self, hands, port, hz, raw):
        import tactile_wire as tw
        self.tw, self.hands, self.hz, self.raw = tw, hands, hz, raw
        self.clients, self.lock, self.stop = [], threading.Lock(), False
        self.srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.srv.bind(("0.0.0.0", port))
        self.srv.listen(4)
        self.srv.settimeout(0.5)
        self.seq, self.errors, self.empty = 0, 0, {}
        threading.Thread(target=self._accept, daemon=True).start()
        threading.Thread(target=self._loop, daemon=True).start()
        log(f"tactile: streaming channels {[(s, tw.CHANNELS[s]) for s in hands]} at {hz} Hz on tcp :{port}"
            f"{' (with RAW)' if raw else ''}")

    def _accept(self):
        while not self.stop:
            try:
                c, addr = self.srv.accept()
            except socket.timeout:
                continue
            c.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            with self.lock:
                self.clients.append(c)
            log(f"tactile: client {addr} connected")

    def _loop(self):
        dt = 1.0 / self.hz
        while not self.stop:
            t0 = time.monotonic()
            for side, h in self.hands.items():
                arrays = {}
                for ch in self.tw.CHANNELS[side]:
                    try:
                        f = self.tw.frame_fields(h.wave.fetch_tactile_frame(ch), raw=self.raw)
                    except Exception as e:
                        self.errors += 1
                        if self.errors in (1, 10, 100) or self.errors % 1000 == 0:
                            log(f"tactile: fetch {side} ch{ch} failed ({self.errors}x): {e}")
                        continue
                    if f:
                        arrays[ch] = f
                    else:
                        self.empty[ch] = self.empty.get(ch, 0) + 1
                        if self.empty[ch] in (30, 3000):
                            log(f"tactile: {side} ch{ch} returns no data ({self.empty[ch]}x) - receiver alias / tactile start?")
                if not arrays:
                    continue
                self.seq += 1
                msg = self.tw.encode({"t": time.time(), "seq": self.seq, "side": side}, arrays)
                with self.lock:
                    for c in list(self.clients):
                        try:
                            c.sendall(msg)
                        except OSError:
                            self.clients.remove(c)
                            c.close()
                            log("tactile: client dropped")
            time.sleep(max(0.0, dt - (time.monotonic() - t0)))

    def close(self):
        self.stop = True
        with self.lock:
            for c in self.clients:
                c.close()
        self.srv.close()


def check_tactile_aliases(sides):
    want = {"right": "192.168.123.240", "left": "192.168.124.240"}
    try:
        have = subprocess.run(["ip", "-4", "-o", "addr"], capture_output=True, text=True, timeout=3).stdout
    except Exception:
        return
    for s in sides:
        if want[s] + "/" not in have:
            log(f"tactile: WARNING {want[s]} is not configured on this host - the {s} hand's tactile stream "
                f"cannot be received (RUNBOOK: temporary sudo ip addr add)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hands", choices=("both", "left", "right"), default="both")
    ap.add_argument("--port", type=int, default=47010)
    ap.add_argument("--bind", default="0.0.0.0")
    ap.add_argument("--rate", type=float, default=100.0, help="SDK command rate (Hz)")
    ap.add_argument("--state-hz", type=float, default=50.0, help="state reply rate (Hz)")
    ap.add_argument("--max-joint-vel", type=float, default=2.0, help="per-joint target rate limit (rad/s)")
    ap.add_argument("--speed-coeff", type=float, default=0.3)
    ap.add_argument("--current-coeff", type=float, default=0.3, help="caps grip force; guide tested 0.3")
    ap.add_argument("--cmd-timeout", type=float, default=0.3, help="hold pose if no command for this long (s)")
    ap.add_argument("--dry-run", action="store_true", help="connect and stream state, never enable motors")
    ap.add_argument("--tactile", action="store_true", help="enable the tactile pipeline and stream it on --tactile-port")
    ap.add_argument("--tactile-port", type=int, default=47011)
    ap.add_argument("--tactile-hz", type=float, default=30.0)
    ap.add_argument("--tactile-raw", action="store_true", help="also stream RAW fingertip images (large)")
    ap.add_argument("--no-tactile-start", action="store_true", help="do not call wave.start() (if the probe shows it is not needed)")
    ap.add_argument("--helpers", default=os.path.expanduser("~/sharpa-hands/scripts"),
                    help="dir with sharpa_discovery_only.py (shared SDK lock)")
    args = ap.parse_args()
    if not (0 < args.speed_coeff <= 0.5 and 0 < args.current_coeff <= 0.6 and 0 < args.max_joint_vel <= 6):
        ap.error("coefficient / velocity outside the conservative range")

    sys.path.insert(0, args.helpers)
    from sharpa_discovery_only import SdkLease               # refuses if another SDK receiver is running
    import sharpa

    stop = {"flag": False}
    def on_signal(sig, _f):
        stop["flag"] = True
    for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(s, on_signal)

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind((args.bind, args.port))
    sock.setblocking(False)

    sides = ["left", "right"] if args.hands == "both" else [args.hands]
    hands, peer, last_seq, last_cmd_t = {}, None, -1, None
    grasp = {s: 0.0 for s in sides}
    hold_mode, freeze_pending = False, False
    rc = 0
    with SdkLease():
        config = sharpa.SharpaWaveConfig()
        config.disable_tactile = not args.tactile
        config.disable_sync_time = True
        manager = sharpa.SharpaWaveManager.get_instance()
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and not set(HANDS[s] for s in sides) <= {str(i.sn) for i in manager.get_all_devices()}:
            time.sleep(0.1)
        try:
            for s in sides:
                hands[s] = Hand(sharpa, manager, config, s, HANDS[s])
            for h in hands.values():
                h.preflight()
            streamer = None
            if args.tactile:
                check_tactile_aliases(sides)
                for s, h in hands.items():
                    if not args.no_tactile_start:
                        r = h.wave.start()                   # vendor lifecycle / tactile pipeline (not motor enable)
                        log(f"{s}: tactile start -> {r}")
                    err, on = h.wave.get_enable_state()
                    h.check(err, "get_enable_state")
                    if on:
                        raise RuntimeError(f"{s}: motors enabled after tactile start - stopping")
                streamer = TactileStreamer(hands, args.tactile_port, args.tactile_hz, args.tactile_raw)
            log(f"ready on udp {args.bind}:{args.port}, hands {sides}{' (DRY RUN: motors stay disabled)' if args.dry_run else ''}; waiting for commands")
            dt, max_step = 1.0 / args.rate, args.max_joint_vel / args.rate
            next_state, next_fault, timed_out, warnings = 0.0, 0.0, False, []
            while not stop["flag"]:
                t0 = time.monotonic()
                while True:                                  # drain all pending commands, keep the newest
                    try:
                        data, addr = sock.recvfrom(4096)
                    except BlockingIOError:
                        break
                    try:
                        msg = json.loads(data)
                        seq = int(msg.get("seq", 0))
                        if seq <= last_seq and peer == addr and last_cmd_t is not None and t0 - last_cmd_t < args.cmd_timeout:
                            continue  # do not let an older UDP grasp packet undo a latched hold
                        hold_requested = bool(msg.get("hold", False))
                        if hold_requested and not hold_mode:
                            freeze_pending = True
                        if hold_requested:
                            hold_mode = True
                        elif msg.get("resume") is True:
                            hold_mode = False
                        for s in sides:
                            g = msg.get(s)
                            if g is not None and math.isfinite(float(g)):
                                grasp[s] = float(np.clip(float(g), 0.0, 1.0))
                        peer, last_seq, last_cmd_t = addr, seq, t0
                    except (ValueError, TypeError) as e:
                        log(f"bad packet from {addr}: {e}")
                fresh = last_cmd_t is not None and t0 - last_cmd_t < args.cmd_timeout
                if last_cmd_t is not None and fresh == timed_out:
                    timed_out = not fresh
                    log("command stream lost: holding pose" if timed_out else "command stream resumed")

                qs = {}
                for s, h in hands.items():
                    q, age = h.read_q()
                    if age > STALE_FEEDBACK_S:
                        raise RuntimeError(f"{s}: feedback stale for {age:.2f}s")
                    qs[s] = q
                    if args.dry_run:
                        continue
                    if fresh and not h.enabled:
                        h.enable(args.speed_coeff, args.current_coeff)
                    if h.enabled and freeze_pending:
                        h.target = q.copy()
                        h.check(h.wave.set_joint_position(h.target.tolist(), True), "freeze at measured pose")
                    elif h.enabled and fresh and not hold_mode:  # stale stream: keep last target
                        h.step(grasp[s], max_step)
                freeze_pending = False

                if t0 >= next_fault:                         # faults at 10 Hz
                    next_fault, warnings = t0 + 0.1, []
                    for s, h in hands.items():
                        for name, value, joints in faults_of(h.wave):
                            if severity(value) != "warning" or name in HOT_WARNINGS:
                                raise RuntimeError(f"{s}: {severity(value)} fault {name} on joints {joints}")
                            warnings.append(f"{s}:{name}:{joints}")

                if peer is not None and t0 >= next_state:
                    next_state = t0 + 1.0 / args.state_hz
                    reply = {"t": time.time(), "seq": last_seq, "features": ["hold_measured"], "hold": hold_mode,
                             "warnings": warnings, "hands": {
                        s: {"q": qs[s].tolist(), "enabled": h.enabled,
                            "target": (h.target if h.target is not None else grasp[s] * SHARPA_CLOSE).tolist()}
                        for s, h in hands.items()}}
                    try:
                        sock.sendto(json.dumps(reply).encode(), peer)
                    except OSError:
                        pass
                time.sleep(max(0.0, dt - (time.monotonic() - t0)))
        except Exception as e:
            log(f"STOPPING: {e}")
            rc = 1
        finally:
            if args.tactile and "streamer" in locals() and streamer is not None:
                streamer.close()
            for h in hands.values():
                h.shutdown()
            for h in hands.values():
                try:
                    manager.disconnect(h.serial)
                except Exception:
                    pass
    log("exit")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
