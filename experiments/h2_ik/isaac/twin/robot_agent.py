"""Robot-side agent for the H2 digital-twin run (stdlib only): receives GO, runs one action, sends DONE.

It connects to mission.py over TCP. In the real setup this connection goes through the 5G link (bind the
UE address with --src 10.45.0.2, mission on GB300 at 10.45.0.1), so GO/DONE see the same channel as the
robot's own traffic, like random access: the robot side announces itself (hello / DONE) and the network
side answers (GO).

How an action ends (DONE), pick one:
  --mode enter                 operator presses Enter when the real robot is done and back at the home pose
  --mode auto --auto_done 20   after N seconds (testing without a robot)
  --mode cmd --cmd "python run_task.py --action {action} --station {station} --channel {channel}"
                               DONE when the command exits (e.g. the VLA episode runner)

  python3 robot_agent.py --mission 10.45.0.1:47030 --src 10.45.0.2 --mode enter
"""
import argparse
import json
import shlex
import socket
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import twin_proto as tp  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--mission", default=f"127.0.0.1:{tp.PORT_AGENT}")
ap.add_argument("--src", default="", help="source IP to bind (the UE address puts the link on 5G)")
ap.add_argument("--mode", choices=("enter", "auto", "cmd"), default="enter")
ap.add_argument("--auto_done", type=float, default=10.0)
ap.add_argument("--cmd", default="")
args = ap.parse_args()


def log(*a):
    print(f"[agent {time.strftime('%H:%M:%S')}]", *a, flush=True)


def connect():
    host, port = tp.addr(args.mission)
    while True:
        try:
            s = socket.create_connection((host, port), timeout=5.0,
                                         source_address=(args.src, 0) if args.src else None)
            s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            s.settimeout(None)
            return s
        except OSError as e:
            log(f"mission {host}:{port} not reachable ({e}), retrying")
            time.sleep(2.0)


def lines(sock):
    buf = b""
    while True:
        data = sock.recv(65536)
        if not data:
            return
        buf += data
        while b"\n" in buf:
            line, buf = buf.split(b"\n", 1)
            yield json.loads(line)


def run_action(m):
    k, st, ch = m["action"], m["station"], m["channel"]
    log(f"GO action {k} at {st}, channel {ch}")
    t0 = time.time()
    if args.mode == "enter":
        input(f"  >>> run action {k} on the real robot, return the arms to home, then press Enter ")
    elif args.mode == "auto":
        time.sleep(args.auto_done)
    else:
        cmd = args.cmd.format(action=k, station=st, channel=ch)
        rc = subprocess.call(shlex.split(cmd))
        log(f"action command exited with {rc}")
    return time.time() - t0


def main():
    s = connect()
    send = lambda m: s.sendall((json.dumps(m) + "\n").encode())  # noqa: E731
    send(dict(msg="hello", mode=args.mode, src=args.src or None, t=time.time()))
    log(f"connected to {args.mission}, waiting for GO")
    it = lines(s)
    for m in it:
        if m.get("msg") == "go":
            send(dict(msg="go_ack", action=m["action"], t=time.time()))
            dur = run_action(m)
            t_done = time.time()
            send(dict(msg="done", action=m["action"], action_s=round(dur, 2), t=t_done))
            ack = next(it, None)
            if ack and ack.get("msg") == "done_ack":
                log(f"DONE action {m['action']} acknowledged, round trip {1e3 * (time.time() - t_done):.1f} ms")
        elif m.get("msg") == "finished":
            log("mission finished")
            return


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
