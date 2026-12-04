"""Mission controller for the H2 digital-twin run (stdlib only). Meant to run on GB300 next to the VLA.

For each action in stations.json ("actions": 1 off @P1, 2 sionna @P1, 3 sionna @P2, 4 sionna @P3):
  1. set the channel mode for what comes next (UDP -> Sionna bridge :47021)
  2. if the twin is not at the action's station: goto -> wait for "arrived" (twin walks, then mirrors)
  3. GO   -> robot agent (TCP :47030, over the 5G link; the agent acks so GO's round trip is logged)
  4. wait for DONE from the agent (the real robot finished and is back at the home pose)
The channel is switched only between actions: off for the first walk and action 1, then Sionna.

  python3 mission.py --twin 10.1.100.29                 # twin on the PC, agent connects over 5G
  python3 mission.py --twin 127.0.0.1 --agent_port 47030  # everything local (testing)
Log: logs/mission_<time>.jsonl, summary printed at the end.
"""
import argparse
import json
import select
import socket
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import twin_proto as tp  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--stations", default=str(tp.STATIONS_JSON))
ap.add_argument("--twin", default="127.0.0.1", help="host running h2_twin.py (its command port is --twin_port)")
ap.add_argument("--twin_port", type=int, default=tp.PORT_TWIN_CMD)
ap.add_argument("--evt_port", type=int, default=tp.PORT_MISSION_EVT, help="twin events arrive here")
ap.add_argument("--agent_port", type=int, default=tp.PORT_AGENT, help="TCP port the robot agent connects to")
ap.add_argument("--channel_to", default=f"127.0.0.1:{tp.PORT_CHANNEL}", help="Sionna bridge channel-mode port")
ap.add_argument("--walk_timeout", type=float, default=120.0)
ap.add_argument("--action_timeout", type=float, default=900.0)
ap.add_argument("--actions", default="", help="subset, e.g. 1,2 (default: all)")
ap.add_argument("--log", default="")
args = ap.parse_args()

stations = tp.load_stations(args.stations)
actions = stations["actions"]
if args.actions:
    keep = {int(a) for a in args.actions.split(",")}
    actions = [a for a in actions if a["id"] in keep]
twin_to = (args.twin, args.twin_port)
channel_to = tp.addr(args.channel_to)
udp = tp.Udp(args.evt_port)
log_path = Path(args.log) if args.log else HERE / "logs" / time.strftime("mission_%Y%m%d_%H%M%S.jsonl")
log_path.parent.mkdir(parents=True, exist_ok=True)
log = log_path.open("w")


def note(kind, **kw):
    rec = dict(t=time.time(), kind=kind, **kw)
    log.write(json.dumps(rec) + "\n")
    log.flush()
    print(f"[mission {time.strftime('%H:%M:%S')}] {kind} {json.dumps(kw)}", flush=True)
    return rec


class Agent:
    """One TCP connection from robot_agent.py, newline-delimited JSON."""

    def __init__(self, port):
        self.srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.srv.bind(("0.0.0.0", port))
        self.srv.listen(1)
        self.conn, self.buf = None, b""

    def wait_hello(self):
        note("wait_agent", port=args.agent_port)
        while True:
            self.conn, a = self.srv.accept()
            self.conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            m = self.recv(timeout=10.0)
            if m and m.get("msg") == "hello":
                note("agent_hello", peer=f"{a[0]}:{a[1]}", info=m)
                return
            self.conn.close()

    def send(self, m):
        self.conn.sendall((json.dumps(m) + "\n").encode())

    def recv(self, timeout):
        end = time.time() + timeout
        while b"\n" not in self.buf:
            left = end - time.time()
            if left <= 0:
                return None
            r, _, _ = select.select([self.conn], [], [], min(left, 0.5))
            if r:
                data = self.conn.recv(65536)
                if not data:
                    raise ConnectionError("robot agent disconnected")
                self.buf += data
        line, self.buf = self.buf.split(b"\n", 1)
        return json.loads(line)


def twin_cmd(m):
    udp.send(m, twin_to)
    note("twin_cmd", **m)


def wait_twin(evts, timeout):
    """Wait for one of evts from the twin; 'fell' and 'error' always end the wait."""
    end = time.time() + timeout
    while time.time() < end:
        for m, _ in udp.recv_all():
            if m.get("evt") in ("left", "align_timeout", "joints_stale"):
                note("twin_" + m["evt"], **{k: m[k] for k in ("x", "y", "sim_t", "to", "age") if k in m})
            if m.get("evt") in set(evts) | {"fell", "error"}:
                return m
        time.sleep(0.01)
    return None


def set_channel(mode, action, station):
    udp.send(dict(channel=mode, action=action, station=station, t=time.time()), channel_to)
    note("channel", mode=mode, action=action, station=station)


def main():
    note("start", actions=[a["id"] for a in actions], twin=f"{twin_to[0]}:{twin_to[1]}")
    # twin up?
    while True:
        twin_cmd({"cmd": "status"})
        st = wait_twin(["status", "ready"], 2.0)
        if st:
            note("twin_status", station=st["station"], mode=st["mode"], x=st["x"], y=st["y"])
            break
    agent = Agent(args.agent_port)
    agent.wait_hello()
    here = st["station"]
    summary = []
    for a in actions:
        k, station, channel = a["id"], a["station"], a["channel"]
        set_channel(channel, k, station)
        row = dict(action=k, station=station, channel=channel)
        if here != station:
            t0 = time.time()
            twin_cmd({"cmd": "goto", "station": station})
            m = wait_twin(["arrived"], args.walk_timeout)
            if not m or m["evt"] != "arrived":
                note("abort", why=m["evt"] if m else "walk timeout", action=k)
                break
            here = station
            row.update(walk_s=round(time.time() - t0, 1), pos_err=m.get("pos_err"))
            note("arrived", station=station, walk_s=row["walk_s"], pos_err=m.get("pos_err"))
            time.sleep(0.6)  # twin ramps its arms onto the real joints (0.5 s) before GO
        t_go = time.time()
        agent.send(dict(msg="go", action=k, station=station, channel=channel, t=t_go))
        ack = agent.recv(timeout=10.0)
        row["go_rtt_ms"] = round((time.time() - t_go) * 1e3, 1) if ack and ack.get("msg") == "go_ack" else None
        note("go", action=k, rtt_ms=row["go_rtt_ms"])
        done = None
        end = time.time() + args.action_timeout
        while time.time() < end:
            m = agent.recv(timeout=1.0)
            if m and m.get("msg") == "done" and m.get("action") == k:
                agent.send(dict(msg="done_ack", action=k))
                done = m
                break
        if not done:
            note("abort", why="no DONE", action=k)
            break
        row["action_s"] = round(time.time() - t_go, 1)
        note("done", action=k, action_s=row["action_s"], agent=done)
        summary.append(row)
    agent.send(dict(msg="finished"))
    set_channel("off", None, here)
    note("summary", rows=summary)
    print("\n action station channel  walk_s pos_err go_rtt_ms action_s")
    for r in summary:
        print(f" {r['action']:>6} {r['station']:>7} {r['channel']:>7} {str(r.get('walk_s', '-')):>7} "
              f"{str(r.get('pos_err', '-')):>7} {str(r['go_rtt_ms']):>9} {r['action_s']:>8}")
    print(f"log: {log_path}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        note("interrupted")
    finally:
        log.close()
