"""PC2 side of the Sharpa tactile stream (Thor thor_sharpa_hand_server.py --tactile, TCP :47011).

Keeps the newest frame per hand; reconnects forever. Wire format: h2_real/tactile_wire.py.
"""
import os
import socket
import sys
import threading
import time

import logging_mp
logger_mp = logging_mp.getLogger(__name__)

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "h2_real"))
import tactile_wire as tw  # noqa: E402


class TactileClient:
    def __init__(self, host, port=47011):
        self.addr = (host, port)
        self.lock = threading.Lock()
        self.latest = {}                 # side -> {"t", "seq", "t_recv", "ch": {ch: {name: ndarray}}}
        self.n = 0
        self.connected = False
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        warned = False
        while True:
            try:
                s = socket.create_connection(self.addr, timeout=2.0)
                s.settimeout(2.0)
                self.connected, warned = True, False
                logger_mp.info(f"[tactile] connected to {self.addr[0]}:{self.addr[1]}")
                while True:
                    header, arrays = tw.recv_message(s)
                    with self.lock:
                        self.latest[header["side"]] = {"t": header["t"], "seq": header["seq"],
                                                       "t_recv": time.time(), "ch": arrays}
                        self.n += 1
            except (OSError, ConnectionError, ValueError) as e:
                if self.connected or not warned:
                    logger_mp.warning(f"[tactile] no stream from {self.addr[0]}:{self.addr[1]} ({e}); retrying")
                    warned = True
                self.connected = False
                time.sleep(1.0)

    def snapshot(self):
        """-> (meta, arrays): meta = {side: {t, seq, age}} for data.json, arrays = {"left_ch5_f6": ndarray, ...} for the npz."""
        now = time.time()
        with self.lock:
            latest = dict(self.latest)
        meta, arrays = {}, {}
        for side, fr in latest.items():
            meta[side] = {"t": fr["t"], "seq": fr["seq"], "age": round(now - fr["t_recv"], 4)}
            for ch, fields in fr["ch"].items():
                for name, a in fields.items():
                    arrays[f"{side}_ch{ch}_{name}"] = a
        return meta, arrays

    def stale(self, max_age=0.5):
        now = time.time()
        with self.lock:
            return not self.latest or any(now - fr["t_recv"] > max_age for fr in self.latest.values())
