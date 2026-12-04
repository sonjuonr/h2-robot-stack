"""Stream frames to the XRoboToolkit app on a PICO headset (Remote Vision).

Protocol (from XRoboToolkit-Orin-Video-Sender, which the app's ZEDMINI source talks to):
  1. The headset connects to us on TCP --listen (13579) and sends OPEN_CAMERA:
     [u32 BE body len][i32 LE cmd len]["OPEN_CAMERA"][i32 LE data len][data]
     data = CA FE 01, 7 x i32 LE (width, height, fps, bitrate, mvhevc, renderMode, port),
            u8-len string camera ("ZED"), u8-len string ip (the headset).
  2. We connect to the headset at ip:port (12345) and send H.264 access units,
     each prefixed with a u32 BE length.
For USB (adb), pass connect_host="127.0.0.1" and run on the PC:
    adb reverse tcp:13579 tcp:13579 ; adb forward tcp:12345 tcp:12345
and in the app pick ZEDMINI -> Listen -> 127.0.0.1.

The ZEDMINI source expects side-by-side stereo, 2560x720 (two 1280x720 eyes).
No Isaac imports here; usable standalone (python pico_video.py --test).
"""
import socket
import struct
import subprocess
import threading
import time

import numpy as np


def _ffmpeg_exe():
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        return "ffmpeg"


def parse_open_camera(data):
    if len(data) < 31 or data[0] != 0xCA or data[1] != 0xFE or data[2] != 1:
        raise ValueError("bad OPEN_CAMERA payload")
    w, h, fps, bitrate, mvhevc, render_mode, port = struct.unpack_from("<7i", data, 3)
    off = 31
    strings = []
    for _ in range(2):
        n = data[off]
        strings.append(bytes(data[off + 1:off + 1 + n]).decode(errors="replace"))
        off += 1 + n
    return {"width": w, "height": h, "fps": fps, "bitrate": bitrate, "port": port,
            "camera": strings[0], "ip": strings[1]}


def _recv_exact(sock, n):
    buf = b""
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("closed")
        buf += chunk
    return buf


class PicoVideoServer:
    def __init__(self, width=2560, height=720, fps=30, listen_port=13579, connect_host=None,
                 bitrate=6_000_000, log=print):
        self.w, self.h, self.fps = width, height, fps
        self.listen_port, self.connect_host, self.bitrate = listen_port, connect_host, bitrate
        self.log = log
        self._frame = None
        self._frame_lock = threading.Lock()
        self._stream_stop = threading.Event()
        self._stream_thread = None
        self.streaming = False
        self.frames_sent = 0

    # ---- public
    def start(self):
        threading.Thread(target=self._control_loop, daemon=True).start()
        self.log(f"[pico-video] waiting for XRoboToolkit Listen on TCP :{self.listen_port}")

    def push(self, rgb):
        """Latest HxWx3 uint8 frame (any thread). Dropped if nobody is watching."""
        if self.streaming:
            with self._frame_lock:
                self._frame = rgb

    # ---- control channel (headset -> us)
    def _control_loop(self):
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("0.0.0.0", self.listen_port))
        srv.listen(1)
        while True:
            conn, addr = srv.accept()
            self.log(f"[pico-video] control connection from {addr[0]}")
            try:
                while True:
                    body = _recv_exact(conn, struct.unpack(">I", _recv_exact(conn, 4))[0])
                    clen = struct.unpack_from("<i", body, 0)[0]
                    cmd = body[4:4 + clen].split(b"\0")[0].decode(errors="replace")
                    dlen = struct.unpack_from("<i", body, 4 + clen)[0]
                    data = body[8 + clen:8 + clen + dlen]
                    if cmd == "OPEN_CAMERA":
                        cfg = parse_open_camera(data)
                        self.log(f"[pico-video] OPEN_CAMERA {cfg}")
                        self._start_stream(cfg)
                    elif cmd == "CLOSE_CAMERA":
                        self.log("[pico-video] CLOSE_CAMERA")
                        self._stop_stream()
                    else:
                        self.log(f"[pico-video] ignoring command {cmd!r}")
            except (ConnectionError, OSError, ValueError, struct.error) as e:
                self.log(f"[pico-video] control connection ended ({e})")
            finally:
                conn.close()
                self._stop_stream()

    # ---- video channel (us -> headset)
    def _start_stream(self, cfg):
        self._stop_stream()
        if (cfg["width"], cfg["height"]) != (self.w, self.h):
            self.log(f"[pico-video] note: headset asked {cfg['width']}x{cfg['height']}, sending {self.w}x{self.h}")
        host = self.connect_host or cfg["ip"]
        self._stream_stop.clear()
        self._stream_thread = threading.Thread(target=self._stream, args=(host, cfg["port"]), daemon=True)
        self._stream_thread.start()

    def _stop_stream(self):
        self._stream_stop.set()
        if self._stream_thread is not None:
            self._stream_thread.join(timeout=3)
            self._stream_thread = None
        self.streaming = False

    def _stream(self, host, port):
        sock = None
        for _ in range(20):
            try:
                sock = socket.create_connection((host, port), timeout=2)
                break
            except OSError:
                if self._stream_stop.wait(0.5):
                    return
        if sock is None:
            self.log(f"[pico-video] could not connect to headset {host}:{port}")
            return
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.log(f"[pico-video] streaming {self.w}x{self.h}@{self.fps} to {host}:{port}")
        enc = subprocess.Popen(
            [_ffmpeg_exe(), "-hide_banner", "-loglevel", "error",
             "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{self.w}x{self.h}", "-r", str(self.fps), "-i", "-",
             "-c:v", "libx264", "-preset", "ultrafast", "-tune", "zerolatency", "-profile:v", "baseline",
             "-pix_fmt", "yuv420p", "-g", str(self.fps // 2), "-bf", "0", "-b:v", str(self.bitrate),
             "-x264-params", "aud=1:repeat-headers=1", "-f", "h264", "-"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0)
        self.streaming = True
        self.frames_sent = 0
        reader = threading.Thread(target=self._send_access_units, args=(enc.stdout, sock), daemon=True)
        reader.start()
        black = np.zeros((self.h, self.w, 3), np.uint8)
        try:
            next_t = time.time()
            while not self._stream_stop.is_set() and reader.is_alive():
                with self._frame_lock:
                    frame = self._frame
                frame = black if frame is None else frame
                enc.stdin.write(np.ascontiguousarray(frame, np.uint8).tobytes())
                next_t += 1.0 / self.fps
                time.sleep(max(0.0, next_t - time.time()))
        except (BrokenPipeError, OSError) as e:
            self.log(f"[pico-video] encoder input ended ({e})")
        finally:
            self.streaming = False
            try:
                enc.stdin.close()
            except OSError:
                pass
            enc.kill()
            sock.close()
            self.log(f"[pico-video] stream stopped after {self.frames_sent} frames")

    def _send_access_units(self, pipe, sock):
        """Split the Annex-B byte stream at AUD NALs (00 00 00 01 09) and send each AU length-prefixed."""
        aud = b"\x00\x00\x00\x01\x09"
        buf = b""
        try:
            while True:
                chunk = pipe.read(65536)
                if not chunk:
                    return
                buf += chunk
                while True:
                    i = buf.find(aud, 1)
                    if i < 0:
                        break
                    au, buf = buf[:i], buf[i:]
                    if au.startswith(aud):
                        sock.sendall(struct.pack(">I", len(au)) + au)
                        self.frames_sent += 1
        except OSError as e:
            self.log(f"[pico-video] headset connection ended ({e})")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true", help="stream a moving test pattern")
    ap.add_argument("--connect_host", default="127.0.0.1")
    a = ap.parse_args()
    s = PicoVideoServer(connect_host=a.connect_host)
    s.start()
    t0 = time.time()
    while True:
        t = time.time() - t0
        img = np.zeros((720, 2560, 3), np.uint8)
        x = int((t * 300) % 1280)
        for eye in (0, 1):
            img[:, eye * 1280:(eye + 1) * 1280] = (40, 40, 60)
            img[300:420, eye * 1280 + x:eye * 1280 + min(x + 120, 1280)] = (255, 120, 0)
        s.push(img)
        time.sleep(1 / 30)
