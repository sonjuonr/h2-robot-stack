"""USB PICO browser setup for the H2 collection dashboard.

Only the headset browser and ADB port forwarding are controlled here. No robot
commands or controller button events are sent.
"""

import base64
import json
import os
import re
import socket
import struct
import subprocess
import time
from urllib.request import urlopen


USB_URL = "https://localhost:8012/?ws=wss://localhost:8012"
WIFI_URL = "https://10.1.100.29:8012/?ws=wss://10.1.100.29:8012"


def adb(*args, timeout=5):
    return subprocess.run(["adb", *args], capture_output=True, text=True, timeout=timeout)


def headset_status():
    result = {"usb_connected": False, "usb_reverse": False,
              "vr_activity": False, "error": None}
    try:
        devices = adb("devices", timeout=3)
        result["usb_connected"] = any(line.endswith("\tdevice") for line in devices.stdout.splitlines())
        if not result["usb_connected"]:
            return result
        reverse = adb("reverse", "--list", timeout=3)
        result["usb_reverse"] = "tcp:8012 tcp:8012" in reverse.stdout
        activity = adb("shell", "dumpsys", "activity", "activities", timeout=4)
        result["vr_activity"] = bool(re.search(r"ResumedActivity:.*XrHostActivity", activity.stdout))
    except (OSError, subprocess.TimeoutExpired) as exc:
        result["error"] = str(exc)
    return result


def _recv_exact(sock, length):
    chunks = []
    while length:
        chunk = sock.recv(length)
        if not chunk:
            raise RuntimeError("PICO DevTools connection closed")
        chunks.append(chunk)
        length -= len(chunk)
    return b"".join(chunks)


class CDP:
    """Small RFC 6455 client for the two DevTools commands needed here."""

    def __init__(self, ws_url):
        match = re.fullmatch(r"ws://127\.0\.0\.1:(\d+)(/.*)", ws_url)
        if not match:
            raise RuntimeError("Unexpected PICO DevTools URL")
        self.sock = socket.create_connection(("127.0.0.1", int(match[1])), timeout=4)
        self.sock.settimeout(4)
        key = base64.b64encode(os.urandom(16)).decode()
        request = (f"GET {match[2]} HTTP/1.1\r\nHost: 127.0.0.1:{match[1]}\r\n"
                   f"Upgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: {key}\r\n"
                   "Sec-WebSocket-Version: 13\r\n\r\n")
        self.sock.sendall(request.encode())
        response = b""
        while b"\r\n\r\n" not in response:
            response += self.sock.recv(4096)
        if not response.startswith(b"HTTP/1.1 101"):
            raise RuntimeError("PICO DevTools WebSocket upgrade failed")
        self.next_id = 0

    def close(self):
        self.sock.close()

    def _send(self, payload):
        data = json.dumps(payload).encode()
        mask = os.urandom(4)
        length = len(data)
        header = bytes([0x81, 0x80 | length]) if length < 126 else (
            bytes([0x81, 0x80 | 126]) + struct.pack("!H", length))
        self.sock.sendall(header + mask + bytes(b ^ mask[i % 4] for i, b in enumerate(data)))

    def _receive(self):
        first, second = _recv_exact(self.sock, 2)
        length = second & 0x7f
        if length == 126:
            length = struct.unpack("!H", _recv_exact(self.sock, 2))[0]
        elif length == 127:
            length = struct.unpack("!Q", _recv_exact(self.sock, 8))[0]
        mask = _recv_exact(self.sock, 4) if second & 0x80 else None
        data = _recv_exact(self.sock, length)
        if mask:
            data = bytes(b ^ mask[i % 4] for i, b in enumerate(data))
        if first & 0x0f == 8:
            raise RuntimeError("PICO DevTools closed")
        return json.loads(data) if first & 0x0f == 1 else {}

    def call(self, method, params=None):
        self.next_id += 1
        self._send({"id": self.next_id, "method": method, "params": params or {}})
        while True:
            response = self._receive()
            if response.get("id") == self.next_id:
                if "error" in response:
                    raise RuntimeError(str(response["error"]))
                return response.get("result", {})


def _devtools_target():
    sockets = adb("shell", "cat", "/proc/net/unix", timeout=4)
    found = re.findall(r"@weblayer_devtools_remote_\d+", sockets.stdout)
    if not found:
        raise RuntimeError("PICO browser debugging socket is unavailable")
    forward = adb("forward", "tcp:19222", "localabstract:" + found[-1][1:], timeout=4)
    if forward.returncode:
        raise RuntimeError("ADB DevTools forward failed: " + forward.stderr.strip())
    with urlopen("http://127.0.0.1:19222/json/list", timeout=4) as response:
        pages = json.load(response)
    matches = [p for p in pages if "localhost:8012" in p.get("url", "") and p.get("webSocketDebuggerUrl")]
    if not matches:
        raise RuntimeError("Current PICO Vuer page was not found")
    for page in matches:
        cdp = CDP(page["webSocketDebuggerUrl"].replace("localhost", "127.0.0.1"))
        try:
            focused = cdp.call("Runtime.evaluate", {"expression": "document.hasFocus()", "returnByValue": True})
            if focused.get("result", {}).get("value") is True:
                return cdp
        except Exception:
            pass
        cdp.close()
    return CDP(matches[0]["webSocketDebuggerUrl"].replace("localhost", "127.0.0.1"))


def connect_usb_vr():
    if not headset_status()["usb_connected"]:
        raise RuntimeError("PICO is not connected to this computer over ADB USB")
    reverse = adb("reverse", "tcp:8012", "tcp:8012", timeout=5)
    if reverse.returncode:
        raise RuntimeError("PICO USB forwarding failed: " + reverse.stderr.strip())
    # Leave an old WebXR activity before opening a new page, or the previous
    # recording overlay can remain visible even with live TCP connections.
    if headset_status()["vr_activity"]:
        adb("shell", "input", "keyevent", "KEYCODE_BACK", timeout=3)
        time.sleep(0.5)
    opened = adb("shell", "am", "start", "-a", "android.intent.action.VIEW",
                 "-d", USB_URL, "-p", "com.pico.browser", timeout=6)
    if opened.returncode:
        raise RuntimeError("PICO browser did not open: " + opened.stderr.strip())
    time.sleep(2)
    cdp = _devtools_target()
    try:
        expression = """(() => {const b=[...document.querySelectorAll('button')].find(x=>x.textContent.includes('Virtual Reality')); if(!b)return null; const r=b.getBoundingClientRect(); return {x:r.x+r.width/2,y:r.y+r.height/2};})()"""
        point = cdp.call("Runtime.evaluate", {"expression": expression, "returnByValue": True}).get("result", {}).get("value")
        if not point:
            raise RuntimeError("PICO page did not load its Virtual Reality button. Check that the PC2 service on port 8012 is running")
        for kind in ("mouseMoved", "mousePressed", "mouseReleased"):
            params = {"type": kind, "x": point["x"], "y": point["y"], "button": "left",
                      "clickCount": 1}
            cdp.call("Input.dispatchMouseEvent", params)
    finally:
        cdp.close()
    time.sleep(1)
    if not headset_status()["vr_activity"]:
        raise RuntimeError("PICO page opened, but VR did not start. Select Virtual Reality in the headset.")
    return "PICO USB page opened and VR started. Confirm both eyes show fresh live video before recording."
