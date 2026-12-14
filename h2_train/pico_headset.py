"""PICO browser setup over USB ADB, WiFi ADB, or Direct WiFi.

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


def adb(*args, timeout=5, serial=None):
    command = ["adb"]
    if serial:
        command += ["-s", serial]
    return subprocess.run([*command, *args], capture_output=True, text=True, timeout=timeout)


def pico_devices():
    """Return all connected PICO ADB transports as [(serial, 'usb'|'wifi'), ...]."""
    devices = adb("devices", "-l", timeout=3)
    if devices.returncode:
        raise RuntimeError("ADB device listing failed: " + devices.stderr.strip())
    candidates = []
    for line in devices.stdout.splitlines()[1:]:
        fields = line.split()
        if len(fields) < 2 or fields[1] != "device":
            continue
        if "product:sparrow" not in fields and "model:A9210" not in fields:
            continue
        transport = "usb" if any(x.startswith("usb:") for x in fields[2:]) else "wifi"
        candidates.append((fields[0], transport))
    return candidates


def pico_device(preferred_transport=None):
    """Select one PICO transport explicitly, preferring physical USB for lowest latency."""
    candidates = pico_devices()
    if not candidates:
        return None
    if preferred_transport in ("usb", "wifi"):
        filtered = [device for device in candidates if device[1] == preferred_transport]
        if filtered:
            candidates = filtered
    else:
        usb = [device for device in candidates if device[1] == "usb"]
        if usb:
            candidates = usb
    if len(candidates) != 1:
        raise RuntimeError("Multiple PICO ADB devices are connected; disconnect the extra headset")
    return candidates[0]


def direct_wifi_clients(port=8012):
    """Return non-loopback peer IPs currently connected to parklab's tunnel port."""
    try:
        out = subprocess.run(
            ["ss", "-tnH", "state", "established", f"( sport = :{port} )"],
            capture_output=True, text=True, timeout=3,
        )
        if out.returncode != 0:
            return []
    except (OSError, subprocess.TimeoutExpired):
        return []
    peers = set()
    for line in out.stdout.splitlines():
        fields = line.split()
        if len(fields) < 4:
            continue
        peer = fields[3]
        host = peer.rsplit(":", 1)[0].strip("[]")
        if host and not host.startswith("127.") and host != "::1":
            peers.add(host)
    return sorted(peers)


def _pico_wifi_ip(serial):
    out = adb("shell", "ip", "-4", "addr", "show", "wlan0", timeout=3, serial=serial)
    if out.returncode != 0:
        return None
    match = re.search(r"inet\s+(\d+\.\d+\.\d+\.\d+)/", out.stdout)
    return match.group(1) if match else None


def headset_status():
    peers = direct_wifi_clients(8012)
    result = {
        "usb_connected": False,
        "physical_usb_connected": False,
        "wifi_adb_connected": False,
        "adb_connected": False,
        "usb_reverse": False,
        "vr_activity": False,
        "direct_wifi_connected": bool(peers),
        "direct_wifi_peers": peers,
        "wifi_ip": None,
        "adb_serial": None,
        "adb_transport": None,
        "error": None,
    }
    try:
        devices = pico_devices()
        usb_devs = [d for d in devices if d[1] == "usb"]
        wifi_devs = [d for d in devices if d[1] == "wifi"]
        result["physical_usb_connected"] = bool(usb_devs)
        result["usb_connected"] = bool(usb_devs)
        result["wifi_adb_connected"] = bool(wifi_devs)
        result["adb_connected"] = bool(devices)
        if not devices:
            return result
        preferred = usb_devs or wifi_devs
        if len(preferred) != 1:
            result["error"] = "Multiple PICO ADB devices are connected; disconnect the extra headset"
            return result
        serial, transport = preferred[0]
        result["adb_serial"] = serial
        result["adb_transport"] = transport
        reverse = adb("reverse", "--list", timeout=3, serial=serial)
        result["usb_reverse"] = "tcp:8012 tcp:8012" in reverse.stdout
        if not result["usb_reverse"] and usb_devs and transport == "wifi":
            usb_rev = adb("reverse", "--list", timeout=3, serial=usb_devs[0][0])
            result["usb_reverse"] = "tcp:8012 tcp:8012" in usb_rev.stdout
        result["wifi_ip"] = _pico_wifi_ip(serial)
        activity = adb("shell", "dumpsys", "activity", "activities", timeout=4, serial=serial)
        result["vr_activity"] = bool(re.search(r"ResumedActivity:.*XrHostActivity", activity.stdout))
    except (OSError, subprocess.TimeoutExpired, RuntimeError) as exc:
        result["error"] = str(exc)
    return result


def enable_wifi_adb():
    """Bootstrap WiFi ADB (tcpip 5555) and port 8012 reverse from the USB-connected PICO."""
    usb_dev = pico_device(preferred_transport="usb")
    if not usb_dev or usb_dev[1] != "usb":
        raise RuntimeError("Connect PICO over physical USB first to enable WiFi ADB")
    usb_serial = usb_dev[0]
    ip = _pico_wifi_ip(usb_serial)
    if not ip:
        raise RuntimeError("PICO has no wlan0 IPv4 address; connect PICO to FCCLab WiFi first")
    tcp = adb("tcpip", "5555", timeout=6, serial=usb_serial)
    if tcp.returncode:
        raise RuntimeError("adb tcpip 5555 failed: " + (tcp.stderr or tcp.stdout).strip())
    time.sleep(1.5)
    target = f"{ip}:5555"
    conn = adb("connect", target, timeout=6)
    if conn.returncode or "connected" not in (conn.stdout + conn.stderr).lower():
        raise RuntimeError("adb connect failed: " + (conn.stderr or conn.stdout).strip())
    rev = adb("reverse", "tcp:8012", "tcp:8012", timeout=5, serial=target)
    if rev.returncode:
        raise RuntimeError("WiFi ADB reverse failed: " + (rev.stderr or rev.stdout).strip())
    return f"WiFi ADB enabled at {target} with tcp:8012 reverse. You can unplug the USB cable now."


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


def _forward_devtools(serial):
    sockets = adb("shell", "cat", "/proc/net/unix", timeout=4, serial=serial)
    found = re.findall(r"@weblayer_devtools_remote_\d+", sockets.stdout)
    if not found:
        raise RuntimeError("PICO browser debugging socket is unavailable")
    forward = adb("forward", "tcp:19222", "localabstract:" + found[-1][1:], timeout=4, serial=serial)
    if forward.returncode:
        raise RuntimeError("ADB DevTools forward failed: " + forward.stderr.strip())
    with urlopen("http://127.0.0.1:19222/json/list", timeout=4) as response:
        return json.load(response)


def _close_stale_vuer_tabs(serial):
    try:
        pages = _forward_devtools(serial)
    except (OSError, RuntimeError):
        return
    for page in pages:
        if ":8012" in page.get("url", "") and page.get("id"):
            try:
                urlopen(f"http://127.0.0.1:19222/json/close/{page['id']}", timeout=2).read()
            except OSError:
                pass


def _devtools_target(serial, url_host):
    pages = _forward_devtools(serial)
    matches = [p for p in pages if f"{url_host}:8012" in p.get("url", "") and p.get("webSocketDebuggerUrl")]
    if not matches:
        raise RuntimeError(f"Current PICO Vuer page ({url_host}:8012) was not found")
    fallback = None
    last_error = None
    for page in matches:
        cdp = None
        try:
            cdp = CDP(page["webSocketDebuggerUrl"].replace("localhost", "127.0.0.1"))
            focused = cdp.call("Runtime.evaluate", {"expression": "document.hasFocus()", "returnByValue": True})
            if focused.get("result", {}).get("value") is True:
                if fallback is not None:
                    fallback.close()
                selected = cdp
                cdp = None
                return selected
            if fallback is None:
                fallback = cdp
                cdp = None
        except (OSError, RuntimeError) as exc:
            last_error = exc
        finally:
            if cdp is not None:
                cdp.close()
    if fallback is not None:
        return fallback
    raise RuntimeError(f"PICO Vuer pages are not responding to DevTools: {last_error}")


def connect_vr(mode="wifi"):
    """Open the Vuer page on PICO and enter VR.

    mode='wifi': Direct WiFi URL (https://10.1.100.29:8012), no ADB reverse needed for video/XR data.
    mode='adb':  ADB reverse URL (https://localhost:8012) over USB or WiFi ADB.
    """
    device = pico_device()
    if not device:
        raise RuntimeError("PICO is not connected to this computer over USB or WiFi ADB")
    serial, transport = device
    if mode == "adb":
        reverse = adb("reverse", "tcp:8012", "tcp:8012", timeout=5, serial=serial)
        if reverse.returncode:
            raise RuntimeError(f"PICO {transport.upper()} ADB forwarding failed: " + reverse.stderr.strip())
        target_url = USB_URL
        url_host = "localhost"
        mode_label = f"{transport.upper()} ADB reverse"
    elif mode == "wifi":
        target_url = WIFI_URL
        url_host = "10.1.100.29"
        mode_label = "Direct WiFi"
    else:
        raise RuntimeError(f"Unknown PICO connection mode: {mode}")

    # Wake display if the headset is asleep so Android allows XrHostActivity to resume.
    power = adb("shell", "dumpsys", "power", timeout=4, serial=serial)
    if "mWakefulness=Awake" not in power.stdout:
        adb("shell", "input", "keyevent", "KEYCODE_WAKEUP", timeout=3, serial=serial)
        time.sleep(0.6)

    # Leave an old WebXR activity before opening a new page, or the previous
    # recording overlay can remain visible even with live TCP connections.
    activity = adb("shell", "dumpsys", "activity", "activities", timeout=4, serial=serial)
    if re.search(r"ResumedActivity:.*XrHostActivity", activity.stdout):
        adb("shell", "input", "keyevent", "KEYCODE_BACK", timeout=3, serial=serial)
        time.sleep(0.6)

    # Close stale duplicate Vuer tabs so only the fresh page holds WebXR/WebSocket.
    _close_stale_vuer_tabs(serial)

    opened = adb("shell", "am", "start", "-a", "android.intent.action.VIEW",
                 "-d", target_url, "-p", "com.pico.browser", timeout=6, serial=serial)
    if opened.returncode:
        raise RuntimeError("PICO browser did not open: " + opened.stderr.strip())
    time.sleep(2.5)
    cdp = _devtools_target(serial, url_host)
    try:
        # Accept our local self-signed HTTPS certificate interstitial if PICO Browser
        # has not cached the exception yet for localhost:8012 / 10.1.100.29:8012.
        cert_expr = """(() => {
            const d = document.getElementById('details-button');
            if (d) d.click();
            const p = document.getElementById('proceed-link');
            if (p) { p.click(); return true; }
            return false;
        })()"""
        accepted = cdp.call("Runtime.evaluate", {"expression": cert_expr,
                                                 "returnByValue": True,
                                                 "userGesture": True}).get("result", {}).get("value")
    finally:
        cdp.close()
    if accepted is True:
        time.sleep(2.5)
    cdp = _devtools_target(serial, url_host)
    try:
        # PICO's WebLayer DevTools does not answer Input.dispatchMouseEvent while
        # an XR activity exists. CDP's userGesture flag provides the user
        # activation WebXR requires without depending on that unresponsive API.
        expression = """(() => {const b=[...document.querySelectorAll('button')].find(x=>x.textContent.includes('Virtual Reality')); if(!b)return false; b.click(); return true;})()"""
        clicked = cdp.call("Runtime.evaluate", {"expression": expression,
                                                "returnByValue": True,
                                                "userGesture": True}).get("result", {}).get("value")
        if clicked is not True:
            raise RuntimeError("PICO page did not load its Virtual Reality button. Check that the PC2 service on port 8012 is running and the HTTPS certificate is trusted")
    finally:
        cdp.close()
    deadline = time.monotonic() + 4.5
    started = False
    while time.monotonic() < deadline:
        time.sleep(0.5)
        activity = adb("shell", "dumpsys", "activity", "activities", timeout=4, serial=serial)
        if re.search(r"ResumedActivity:.*XrHostActivity", activity.stdout):
            started = True
            break
    if not started:
        if "com.pvr.roomcapture" in activity.stdout:
            raise RuntimeError("PICO play-boundary dialog (roomcapture) is in the foreground. Put on the headset, confirm/dismiss the boundary, then click Virtual Reality.")
        raise RuntimeError("PICO page opened, but VR did not start. Wake/wear the headset (dismiss any boundary dialog) and select Virtual Reality.")
    return f"PICO {mode_label} page opened ({url_host}:8012) and VR started. Confirm both eyes show fresh live video before recording."


def connect_usb_vr():
    return connect_vr(mode="adb")


def connect_wifi_vr():
    return connect_vr(mode="wifi")
