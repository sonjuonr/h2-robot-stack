"""Sharpa fingertip tactile: SDK frame -> named numpy arrays, and the Thor -> PC2 wire format (stdlib only).

Wire (TCP, Thor thor_sharpa_hand_server.py --tactile listens on :47011, PC2 connects):
  message = u32 header_len | header JSON | blob_0 | blob_1 | ...      (u32 little endian)
  header  = {"t": wall time, "seq": n, "side": "left"|"right",
             "ch": {"5": {"f6": {"dtype": "float32", "shape": [6], "blob": 0}, ...}, ...}}

frame_fields() follows the layout probed on the robot (see below); h2_real/sharpa_tactile_probe.py dumps it.
"""
import json
import struct
import zlib

import numpy as np

# Guide: firmware tactile destinations / channels. Channel -> finger order is NOT verified.
CHANNELS = {"left": [5, 6, 7, 8, 9], "right": [0, 1, 2, 3, 4]}

# SDK 5.1.0 / fw 3.0.10 (probed 2026-11-26): fetch_tactile_frame(ch) -> dict
#   ts, channel, frame_id, rate, shape: {name: [dims]}, content: {name: flat list/bytes or None}
#   content: RAW uint8 1x240x320, DEFORM3 uint8 240x240x3, F6 6 float, CONTACT_POINT 3 float,
#            DIST_FORCE 60x60x3 float (DEFORM / DEFORM3_SE are None on this hand). ~30 frames/s per channel.
SMALL = {"F6": np.float32, "CONTACT_POINT": np.float32}
LARGE = {"DEFORM3": np.uint8, "DIST_FORCE": np.float16, "RAW": np.uint8}   # RAW only with raw=True


def frame_fields(ret, raw=False, large=True):
    """fetch_tactile_frame() dict -> {name: ndarray}: f6, contact_point, ts, frame_id, and (large=True)
    deform3, dist_force (float16), raw (raw=True). Returns {} when there is no frame."""
    if not isinstance(ret, dict) or "content" not in ret:
        return {}
    content, shape = ret.get("content") or {}, ret.get("shape") or {}
    out = {"ts": np.array(ret.get("ts", 0.0), np.float64), "frame_id": np.array(ret.get("frame_id", -1), np.int64)}
    kinds = dict(SMALL)
    if large:
        kinds.update({k: v for k, v in LARGE.items() if raw or k != "RAW"})
    for name, dt in kinds.items():
        v = content.get(name)
        if v is None:
            continue
        a = np.frombuffer(bytes(v), np.uint8) if isinstance(v, (bytes, bytearray, memoryview)) else np.asarray(v)
        dims = [int(d) for d in shape.get(name) or []]
        if dims and int(np.prod(dims)) == a.size:
            a = a.reshape(dims)
        a = a.astype(dt)
        if name == "RAW" and a.ndim == 3 and a.shape[0] == 1:
            a = a[0]
        out[name.lower()] = a
    return out


def _to_array(v):
    if isinstance(v, (bytes, bytearray, memoryview)):
        return np.frombuffer(bytes(v), np.uint8)
    try:
        a = np.asarray(v)
    except Exception:
        return None
    if a.dtype == object or a.dtype.kind not in "biuf" or a.size == 0:
        return None
    return a


def encode(header, arrays):
    """arrays: {ch: {name: ndarray}} -> bytes. Fills header["ch"]."""
    blobs, chd = [], {}
    for ch, fields in arrays.items():
        chd[str(ch)] = {}
        for name, a in fields.items():
            a = np.asarray(a)                            # not ascontiguousarray: it turns 0-d scalars into 1-d
            b = a.tobytes(order="C")
            z = len(b) > 4096                            # images / force maps: zlib level 1 (~0.2 ms, 70x on DEFORM3)
            chd[str(ch)][name] = {"dtype": str(a.dtype), "shape": list(a.shape), "blob": len(blobs), "z": z}
            blobs.append(zlib.compress(b, 1) if z else b)
    header = dict(header, ch=chd, sizes=[len(b) for b in blobs])
    h = json.dumps(header).encode()
    return struct.pack("<I", len(h)) + h + b"".join(blobs)


def recv_exact(sock, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("tactile stream closed")
        buf += chunk
    return bytes(buf)


def recv_message(sock):
    """-> (header, {ch(int): {name: ndarray}})"""
    (hl,) = struct.unpack("<I", recv_exact(sock, 4))
    header = json.loads(recv_exact(sock, hl))
    blobs = [recv_exact(sock, n) for n in header.get("sizes", [])]
    arrays = {}
    for ch, fields in header.get("ch", {}).items():
        arrays[int(ch)] = {name: np.frombuffer(zlib.decompress(blobs[f["blob"]]) if f.get("z") else blobs[f["blob"]],
                                               dtype=f["dtype"]).reshape(tuple(f["shape"]))
                           for name, f in fields.items()}
    return header, arrays
