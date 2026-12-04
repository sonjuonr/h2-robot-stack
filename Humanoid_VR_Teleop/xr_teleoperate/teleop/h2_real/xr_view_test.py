#!/usr/bin/env python3
"""View-only XR check on PC2: serves the televuer page on :8012 and shows either the Thor head cameras
or a synthetic stereo pattern, then prints the controller input. Sends no DDS / arm / hand commands.

    conda activate h2tele && cd ~/h2_teleop/xr_teleoperate/teleop
    python h2_real/xr_view_test.py                         # synthetic image (no cameras needed)
    python h2_real/xr_view_test.py --img-server-ip 192.168.123.163   # real head stereo
"""
import argparse
import os
import sys
import time


def _fresh_io_in_forked_child():
    # same fix as teleop_hand_and_arm.py: the forked vuer server must not inherit stdout/logging locks
    import logging
    from logging.handlers import QueueHandler
    sys.stdout = os.fdopen(os.dup(1), "w", buffering=1)
    sys.stderr = os.fdopen(os.dup(2), "w", buffering=1)
    for lg in [logging.getLogger()] + [l for l in logging.Logger.manager.loggerDict.values() if isinstance(l, logging.Logger)]:
        for h in list(lg.handlers):
            if isinstance(h, QueueHandler):
                lg.removeHandler(h)
    logging.getLogger().addHandler(logging.StreamHandler(sys.stderr))


os.register_at_fork(after_in_child=_fresh_io_in_forked_child)
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import cv2
import numpy as np
from televuer import TeleVuerWrapper
from televuer.televuer import TeleVuer


def _instrument_events():
    """Log raw vuer event rates and the controller state keys (runs inside the forked vuer server)."""
    stats = {"t": time.time(), "CAMERA_MOVE": 0, "CONTROLLER_MOVE": 0, "HAND_MOVE": 0, "last": None}

    def wrap(name, fn):
        async def handler(self, event, session, fps=60):
            stats[name] += 1
            if name == "CONTROLLER_MOVE":
                stats["last"] = event.value
            now = time.time()
            if now - stats["t"] >= 1.0:
                v = stats["last"] or {}
                ls, rs = v.get("leftState", {}), v.get("rightState", {})
                print(f"[events/s] cam {stats['CAMERA_MOVE']} ctrl {stats['CONTROLLER_MOVE']} hand {stats['HAND_MOVE']} | "
                      f"keys {sorted(v.keys())} | L trig {ls.get('triggerValue')} R trig {rs.get('triggerValue')} "
                      f"R state keys {sorted(rs.keys())}", flush=True)
                stats.update(t=now, CAMERA_MOVE=0, CONTROLLER_MOVE=0, HAND_MOVE=0)
            return await fn(self, event, session, fps)
        return handler

    TeleVuer.on_cam_move = wrap("CAMERA_MOVE", TeleVuer.on_cam_move)
    TeleVuer.on_controller_move = wrap("CONTROLLER_MOVE", TeleVuer.on_controller_move)
    TeleVuer.on_hand_move = wrap("HAND_MOVE", TeleVuer.on_hand_move)


def synthetic(h, w, t, tele):
    """Side-by-side stereo test card: big L / R per eye, a moving bar, and live trigger values."""
    img = np.zeros((h, 2 * w, 3), np.uint8)
    for eye, (label, color) in enumerate((("L", (60, 60, 200)), ("R", (200, 60, 60)))):
        x0 = eye * w
        img[:, x0:x0 + w] = color
        cv2.putText(img, label, (x0 + w // 2 - 60, h // 2 + 60), cv2.FONT_HERSHEY_SIMPLEX, 6, (255, 255, 255), 12)
        bx = x0 + int((np.sin(t * 2) * 0.5 + 0.5) * (w - 40))
        img[h - 60:h - 20, bx:bx + 40] = 255
        if tele is not None:
            txt = f"trig L {tele.left_ctrl_triggerValue:4.1f}  R {tele.right_ctrl_triggerValue:4.1f}"
            cv2.putText(img, txt, (x0 + 20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2)
        cv2.putText(img, time.strftime("%H:%M:%S"), (x0 + 20, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--img-server-ip", help="Thor teleimager server; omit for a synthetic image")
    ap.add_argument("--input-mode", choices=["controller", "hand"], default="controller")
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--debug-events", action="store_true", help="log raw XR event rates / controller keys")
    args = ap.parse_args()
    if args.debug_events:
        _instrument_events()

    img_client, shape, binocular = None, (480, 1280), True
    if args.img_server_ip:
        from teleimager.image_client import ImageClient
        img_client = ImageClient(host=args.img_server_ip, request_bgr=True)
        cfg = img_client.get_cam_config()["head_camera"]
        shape, binocular = tuple(cfg["image_shape"]), cfg["binocular"]
    tv = TeleVuerWrapper(use_hand_tracking=args.input_mode == "hand", binocular=binocular, img_shape=shape,
                         display_mode="immersive", zmq=True, webrtc=False)
    print(f"televuer up: open https://<parklab>:8012/?ws=wss://<parklab>:8012 (image {shape}, binocular {binocular})", flush=True)
    tele, last_print = None, 0.0
    try:
        while True:
            t0 = time.time()
            if img_client is not None:
                frame = img_client.get_head_frame()
                if frame is not None:
                    tv.render_to_xr(frame.bgr)
            else:
                tv.render_to_xr(synthetic(shape[0], shape[1] // 2, t0, tele))
            tele = tv.get_tele_data()
            if t0 - last_print > 0.5:
                last_print = t0
                p = tele.right_wrist_pose[:3, 3] if tele.right_wrist_pose is not None else None
                print(f"head z {tele.head_pose[2, 3]:+.2f} | trig L {tele.left_ctrl_triggerValue:4.1f} "
                      f"R {tele.right_ctrl_triggerValue:4.1f} | R stick {np.round(tele.right_ctrl_thumbstickValue, 2)} | right wrist {np.round(p, 2) if p is not None else None}", flush=True)
            time.sleep(max(0.0, 1.0 / args.fps - (time.time() - t0)))
    except KeyboardInterrupt:
        pass
    finally:
        tv.close()


if __name__ == "__main__":
    main()
