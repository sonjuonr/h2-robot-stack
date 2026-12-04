"""Minimal teleimager-compatible image server for xr_teleoperate (teleimager 57cf2a4 protocol).

  * REP on tcp://*:<request_port> (60000): any request -> camera config as JSON (cam_config_server.yaml layout)
  * PUB on tcp://*:<zmq_port> (55555): one raw JPEG per message (head camera; side-by-side if binocular)

xr_teleoperate's ImageClient requests the config, subscribes to the head stream, and televuer shows it
in the headset. Only the head camera is served; wrist cameras are disabled in the config.
"""
import threading

import cv2
import numpy as np
import zmq


class TeleimagerSimServer:
    def __init__(self, width, height, binocular=True, fps=30, request_port=60000, zmq_port=55555, quality=85,
                 log=print):
        self.cfg = {
            "head_camera": {"enable_zmq": True, "zmq_port": zmq_port, "enable_webrtc": False, "webrtc_port": 60001,
                            "webrtc_codec": "h264", "type": "isaacsim", "image_shape": [height, width],
                            "binocular": binocular, "fps": fps},
            "left_wrist_camera": {"enable_zmq": False, "zmq_port": 55556, "enable_webrtc": False, "webrtc_port": 60002,
                                  "type": "isaacsim", "image_shape": [480, 640], "binocular": False, "fps": fps},
            "right_wrist_camera": {"enable_zmq": False, "zmq_port": 55557, "enable_webrtc": False, "webrtc_port": 60003,
                                   "type": "isaacsim", "image_shape": [480, 640], "binocular": False, "fps": fps},
        }
        self.quality = quality
        self.log = log
        self._ctx = zmq.Context.instance()
        self._pub = self._ctx.socket(zmq.PUB)
        self._pub.setsockopt(zmq.SNDHWM, 1)
        self._pub.setsockopt(zmq.LINGER, 0)
        self._pub.bind(f"tcp://*:{zmq_port}")
        self._request_port = request_port
        self._frame = None
        self._cv = threading.Condition()
        threading.Thread(target=self._serve_config, daemon=True).start()
        threading.Thread(target=self._encode_loop, daemon=True).start()
        log(f"[teleimager-sim] config REP :{request_port}, head JPEG PUB :{zmq_port} ({width}x{height})")

    def _serve_config(self):
        rep = self._ctx.socket(zmq.REP)
        rep.bind(f"tcp://*:{self._request_port}")
        while True:
            rep.recv()
            rep.send_json(self.cfg)
            self.log("[teleimager-sim] served camera config")

    def publish(self, rgb):
        """HxWx3 uint8 RGB (the full head frame, both eyes side by side if binocular). Non-blocking:
        JPEG encoding runs on a worker thread and only the newest frame is kept."""
        with self._cv:
            self._frame = rgb
            self._cv.notify()

    def _encode_loop(self):
        while True:
            with self._cv:
                while self._frame is None:
                    self._cv.wait()
                rgb, self._frame = self._frame, None
            self._send(rgb)

    def _send(self, rgb):
        ok, jpg = cv2.imencode(".jpg", cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2BGR),
                               [cv2.IMWRITE_JPEG_QUALITY, self.quality])
        if ok:
            try:
                self._pub.send(jpg.tobytes(), zmq.NOBLOCK)
            except zmq.Again:
                pass
