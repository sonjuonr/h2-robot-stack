"""Head stereo (+ optional wrist) camera server for xr_teleoperate on the H2 Plus Thor (teleimager 57cf2a4 protocol).

  * REP tcp://*:60000 -> camera config JSON (same layout as h2_ik/isaac/teleimager_sim.py)
  * PUB tcp://*:55555 -> one JPEG per message, both eyes side by side (W = 2 * eye width)
  * --wrist: PUB tcp://*:55556 / 55557 -> left / right wrist fisheye (SHF3L, V4L2 UYVY 1920x1536), scaled to
    --wrist-w x --wrist-h (5:4) on the CPU. /dev/video3 = left hand, /dev/video2 = right hand (verified 2026-11-26).

The Astra S56 head cameras are GMSL sensors 0 and 1 behind Argus. Prerequisites (sudo, typed by the user):
  1. camera modules loaded:  cd /tmp && tar xzf ~/YUSHU_4A_AGTH_G2Y_7.1.tar.gz && cd YUSHU_4A_AGTH_G2Y_7.1 && sudo ./load_modules.sh
  2. nvargus-daemon running with NVCAMERA_NITO_PATH=CONFIG (started after the modules)
Eyes are scaled on the GPU, composed and JPEG-encoded on the CPU (see build_pipeline); no cv2/numpy needed.

    ~/h2_teleop/venv/bin/python thor_head_cam_server.py [--eye-w 640 --eye-h 360] [--swap]
"""
import argparse
import json
import threading
import time

import gi
gi.require_version("Gst", "1.0")
from gi.repository import Gst
import zmq


def build_pipeline(eye_w, eye_h, fps, left_id, right_id, quality):
    # JetPack 7.1 on this Thor: nvcompositor segfaults with Argus sources and nvjpegenc emits no buffers,
    # so each eye is scaled on the GPU (nvvidconv) into system memory and composed + encoded on the CPU.
    src = ("nvarguscamerasrc sensor-id={sid} ! video/x-raw(memory:NVMM),framerate={fps}/1 ! "
           "nvvidconv ! video/x-raw,format=I420,width={w},height={h} ! comp.sink_{pad} ")
    return (f"compositor name=comp sink_0::xpos=0 sink_1::xpos={eye_w} ! "
            f"video/x-raw,width={2 * eye_w},height={eye_h} ! jpegenc quality={quality} ! "
            f"appsink name=sink emit-signals=true max-buffers=1 drop=true sync=false "
            + src.format(sid=left_id, fps=fps, w=eye_w, h=eye_h, pad=0)
            + src.format(sid=right_id, fps=fps, w=eye_w, h=eye_h, pad=1))


def build_wrist_pipeline(dev, w, h, quality, name):
    # SHF3L outputs UYVY 1920x1536 directly (no ISP needed); v4l2src + jpegenc was verified on 2026-11-20.
    return (f"v4l2src device={dev} ! video/x-raw,format=UYVY,width=1920,height=1536 ! "
            f"videoscale method=bilinear ! video/x-raw,width={w},height={h} ! videoconvert ! "
            f"jpegenc quality={quality} ! appsink name={name} emit-signals=true max-buffers=1 drop=true sync=false")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eye-w", type=int, default=640)
    ap.add_argument("--eye-h", type=int, default=360)   # sensors are 16:9
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--quality", type=int, default=85)
    ap.add_argument("--swap", action="store_true", help="use sensor 1 as the left eye (2026-11-24: sensor 0 verified as left by parallax)")
    ap.add_argument("--request-port", type=int, default=60000)
    ap.add_argument("--zmq-port", type=int, default=55555)
    ap.add_argument("--pipeline", help="override the GStreamer pipeline (must end in appsink name=sink)")
    ap.add_argument("--wrist", action="store_true", help="also stream both wrist cameras (needed for data collection)")
    ap.add_argument("--wrist-left", default="/dev/video3")    # verified 2026-11-26 (cover test): video3 = left hand
    ap.add_argument("--wrist-right", default="/dev/video2")
    ap.add_argument("--wrist-w", type=int, default=640)
    ap.add_argument("--wrist-h", type=int, default=512)
    ap.add_argument("--test-src", action="store_true", help="videotestsrc instead of cameras (pipeline check off the robot)")
    args = ap.parse_args()

    cfg = {
        "head_camera": {"enable_zmq": True, "zmq_port": args.zmq_port, "enable_webrtc": False, "webrtc_port": 60001,
                        "webrtc_codec": "h264", "type": "argus", "image_shape": [args.eye_h, 2 * args.eye_w],
                        "binocular": True, "fps": args.fps},
        "left_wrist_camera": {"enable_zmq": args.wrist, "zmq_port": 55556, "enable_webrtc": False, "webrtc_port": 60002,
                              "type": "v4l2", "image_shape": [args.wrist_h, args.wrist_w], "binocular": False,
                              "fps": args.fps, "device": args.wrist_left},
        "right_wrist_camera": {"enable_zmq": args.wrist, "zmq_port": 55557, "enable_webrtc": False, "webrtc_port": 60003,
                               "type": "v4l2", "image_shape": [args.wrist_h, args.wrist_w], "binocular": False,
                               "fps": args.fps, "device": args.wrist_right},
    }

    ctx = zmq.Context.instance()
    pub = ctx.socket(zmq.PUB)
    pub.setsockopt(zmq.SNDHWM, 1)
    pub.setsockopt(zmq.LINGER, 0)
    pub.bind(f"tcp://*:{args.zmq_port}")

    def serve_config():
        rep = ctx.socket(zmq.REP)
        rep.bind(f"tcp://*:{args.request_port}")
        while True:
            rep.recv()
            rep.send_json(cfg)
            print("[thor-cam] served camera config", flush=True)
    threading.Thread(target=serve_config, daemon=True).start()

    Gst.init(None)
    left, right = (1, 0) if args.swap else (0, 1)
    # One GStreamer pipeline per camera, head first: Argus (head) and V4L2 (wrist) in ONE pipeline hung at
    # startup on the real Thor (2026-11-26); separate pipelines started one after another work.
    specs = [("sink", "head", pub, args.pipeline or build_pipeline(args.eye_w, args.eye_h, args.fps, left, right, args.quality))]
    if args.wrist:
        for name, dev, port in (("wl", args.wrist_left, 55556), ("wr", args.wrist_right, 55557)):
            p = ctx.socket(zmq.PUB)                      # one socket per stream: each is used by one GStreamer thread
            p.setsockopt(zmq.SNDHWM, 1)
            p.setsockopt(zmq.LINGER, 0)
            p.bind(f"tcp://*:{port}")
            specs.append((name, f"wrist {dev}", p, build_wrist_pipeline(dev, args.wrist_w, args.wrist_h, args.quality, name)))
    if args.test_src:
        import re
        specs = [(n, l, so, re.sub(r"v4l2src device=\S+ ! video/x-raw,format=UYVY,width=1920,height=1536",
                                   "videotestsrc is-live=true pattern=ball ! video/x-raw,format=UYVY,width=1920,height=1536,framerate=30/1",
                                   re.sub(r"nvarguscamerasrc sensor-id=\d+ ! video/x-raw\(memory:NVMM\),framerate=(\d+)/1 ! nvvidconv",
                                          r"videotestsrc is-live=true ! video/x-raw,framerate=\1/1 ! videoconvert ! videoscale", d)))
                 for n, l, so, d in specs]

    counts = {}

    def make_cb(label, sock):
        counts[label] = 0

        def on_sample(s):
            buf = s.emit("pull-sample").get_buffer()
            ok, info = buf.map(Gst.MapFlags.READ)
            if ok:
                sock.send(bytes(info.data), copy=False)
                buf.unmap(info)
                counts[label] += 1
                if counts[label] % (10 * args.fps) == 0:
                    print(f"[thor-cam] {label}: {counts[label]} frames", flush=True)
            return Gst.FlowReturn.OK
        return on_sample

    pipes = []
    try:
        for name, label, sock, desc in specs:
            print(f"[thor-cam] {label} pipeline: {desc}", flush=True)
            pipe = Gst.parse_launch(desc)
            pipe.get_by_name(name).connect("new-sample", make_cb(label, sock))
            pipe.set_state(Gst.State.PLAYING)
            pipes.append((label, pipe))
            t0 = time.time()
            while counts[label] == 0 and time.time() - t0 < 10.0:   # wait for the first frame before the next camera
                _check_bus(pipe, 0.1)
            print(f"[thor-cam] {label}: " + ("streaming" if counts[label] else "NO FRAMES after 10 s"), flush=True)
        print(f"[thor-cam] config REP :{args.request_port}, head JPEG PUB :{args.zmq_port} "
              f"({2 * args.eye_w}x{args.eye_h})" + (f", wrist PUB :55556 ({args.wrist_left}) :55557 ({args.wrist_right}) "
                                                   f"{args.wrist_w}x{args.wrist_h}" if args.wrist else ""), flush=True)
        while True:
            for _, pipe in pipes:
                _check_bus(pipe, 0.3)
    except KeyboardInterrupt:
        pass
    finally:
        for _, pipe in reversed(pipes):
            pipe.set_state(Gst.State.NULL)


def _check_bus(pipe, timeout_s):
    msg = pipe.get_bus().timed_pop_filtered(int(timeout_s * Gst.SECOND), Gst.MessageType.ERROR | Gst.MessageType.EOS)
    if msg is None:
        return
    if msg.type == Gst.MessageType.ERROR:
        err, dbg = msg.parse_error()
        if "Correctable" in str(dbg):                   # Argus reports these when both sensors start; stream continues
            print(f"[thor-cam] ignoring correctable Argus error: {err.message}", flush=True)
            return
        raise SystemExit(f"[thor-cam] GStreamer error: {err} ({dbg})")
    raise SystemExit("[thor-cam] EOS")


if __name__ == "__main__":
    main()
