#!/usr/bin/env python3
"""Read-only Sharpa tactile probe: what does fetch_tactile_frame() return on this SDK / firmware?

Never enables motors, never sends joint targets, never calibrates. Refuses if the hand is enabled (another
controller owns it). Stop thor_sharpa_hand_server.py first (one SDK session per hand).
Needs the tactile receiver alias for that hand (RUNBOOK, sudo): right 192.168.123.240 on eth10, left 192.168.124.240 on eth11.

    cd ~/sharpa-hands/scripts && bash sharpa-python.sh ~/h2_teleop/sharpa_tactile_probe.py --hand left [--seconds 5]

Prints the SDK's tactile summary, the type and every attribute of the first frame per channel, then field
shapes/dtypes/ranges and the achieved fetch rate; saves samples to ~/h2_teleop/tactile_probe/<side>_<time>/.
Press a fingertip during the run to see which channel is which finger.
"""
import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tactile_wire as tw                                         # noqa: E402

HANDS = {"right": "C755983AC757", "left": "C65C903AC65F"}


def describe(obj, depth=0):
    pad = "  " * depth
    if isinstance(obj, dict) or isinstance(obj, (list, tuple)) and depth < 6:
        items = obj.items() if isinstance(obj, dict) else enumerate(obj)
        print(f"{pad}{type(obj).__name__} len {len(obj)}")
        for k, v in list(items)[:40]:
            a = tw._to_array(v) if not isinstance(v, (dict, list, tuple)) else None
            if a is not None:
                print(f"{pad}  [{k!r}]: array {a.dtype} {a.shape} min {a.min():.4g} max {a.max():.4g}")
            elif isinstance(v, (dict, list, tuple)):
                print(f"{pad}  [{k!r}]:")
                describe(v, depth + 2)
            else:
                print(f"{pad}  [{k!r}]: {type(v).__module__}.{type(v).__name__} {str(v)[:100]}")
                if not isinstance(v, (str, int, float, bool, type(None))) and depth < 4:
                    describe(v, depth + 2)
        return
    print(f"{pad}type {type(obj).__module__}.{type(obj).__name__}")
    for k in dir(obj):
        if k.startswith("_"):
            continue
        try:
            v = getattr(obj, k)
        except Exception as e:
            print(f"{pad}  {k}: <error {e}>")
            continue
        if callable(v):
            print(f"{pad}  {k}()")
            continue
        a = tw._to_array(v)
        if a is not None:
            print(f"{pad}  {k}: array {a.dtype} {a.shape} min {a.min():.4g} max {a.max():.4g}")
        else:
            print(f"{pad}  {k}: {type(v).__name__} {str(v)[:80]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hand", choices=HANDS, required=True)
    ap.add_argument("--seconds", type=float, default=5.0)
    ap.add_argument("--no-start", action="store_true", help="skip wave.start()")
    ap.add_argument("--helpers", default=os.path.expanduser("~/sharpa-hands/scripts"))
    args = ap.parse_args()
    sys.path.insert(0, args.helpers)
    from sharpa_discovery_only import SdkLease
    import sharpa

    out = os.path.expanduser(f"~/h2_teleop/tactile_probe/{args.hand}_{time.strftime('%Y%m%d_%H%M%S')}")
    os.makedirs(out, exist_ok=True)
    serial = HANDS[args.hand]
    with SdkLease():
        cfg = sharpa.SharpaWaveConfig()
        cfg.disable_tactile = False
        cfg.disable_sync_time = True
        mgr = sharpa.SharpaWaveManager.get_instance()
        t_end = time.monotonic() + 5
        while time.monotonic() < t_end and serial not in {str(i.sn) for i in mgr.get_all_devices()}:
            time.sleep(0.1)
        wave = mgr.connect(serial, cfg)
        try:
            err, on = wave.get_enable_state()
            if int(err.code) != 0 or on:
                sys.exit("hand is enabled or unreadable - another controller owns it; not probing")
            for name in ("get_device_info_json", "tactile_summary", "get_stream_listen_ports_json", "is_tactile_ready"):
                try:
                    print(f"{name}: {getattr(wave, name)()}")
                except Exception as e:
                    print(f"{name}: <error {e}>")
            if not args.no_start:
                print("start ->", wave.start())
                err, on = wave.get_enable_state()
                if on:
                    print("!!! motors enabled after start(); disabling")
                    wave.set_enable_state(False)
                    sys.exit(1)
            time.sleep(1.0)
            print("is_tactile_ready:", getattr(wave, "is_tactile_ready", lambda: "n/a")())
            chans = tw.CHANNELS[args.hand]
            first = {}
            n, samples = 0, {ch: [] for ch in chans}
            t0 = time.monotonic()
            while time.monotonic() - t0 < args.seconds:
                for ch in chans:
                    ret = wave.fetch_tactile_frame(ch)
                    if ch not in first:
                        first[ch] = ret
                        print(f"\n=== channel {ch}: first fetch_tactile_frame() result")
                        if isinstance(ret, tuple):
                            for i, r in enumerate(ret):
                                print(f"  [{i}]"); describe(r, 2)
                        else:
                            describe(ret, 1)
                    f = tw.frame_fields(ret, raw=True)
                    if f:
                        samples[ch].append(f)
                n += 1
                time.sleep(0.005)
            dt = time.monotonic() - t0
            print(f"\n{n} polling rounds in {dt:.1f} s ({n / dt:.0f} Hz per channel)")
            for ch in chans:
                s = samples[ch]
                if not s:
                    print(f"ch{ch}: NO DATA")
                    continue
                print(f"ch{ch}: {len(s)} frames, fields:")
                for k, a in s[-1].items():
                    changes = sum(1 for i in range(1, len(s)) if k in s[i] and not np.array_equal(s[i][k], s[i - 1][k]))
                    print(f"   {k:20s} {str(a.dtype):8s} {str(a.shape):14s} min {a.min():.4g} max {a.max():.4g}  "
                          f"changed in {changes}/{len(s) - 1} polls")
                np.savez(os.path.join(out, f"ch{ch}_last.npz"), **s[-1])   # previews are made on parklab (Thor cv2 is broken by numpy 2.5)
            print("saved samples to", out)
        finally:
            try:
                wave.stop()
            except Exception:
                pass
            mgr.disconnect(serial)


if __name__ == "__main__":
    main()
