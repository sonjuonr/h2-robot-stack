"""Print PICO head/controller tracking from PC Service; sends nothing to any robot.

Run after PC Service is up and XRoboToolkit on the headset is connected with Send on.
"""
import argparse
import time

import xrobotoolkit_sdk as xrt


def fmt(pose):
    return " ".join(f"{v:+.3f}" for v in pose[:3])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seconds", type=float, default=30.0)
    parser.add_argument("--hz", type=float, default=10.0)
    args = parser.parse_args()

    xrt.init()
    try:
        start, last_ts, updates, polls = time.time(), None, 0, 0
        while time.time() - start < args.seconds:
            ts = xrt.get_time_stamp_ns()
            polls += 1
            if ts != last_ts:
                updates += 1
                last_ts = ts
            print(f"ts={ts} head={fmt(xrt.get_headset_pose())} "
                  f"L={fmt(xrt.get_left_controller_pose())} grip={xrt.get_left_grip():.2f} trig={xrt.get_left_trigger():.2f} "
                  f"R={fmt(xrt.get_right_controller_pose())} grip={xrt.get_right_grip():.2f} trig={xrt.get_right_trigger():.2f}",
                  flush=True)
            time.sleep(1.0 / args.hz)
        print(f"timestamp changed in {updates}/{polls} polls; 0 means no data is arriving")
    finally:
        xrt.close()


if __name__ == "__main__":
    main()
