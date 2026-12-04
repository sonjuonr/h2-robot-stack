"""Move the H2 arms to the collection home pose (or zero) and hold it, without running the teleop.

Same safety situation as the teleop: debug mode (legs held at kp 300), so the H2 must hang on the gantry.
Run on PC2 in the h2tele env, from xr_teleoperate/teleop:

    python h2_real/go_home.py                     # h2_real/home_pose.json, else the built-in chest pose
    python h2_real/go_home.py --pose zero         # teleop exit pose (forearms level at the waist)
    python h2_real/go_home.py --show              # print the target and the current arm pose, move nothing

Holds the pose until Ctrl-C; on Ctrl-C it keeps commanding the last pose for 1 s and exits (the arms then
stay at their last lowcmd until something else takes over).
"""
import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TELEOP = os.path.dirname(HERE)
sys.path.insert(0, os.path.dirname(TELEOP))
sys.path.insert(0, TELEOP)
os.chdir(TELEOP)                                          # H2_ArmIK loads ../assets relative to teleop/
xml = os.path.join(os.path.dirname(TELEOP), "cyclonedds.xml")
if os.path.exists(xml):
    os.environ["CYCLONEDDS_URI"] = xml

from unitree_sdk2py.core.channel import ChannelFactoryInitialize  # noqa: E402
from teleop.robot_control.robot_arm import H2_ArmController       # noqa: E402
from teleop.robot_control.robot_arm_ik import H2_ArmIK            # noqa: E402
from teleop.utils.collect_session import load_home_q, min_jerk    # noqa: E402
from teleop.utils.motion_switcher import MotionSwitcher           # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pose", default=os.path.join(HERE, "home_pose.json"), help="JSON file, or 'zero'")
    ap.add_argument("--vmax", type=float, default=0.5, help="peak joint speed of the min-jerk move (rad/s)")
    ap.add_argument("--network-interface", default="eth0")
    ap.add_argument("--hands-payload", action="store_true", default=True, help="Sharpa mass in the gravity feed-forward")
    ap.add_argument("--show", action="store_true", help="print target and current pose only")
    ap.add_argument("--yes", action="store_true", help="skip the gantry confirmation")
    args = ap.parse_args()

    target = np.zeros(14) if args.pose == "zero" else load_home_q(args.pose)
    np.set_printoptions(precision=3, suppress=True)
    print("target (rad):", target)
    if not args.show and not args.yes:
        if input("H2 on the gantry, feet off the ground, someone at the e-stop? [y/N] ").strip().lower() != "y":
            return
    ChannelFactoryInitialize(0, networkInterface=args.network_interface)
    if args.show:
        from unitree_sdk2py.core.channel import ChannelSubscriber
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_
        sub = ChannelSubscriber("rt/lowstate", LowState_)
        sub.Init()
        msg = None
        for _ in range(50):
            msg = sub.Read()
            if msg is not None:
                break
            time.sleep(0.05)
        if msg is None:
            print("no rt/lowstate")
            return
        q = np.array([msg.motor_state[i].q for i in range(15, 29)])
        print("current (rad):", q, "\nmax |current - target|:", np.abs(q - target).max().round(3))
        return

    status, _ = MotionSwitcher().Enter_Debug_Mode()
    print("debug mode:", "ok" if status == 0 else f"status {status}")
    ik = H2_ArmIK(hand_payload=args.hands_payload)
    arm = H2_ArmController(motion_mode=False, simulation_mode=False, velocity_limit=3.0)
    q0 = arm.get_current_dual_arm_q()
    T = max(1.5, 1.875 * float(np.max(np.abs(target - q0))) / args.vmax)
    print(f"moving over {T:.1f} s ...")
    t0 = time.time()
    try:
        while True:
            s = min_jerk((time.time() - t0) / T)
            q = q0 + s * (target - q0)
            arm.ctrl_dual_arm(q, ik.gravity_tau(q))
            if s >= 1.0 and int(time.time() * 2) % 4 == 0:
                err = np.abs(arm.get_current_dual_arm_q() - target).max()
                print(f"\rholding, max |q - target| {np.degrees(err):.1f} deg   (Ctrl-C to exit)", end="", flush=True)
            time.sleep(0.02)
    except KeyboardInterrupt:
        print()
        t1 = time.time()
        while time.time() - t1 < 1.0:
            arm.ctrl_dual_arm(target, ik.gravity_tau(target))
            time.sleep(0.02)


if __name__ == "__main__":
    main()
