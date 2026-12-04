#!/usr/bin/env python3
import time
import argparse
import json
import os
import sys
import numpy as np

# Setup paths
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)

# Set CYCLONEDDS_URI
xml_path = os.path.join(parent_dir, "cyclonedds.xml")
if os.path.exists(xml_path):
    os.environ["CYCLONEDDS_URI"] = xml_path

from unitree_sdk2py.core.channel import ChannelPublisher, ChannelFactoryInitialize
from unitree_sdk2py.idl.unitree_go.msg.dds_ import MotorCmds_
from unitree_sdk2py.idl.default import unitree_go_msg_dds__MotorCmd_

from teleop.robot_control.robot_arm import G1_29_ArmController, G1_23_ArmController
from teleop.robot_control.robot_hand_inspire import Inspire_Left_Hand_JointIndex, Inspire_Right_Hand_JointIndex
from teleop.utils.motion_switcher import MotionSwitcher

def load_episode_data(json_path):
    if not os.path.exists(json_path):
        # Check if they passed directory instead of file
        if os.path.isdir(json_path):
            test_path = os.path.join(json_path, "data.json")
            if os.path.exists(test_path):
                json_path = test_path
            else:
                raise FileNotFoundError(f"data.json not found in directory: {json_path}")
        else:
            raise FileNotFoundError(f"File not found: {json_path}")

    with open(json_path, 'r', encoding='utf-8') as f:
        content = f.read().strip()
    
    try:
        data_dict = json.loads(content)
        frequency = data_dict.get("info", {}).get("image", {}).get("fps", 30.0)
        return data_dict.get("data", []), frequency
    except json.JSONDecodeError:
        print("Warning: JSON was not closed properly. Running robust recovery parser...")
        # Recover frequency
        frequency = 30.0
        fps_start = content.find('"fps":')
        if fps_start != -1:
            fps_end = content.find(',', fps_start)
            if fps_end != -1:
                try:
                    frequency = float(content[fps_start+6:fps_end].strip())
                except:
                    pass

        data_items = []
        data_start_idx = content.find('"data": [')
        if data_start_idx == -1:
            data_start_idx = content.find("'data': [")
        if data_start_idx != -1:
            content = content[data_start_idx + 9:]
        
        brace_count = 0
        current_obj_chars = []
        for char in content:
            if char == '{':
                brace_count += 1
            if brace_count > 0:
                current_obj_chars.append(char)
            if char == '}':
                brace_count -= 1
                if brace_count == 0:
                    obj_str = "".join(current_obj_chars)
                    obj_str = obj_str.strip().rstrip(',')
                    try:
                        obj = json.loads(obj_str)
                        data_items.append(obj)
                    except:
                        pass
                    current_obj_chars = []
        return data_items, frequency

def main():
    parser = argparse.ArgumentParser(description="Playback recorded robot trajectory.")
    parser.add_argument("episode_path", type=str, help="Path to episode data.json file or folder")
    parser.add_argument("--network-interface", type=str, default=None, help="Network interface for DDS (e.g. eth0)")
    parser.add_argument("--arm", type=str, choices=["G1_29", "G1_23"], default="G1_29", help="G1 Arm controller type")
    parser.add_argument("--frequency", type=float, default=None, help="Override playback frequency (Hz)")
    parser.add_argument("--motion", action="store_true", help="Enable motion mode (skips debug mode, publishes to rt/arm_sdk)")
    args = parser.parse_args()

    print(f"Loading episode data from: {args.episode_path}")
    frames, file_freq = load_episode_data(args.episode_path)
    
    if len(frames) == 0:
        print("Error: No frames found in the recording!")
        sys.exit(1)
        
    frequency = args.frequency if args.frequency is not None else file_freq
    print(f"Loaded {len(frames)} frames. Target playback frequency: {frequency} Hz")

    # Initialize DDS
    print(f"Initializing DDS on interface: {args.network_interface}")
    ChannelFactoryInitialize(0, networkInterface=args.network_interface)

    # Enter Debug Mode if not in motion mode
    if not args.motion:
        print("Entering Debug Mode...")
        motion_switcher = MotionSwitcher()
        status, result = motion_switcher.Enter_Debug_Mode()
        if status == 0:
            print("Successfully entered Debug Mode.")
        else:
            print(f"Failed to enter Debug Mode (status: {status}). Proceeding anyway...")
    else:
        print("Motion mode enabled. Skipping low-level debug mode switch so legs stay active.")

    # Initialize Arm Controller
    print("Initializing Arm Controller...")
    if args.arm == "G1_29":
        arm_ctrl = G1_29_ArmController(motion_mode=args.motion, simulation_mode=False)
    else:
        arm_ctrl = G1_23_ArmController(motion_mode=args.motion, simulation_mode=False)

    # Initialize Hand Publisher
    print("Initializing Hand Publisher...")
    hand_pub = ChannelPublisher("rt/inspire/cmd", MotorCmds_)
    hand_pub.Init()

    # Pre-build hand cmd message
    hand_msg = MotorCmds_()
    hand_msg.cmds = [unitree_go_msg_dds__MotorCmd_() for _ in range(12)]
    # Initialize all hand motor commands to 1.0 (fully open) as default
    for id in range(12):
        hand_msg.cmds[id].q = 1.0

    # Extract first frame targets
    first_frame = frames[0]
    left_arm_action = first_frame["actions"]["left_arm"]["qpos"]
    right_arm_action = first_frame["actions"]["right_arm"]["qpos"]
    first_arm_q = np.array(left_arm_action + right_arm_action)

    first_left_hand_q = first_frame["actions"].get("left_ee", {}).get("qpos", [1.0]*6)
    first_right_hand_q = first_frame["actions"].get("right_ee", {}).get("qpos", [1.0]*6)

    # Safe transition from current posture to first frame posture
    print("Executing gentle transition to start posture (3 seconds)...")
    # Set speed limit low during transition
    arm_ctrl.arm_velocity_limit = 2.0
    
    transition_steps = int(3.0 * 30.0) # 3 seconds at 30Hz
    for step in range(transition_steps):
        # Set arm target
        arm_ctrl.ctrl_dual_arm(first_arm_q, np.zeros(14))
        
        # Set hand target
        for idx, id in enumerate(Inspire_Left_Hand_JointIndex):
            hand_msg.cmds[id].q = first_left_hand_q[idx]
        for idx, id in enumerate(Inspire_Right_Hand_JointIndex):
            hand_msg.cmds[id].q = first_right_hand_q[idx]
            
        hand_pub.Write(hand_msg)
        time.sleep(1.0 / 30.0)

    print("Ramping up velocity limits and starting playback in 1 second...")
    time.sleep(1.0)
    
    # Reset velocity limits and enable gradual speed maximum
    arm_ctrl.speed_gradual_max(t=3.0)

    print("----------------------------------------------------------------")
    print("🟢 PLAYBACK STARTED! Press Ctrl+C to stop.")
    print("----------------------------------------------------------------")

    playback_period = 1.0 / frequency
    try:
        for idx, frame in enumerate(frames):
            start_time = time.time()
            
            # Get targets
            left_arm_q = frame["actions"]["left_arm"]["qpos"]
            right_arm = frame["actions"]["right_arm"]["qpos"]
            arm_q = np.array(left_arm_q + right_arm)
            
            left_hand_q = frame["actions"].get("left_ee", {}).get("qpos", [1.0]*6)
            right_hand_q = frame["actions"].get("right_ee", {}).get("qpos", [1.0]*6)
            
            # Publish arm command
            arm_ctrl.ctrl_dual_arm(arm_q, np.zeros(14))
            
            # Publish hand command
            for idx_hand, id in enumerate(Inspire_Left_Hand_JointIndex):
                hand_msg.cmds[id].q = left_hand_q[idx_hand]
            for idx_hand, id in enumerate(Inspire_Right_Hand_JointIndex):
                hand_msg.cmds[id].q = right_hand_q[idx_hand]
                
            hand_pub.Write(hand_msg)
            
            # Progress print
            if idx % 30 == 0 or idx == len(frames) - 1:
                print(f" Replaying frame {idx}/{len(frames)} ({int(idx / len(frames) * 100)}%)")
                
            # Sleep to maintain frequency
            elapsed = time.time() - start_time
            sleep_time = max(0.0, playback_period - elapsed)
            time.sleep(sleep_time)

        print("\nPlayback complete! Returning arms to home position...")

    except KeyboardInterrupt:
        print("\n⛔ Playback interrupted by user! Returning arms to home position...")
    except Exception as e:
        print(f"\n❌ Error during playback: {e}")
        import traceback
        traceback.print_exc()
    finally:
        # Reset arms to home
        try:
            arm_ctrl.ctrl_dual_arm_go_home()
        except Exception as e:
            print(f"Failed to return arms to home: {e}")
            
        # Reset hands to fully open
        try:
            for id in range(12):
                hand_msg.cmds[id].q = 1.0
            hand_pub.Write(hand_msg)
            print("Hands reset to open.")
        except Exception as e:
            print(f"Failed to reset hands: {e}")
            
        print("Exiting cleanly.")

if __name__ == "__main__":
    main()
