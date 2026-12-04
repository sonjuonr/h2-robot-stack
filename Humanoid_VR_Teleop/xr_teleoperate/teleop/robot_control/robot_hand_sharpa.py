import json
import socket
import time
from multiprocessing import Process, Array, Value

import numpy as np

from teleop.robot_control.hand_retargeting import HandRetargeting, HandType

import logging_mp
logger_mp = logging_mp.getLogger(__name__)

Sharpa_Num_Motors = 22  # per hand, Sharpa SDK order (see assets/sharpa_hand/sharpa_hand.yml)

# televuer hand keypoints are in the Unitree hand convention (x: palm->back, y: middle->wrist,
# z: pinky->index (left) / index->pinky (right)). The Sharpa Wave base link <side>_hand_C_MC has
# z: wrist->middle, x: back->palm, y: index->pinky (left) / pinky->index (right). DexPilot compares
# keypoint vectors with fingertip vectors in the wrist link frame, so rotate into the Sharpa frame.
R_UNITREE_TO_SHARPA = np.array([[-1, 0, 0],
                                [0, 0, -1],
                                [0, -1, 0]], dtype=float)

# Simulation transport: h2_dds_sim_bridge.py merges these hand targets with the arm lowcmd.
kSimHandAddr = ("127.0.0.1", 47003)


class Sharpa_Controller:
    def __init__(self, left_hand_array, right_hand_array, dual_hand_data_lock = None, dual_hand_state_array = None,
                       dual_hand_action_array = None, fps = 100.0, Unit_Test = False, simulation_mode = False, xr_motion_data_ready_in = None):
        logger_mp.info("Initialize Sharpa_Controller...")
        if not simulation_mode:
            # TODO: drive the real hands through the Sharpa SDK (on the robot's PC2 / Thor).
            raise NotImplementedError("Sharpa_Controller currently supports --sim only")
        self.fps = fps
        self.hand_retargeting = HandRetargeting(HandType.SHARPA_HAND_Unit_Test if Unit_Test else HandType.SHARPA_HAND)

        hand_control_process = Process(target=self.control_process, args=(left_hand_array, right_hand_array, dual_hand_data_lock,
                                                                          dual_hand_state_array, dual_hand_action_array, xr_motion_data_ready_in))
        hand_control_process.daemon = True
        hand_control_process.start()
        logger_mp.info("Initialize Sharpa_Controller OK!")

    def control_process(self, left_hand_array, right_hand_array, dual_hand_data_lock = None, dual_hand_state_array = None,
                              dual_hand_action_array = None, xr_motion_data_ready_in = None):
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        left_q_target  = np.zeros(Sharpa_Num_Motors)
        right_q_target = np.zeros(Sharpa_Num_Motors)
        hr = self.hand_retargeting
        try:
            while True:
                start_time = time.time()
                with left_hand_array.get_lock():
                    left_hand_data  = np.array(left_hand_array[:]).reshape(25, 3).copy()
                with right_hand_array.get_lock():
                    right_hand_data = np.array(right_hand_array[:]).reshape(25, 3).copy()
                if xr_motion_data_ready_in is not None:
                    with xr_motion_data_ready_in.get_lock():
                        xr_motion_data_ready = xr_motion_data_ready_in.value
                else:
                    xr_motion_data_ready = True

                if xr_motion_data_ready:
                    left_hand_data  = left_hand_data @ R_UNITREE_TO_SHARPA.T
                    right_hand_data = right_hand_data @ R_UNITREE_TO_SHARPA.T
                    ref_left_value  = left_hand_data[hr.left_indices[1, :]] - left_hand_data[hr.left_indices[0, :]]
                    ref_right_value = right_hand_data[hr.right_indices[1, :]] - right_hand_data[hr.right_indices[0, :]]
                    left_q_target  = hr.left_retargeting.retarget(ref_left_value)[hr.left_dex_retargeting_to_hardware]
                    right_q_target = hr.right_retargeting.retarget(ref_right_value)[hr.right_dex_retargeting_to_hardware]

                action_data = np.concatenate((left_q_target, right_q_target))
                if dual_hand_state_array and dual_hand_action_array:
                    with dual_hand_data_lock:
                        dual_hand_state_array[:] = action_data  # sim: no hand feedback, report the command
                        dual_hand_action_array[:] = action_data

                sock.sendto(json.dumps({"left": left_q_target.tolist(), "right": right_q_target.tolist()}).encode(),
                            kSimHandAddr)
                time.sleep(max(0, (1 / self.fps) - (time.time() - start_time)))
        finally:
            logger_mp.info("Sharpa_Controller has been closed.")


# Cylindrical power-grasp direction (radians, Sharpa SDK order) for controller input: the trigger
# closes every finger along it. Same "wrap" preset as h2_ik/h2_ik.py; untuned against the real hand.
SHARPA_WRAP = np.radians([95, 0, 45, 0, 60,
                          85, 0, 95, 70,
                          85, 0, 95, 70,
                          85, 0, 95, 70,
                          0, 85, 0, 95, 70])


def trigger_to_grasp(trigger_value):
    """televuer trigger value (10.0 = released .. 0.0 = fully pressed) -> grasp in [0, 1]."""
    return float(np.clip((10.0 - trigger_value) / 10.0, 0.0, 1.0))


# Real hands: h2_real/thor_sharpa_hand_server.py on the Thor maps the grasp scalar onto the guide's tested
# conservative close pose (not SHARPA_WRAP) and replies with measured joint angles.
kRealHandServer = ("192.168.123.163", 47010)


class Sharpa_Controller_ctrl:
    """--input-mode controller: trigger depth closes each Sharpa hand.

    sim:  targets grasp * SHARPA_WRAP go to the Isaac bridge; state = command.
    real: the grasp scalars go to thor_sharpa_hand_server.py; state = measured joint angles (44),
          action = server-side targets (44). Use get_grasp() for the 1-D per-hand action.
    """
    def __init__(self, left_trigger_in, right_trigger_in, dual_hand_data_lock = None, dual_hand_state_array = None,
                       dual_hand_action_array = None, fps = 100.0, simulation_mode = False, xr_motion_data_ready_in = None,
                       hand_server = kRealHandServer):
        logger_mp.info("Initialize Sharpa_Controller_ctrl...")
        self.fps = fps
        self.simulation_mode = simulation_mode
        self.hand_server = hand_server
        self.grasp = Array('d', 2, lock = True)   # [output] left, right grasp command in [0, 1]
        self.server_alive = Value('b', False, lock = True)
        p = Process(target=self.control_process, args=(left_trigger_in, right_trigger_in, dual_hand_data_lock,
                                                       dual_hand_state_array, dual_hand_action_array))
        p.daemon = True
        p.start()
        if not simulation_mode:
            logger_mp.info(f"Sharpa real hands via {hand_server[0]}:{hand_server[1]} (start thor_sharpa_hand_server.py first)")
        logger_mp.info("Initialize Sharpa_Controller_ctrl OK!")

    def get_grasp(self):
        with self.grasp.get_lock():
            return list(self.grasp[:])

    def control_process(self, left_trigger_in, right_trigger_in, dual_hand_data_lock, dual_hand_state_array,
                        dual_hand_action_array):
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setblocking(False)
        seq, last_reply, warned_down = 0, time.time(), False   # 0.5 s grace before warning
        while True:
            start_time = time.time()
            with left_trigger_in.get_lock():
                left = trigger_to_grasp(left_trigger_in.value)
            with right_trigger_in.get_lock():
                right = trigger_to_grasp(right_trigger_in.value)
            with self.grasp.get_lock():
                self.grasp[:] = [left, right]

            if self.simulation_mode:
                left_q_target, right_q_target = left * SHARPA_WRAP, right * SHARPA_WRAP
                action_data = np.concatenate((left_q_target, right_q_target))
                if dual_hand_state_array and dual_hand_action_array:
                    with dual_hand_data_lock:
                        dual_hand_state_array[:] = action_data
                        dual_hand_action_array[:] = action_data
                sock.sendto(json.dumps({"left": left_q_target.tolist(), "right": right_q_target.tolist()}).encode(),
                            kSimHandAddr)
            else:
                seq += 1
                try:
                    sock.sendto(json.dumps({"seq": seq, "left": left, "right": right}).encode(), self.hand_server)
                except OSError as e:
                    logger_mp.warning(f"Sharpa hand server send failed: {e}")
                reply = None
                while True:                                     # keep only the newest state reply
                    try:
                        reply = json.loads(sock.recv(65536))
                    except (BlockingIOError, ValueError):
                        break
                if reply is not None:
                    last_reply, warned_down = start_time, False
                    hands = reply.get("hands", {})
                    if dual_hand_state_array and dual_hand_action_array and "left" in hands and "right" in hands:
                        with dual_hand_data_lock:
                            dual_hand_state_array[:] = hands["left"]["q"] + hands["right"]["q"]
                            dual_hand_action_array[:] = hands["left"]["target"] + hands["right"]["target"]
                alive = start_time - last_reply < 0.5
                with self.server_alive.get_lock():
                    self.server_alive.value = alive
                if not alive and not warned_down:
                    logger_mp.warning("No state from the Sharpa hand server (is thor_sharpa_hand_server.py running?)")
                    warned_down = True
            time.sleep(max(0, (1 / self.fps) - (time.time() - start_time)))
