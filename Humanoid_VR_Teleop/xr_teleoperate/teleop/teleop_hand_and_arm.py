import time
import argparse
import numpy as np
from multiprocessing import Value, Array, Lock
import threading
import logging_mp
logging_mp.basicConfig(level=logging_mp.INFO)
logger_mp = logging_mp.getLogger(__name__)

import os
import sys


def _fresh_io_in_forked_child():
    """Forked children (TeleVuer's vuer server, hand controllers) can inherit stdout's buffer lock or
    logging_mp's cross-process queue lock while the parent's logging thread holds it, and then hang
    on their first print/log (seen: vuer child stuck on a futex, :8012 never bound). Give the child
    its own stdout/stderr and plain stderr logging instead of the inherited queue."""
    import logging
    from logging.handlers import QueueHandler
    sys.stdout = os.fdopen(os.dup(1), "w", buffering=1)
    sys.stderr = os.fdopen(os.dup(2), "w", buffering=1)
    loggers = [logging.getLogger()] + [l for l in logging.Logger.manager.loggerDict.values()
                                       if isinstance(l, logging.Logger)]
    for lg in loggers:
        for h in list(lg.handlers):
            if isinstance(h, QueueHandler):
                lg.removeHandler(h)
    logging.getLogger().addHandler(logging.StreamHandler(sys.stderr))


os.register_at_fork(after_in_child=_fresh_io_in_forked_child)
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)

# Programmatically set CYCLONEDDS_URI to ensure the correct XML configuration is loaded
xml_path = os.path.join(parent_dir, "cyclonedds.xml")
if os.path.exists(xml_path):
    os.environ["CYCLONEDDS_URI"] = xml_path
else:
    # Fallback to local teleop dir if not found in parent
    xml_path_alt = os.path.join(current_dir, "cyclonedds.xml")
    if os.path.exists(xml_path_alt):
        os.environ["CYCLONEDDS_URI"] = xml_path_alt

from unitree_sdk2py.core.channel import ChannelFactoryInitialize # dds 
from televuer import TeleVuerWrapper
from teleop.robot_control.robot_arm import G1_29_ArmController, G1_23_ArmController, H1_2_ArmController, H1_ArmController, H2_ArmController
from teleop.robot_control.robot_arm_ik import G1_29_ArmIK, G1_23_ArmIK, H1_2_ArmIK, H1_ArmIK, H2_ArmIK
from teleimager.image_client import ImageClient
from teleop.utils.episode_writer import EpisodeWriter
from teleop.utils.collect_session import CollectSession, RemoteServer, KEY_CMDS, load_home_q, draw_overlay
from teleop.utils.ipc import IPC_Server
from teleop.utils.motion_switcher import MotionSwitcher, LocoClientWrapper, H2ArmSdk
from sshkeyboard import listen_keyboard, stop_listening

# for simulation
from unitree_sdk2py.core.channel import ChannelPublisher
from unitree_sdk2py.idl.std_msgs.msg.dds_ import String_
def publish_reset_category(category: int, publisher): # Scene Reset signal
    msg = String_(data=str(category))
    publisher.Write(msg)
    logger_mp.info(f"published reset category: {category}")

# state transition
START          = False  # Enable to start robot following VR user motion
STOP           = False  # Enable to begin system exit procedure
READY          = False  # Ready to (1) enter START state, (2) enter RECORD_RUNNING state
RECORD_RUNNING = False  # True if [Recording]
RECORD_TOGGLE  = False  # Toggle recording state
PAUSED         = False  # True if teleoperation is paused
SESSION        = None   # --collect: CollectSession (episode state machine, see utils/collect_session.py)
#  -------        ---------                -----------                -----------            ---------
#   state          [Ready]      ==>        [Recording]     ==>         [AutoSave]     -->     [Ready]
#  -------        ---------      |         -----------      |         -----------      |     ---------
#   START           True         |manual      True          |manual      True          |        True
#   READY           True         |set         False         |set         False         |auto    True
#   RECORD_RUNNING  False        |to          True          |to          False         |        False
#                                ∨                          ∨                          ∨
#   RECORD_TOGGLE   False       True          False        True          False                  False
#  -------        ---------                -----------                 -----------            ---------
#  ==> manual: when READY is True, set RECORD_TOGGLE=True to transition.
#  --> auto  : Auto-transition after saving data.

def on_press(key):
    global STOP, START, RECORD_TOGGLE, PAUSED
    if SESSION is not None and key in KEY_CMDS:
        SESSION.push(KEY_CMDS[key])
        return
    if SESSION is not None and key in ('p', 's'):
        logger_mp.warning(f"[collect] [{key}] is disabled with --collect; use a/g/f/x/m (or the PICO buttons / web remote)")
        return
    if key == 'r':
        START = True
    elif key == 'q':
        START = False
        STOP = True
    elif key == 'p':
        if START:
            PAUSED = not PAUSED
            logger_mp.info(f"⏸️  Teleoperation {'PAUSED' if PAUSED else 'RESUMED'}!")
    elif key == 's' and START == True:
        RECORD_TOGGLE = True
    else:
        logger_mp.warning(f"[on_press] {key} was pressed, but no action is defined for this key.")

def get_state() -> dict:
    """Return current heartbeat state"""
    global START, STOP, RECORD_RUNNING, READY, PAUSED
    return {
        "START": START,
        "STOP": STOP,
        "READY": READY,
        "RECORD_RUNNING": RECORD_RUNNING,
        "PAUSED": PAUSED,
    }

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    # basic control parameters
    parser.add_argument('--frequency', type = float, default = 30.0, help = 'control and record \'s frequency')
    parser.add_argument('--input-mode', type=str, choices=['hand', 'controller'], default='hand', help='Select XR device input tracking source')
    parser.add_argument('--display-mode', type=str, choices=['immersive', 'ego', 'pass-through'], default='immersive', help='Select XR device display mode')
    parser.add_argument('--arm', type=str, choices=['G1_29', 'G1_23', 'H1_2', 'H1', 'H2'], default='G1_29', help='Select arm controller')
    parser.add_argument('--ee', type=str, choices=['dex1', 'dex3', 'inspire_ftp', 'inspire_dfx', 'brainco', 'sharpa'], help='Select end effector controller')
    # network parameters
    parser.add_argument('--img-server-ip', type=str, default='192.168.123.164', help='IP address of image server, used by teleimager and televuer')
    parser.add_argument('--sharpa-server', type=str, default='192.168.123.163:47010', help='real Sharpa hands: host:port of h2_real/thor_sharpa_hand_server.py')
    parser.add_argument('--tactile', type=str, default=None, help='record Sharpa fingertip tactile from host:port (thor_sharpa_hand_server.py --tactile), e.g. 192.168.123.163:47011')
    parser.add_argument('--network-interface', type=str, default=None, help='Network interface for dds communication, e.g., eth0, wlan0. If None, use default interface.')
    # mode flags
    parser.add_argument('--motion', action = 'store_true', help = 'Enable motion control mode')
    parser.add_argument('--arm-vel-limit', type=float, default=20.0, help='H2 only: max arm joint command speed in rad/s (ramps to 1.5x after start); the P-torque lead cap is separate')
    parser.add_argument('--head-pose', type=str, default=None, help='H2 only: initial head "PITCH,YAW" in degrees (pitch>0 looks down, yaw>0 looks left); omit to keep the current pose')
    parser.add_argument('--head-speed', type=float, default=20.0, help='H2 only: right-thumbstick head speed in deg/s (adjust only while not recording)')
    parser.add_argument('--head-adjust', action='store_true', help='--collect: allow the right thumbstick to move the head between episodes (default: head locked at --head-pose)')
    parser.add_argument('--headless', action='store_true', help='Enable headless mode (no display)')
    parser.add_argument('--sim', action = 'store_true', help = 'Enable isaac simulation mode')
    parser.add_argument('--ipc', action = 'store_true', help = 'Enable IPC server to handle input; otherwise enable sshkeyboard')
    parser.add_argument('--affinity', action = 'store_true', help = 'Enable high priority and set CPU affinity mode')
    # record mode and task info
    parser.add_argument('--record', action = 'store_true', help = 'Enable data recording mode')
    parser.add_argument('--task-dir', type = str, default = './utils/data/', help = 'path to save data')
    parser.add_argument('--task-name', type = str, default = 'pick cube', help = 'task file name for recording')
    parser.add_argument('--task-goal', type = str, default = 'pick up cube.', help = 'task goal for recording at json file')
    parser.add_argument('--task-desc', type = str, default = 'task description', help = 'task description for recording at json file')
    parser.add_argument('--task-steps', type = str, default = 'step1: do this; step2: do that;', help = 'task steps for recording at json file')
    # episode collection session (H2 only): fixed home pose, start gate, save/discard, auto return home
    parser.add_argument('--collect', action='store_true', help='H2: episode collection flow (needs --record); see utils/collect_session.py')
    parser.add_argument('--home-pose', type=str, default=os.path.join(current_dir, 'h2_real', 'home_pose.json'),
                        help='--collect: JSON with the 14 arm joint angles of the home pose (built-in chest pose if missing)')
    parser.add_argument('--remote-port', type=int, default=8090, help='--collect: web remote port (phone / Mac browser)')
    parser.add_argument('--align-cm', type=float, default=6.0, help='--collect: start once both XR wrists are this close to the home wrists')
    parser.add_argument('--align-deg', type=float, default=40.0, help='--collect: ... and within this rotation')
    parser.add_argument('--operator', type=str, default='', help='--collect: operator id, stored in meta.json')
    parser.add_argument('--station', type=str, default='', help='--collect: station / location tag (H, P1, ...), stored in meta.json')
    parser.add_argument('--scene', type=str, default='', help='--collect: free-text scene note (objects, layout), stored in meta.json')
    parser.add_argument('--min-free-gb', type=float, default=20.0, help='--collect: refuse to start an episode below this free space')
    parser.add_argument('--allow-root-fs', action='store_true', help='--collect: allow --task-dir on the system disk (default: must be a separate drive, e.g. the USB disk)')
    parser.add_argument('--web-park-release-file', type=str, default=None,
                        help='H2: after parking, keep arm SDK enabled until this file is created by the operator dashboard')

    args = parser.parse_args()
    logger_mp.debug(f"args: {args}")

    try:
        # setup dds communication domains id
        if args.sim:
            ChannelFactoryInitialize(1, networkInterface=args.network_interface)
        else:
            ChannelFactoryInitialize(0, networkInterface=args.network_interface)

        # image client
        img_client = ImageClient(host=args.img_server_ip, request_bgr=True)
        camera_config = img_client.get_cam_config()
        logger_mp.debug(f"Camera config: {camera_config}")
        xr_need_local_img = not (args.display_mode == 'pass-through' or camera_config['head_camera']['enable_webrtc'])

        # televuer_wrapper: obtain hand pose data from the XR device and transmit the robot's head camera image to the XR device.
        tv_wrapper = TeleVuerWrapper(use_hand_tracking=args.input_mode == "hand", 
                                     binocular=camera_config['head_camera']['binocular'],
                                     img_shape=camera_config['head_camera']['image_shape'],
                                     # maybe should decrease fps for better performance?
                                     # https://github.com/unitreerobotics/xr_teleoperate/issues/172
                                     # display_fps=camera_config['head_camera']['fps'] ? args.frequency? 30.0?
                                     display_mode=args.display_mode,
                                     zmq=camera_config['head_camera']['enable_zmq'],
                                     webrtc=camera_config['head_camera']['enable_webrtc'],
                                     webrtc_url=f"https://{args.img_server_ip}:{camera_config['head_camera']['webrtc_port']}/offer",
                                     arm_reference_mode="head_yaw"
                                     )

        # Start key input only after TeleVuer has forked its vuer server process: forking while the
        # sshkeyboard (asyncio) thread is running left the vuer child hung before it bound :8012.
        # ipc communication mode. client usage: see utils/ipc.py
        if args.ipc:
            ipc_server = IPC_Server(on_press=on_press,get_state=get_state)
            ipc_server.start()
        # sshkeyboard communication mode
        else:
            listen_keyboard_thread = threading.Thread(target=listen_keyboard, 
                                                      kwargs={"on_press": on_press, "until": None, "sequential": False,}, 
                                                      daemon=True)
            listen_keyboard_thread.start()

        
        # motion mode (G1: Regular mode R1+X, not Running mode R2+A; H2: standing FSM 4/703 + EnableArmSDK)
        h2_arm_sdk = None
        if args.motion and args.arm == "H2" and not args.sim:
            h2_arm_sdk = H2ArmSdk()
            fsm = h2_arm_sdk.enable()
            logger_mp.info(f"[H2] arm_sdk enabled (FSM {fsm}): lower body stays with Unitree's controller")
        elif args.motion:
            if args.input_mode == "controller":
                loco_wrapper = LocoClientWrapper()
        else:
            motion_switcher = MotionSwitcher()
            status, result = motion_switcher.Enter_Debug_Mode()
            logger_mp.info(f"Enter debug mode: {'Success' if status == 0 else 'Failed'}")

        # arm
        if args.arm == "G1_29":
            arm_ik = G1_29_ArmIK()
            arm_ctrl = G1_29_ArmController(motion_mode=args.motion, simulation_mode=args.sim)
        elif args.arm == "G1_23":
            arm_ik = G1_23_ArmIK()
            arm_ctrl = G1_23_ArmController(motion_mode=args.motion, simulation_mode=args.sim)
        elif args.arm == "H1_2":
            arm_ik = H1_2_ArmIK()
            arm_ctrl = H1_2_ArmController(motion_mode=args.motion, simulation_mode=args.sim)
        elif args.arm == "H1":
            arm_ik = H1_ArmIK()
            arm_ctrl = H1_ArmController(simulation_mode=args.sim)
        elif args.arm == "H2":
            arm_ik = H2_ArmIK(hand_payload=(args.ee == "sharpa"))   # Sharpa hands: add their mass to the gravity feed-forward
            arm_ctrl = H2_ArmController(motion_mode=args.motion, simulation_mode=args.sim, velocity_limit=args.arm_vel_limit)
            if args.head_pose:
                p_deg, y_deg = (float(v) for v in args.head_pose.split(','))
                arm_ctrl.set_head_target(np.radians(p_deg), np.radians(y_deg))
                logger_mp.info(f"[head] moving to pitch {p_deg:.1f} deg, yaw {y_deg:.1f} deg")

        # H2 head: right thumbstick (controller mode, not --motion where it walks) nudges the fixed head pose.
        # Locked while an episode is recording so the head view stays constant within an episode.
        head_adjust = args.arm == "H2" and args.input_mode == "controller" and (not args.collect or args.head_adjust)
        head_last_log = [0.0]
        def adjust_head(tele_data, dt):
            if not head_adjust or RECORD_RUNNING:
                return
            x, y = tele_data.right_ctrl_thumbstickValue
            x, y = (0.0 if abs(x) < 0.2 else x), (0.0 if abs(y) < 0.2 else y)
            if x == 0.0 and y == 0.0:
                return
            rate = np.radians(args.head_speed) * dt
            pitch, yaw = arm_ctrl.get_head_target()
            # stick up (y < 0) looks up; stick right (x > 0) looks right
            pitch, yaw = arm_ctrl.set_head_target(pitch + y * rate, yaw - x * rate)
            if time.time() - head_last_log[0] > 0.5:
                head_last_log[0] = time.time()
                logger_mp.info(f"[head] pitch {np.degrees(pitch):.1f} deg, yaw {np.degrees(yaw):.1f} deg  (reuse: --head-pose {np.degrees(pitch):.0f},{np.degrees(yaw):.0f})")

        # end-effector
        xr_motion_data_ready = Value('b', False, lock=True)        # [input] whether XR hand/controller motion data has arrived
        if args.ee in ("dex3", "inspire_ftp", "inspire_dfx") and args.input_mode == "controller":
            raise ValueError(f"{args.ee} does not support controller input mode.")
        elif args.ee == "dex3":
            from teleop.robot_control.robot_hand_unitree import Dex3_1_Controller
            left_hand_pos_array = Array('d', 75, lock = True)      # [input]
            right_hand_pos_array = Array('d', 75, lock = True)     # [input]
            dual_hand_data_lock = Lock()
            dual_hand_state_array = Array('d', 14, lock = False)   # [output] current left, right hand state(14) data.
            dual_hand_action_array = Array('d', 14, lock = False)  # [output] current left, right hand action(14) data.
            hand_ctrl = Dex3_1_Controller(left_hand_pos_array, right_hand_pos_array, dual_hand_data_lock, 
                                          dual_hand_state_array, dual_hand_action_array, simulation_mode=args.sim, xr_motion_data_ready_in=xr_motion_data_ready)
        elif args.ee == "dex1":
            from teleop.robot_control.robot_hand_unitree import Dex1_1_Gripper_Controller
            left_gripper_value = Value('d', 0.0, lock=True)        # [input]
            right_gripper_value = Value('d', 0.0, lock=True)       # [input]
            dual_gripper_data_lock = Lock()
            dual_gripper_state_array = Array('d', 2, lock=False)   # current left, right gripper state(2) data.
            dual_gripper_action_array = Array('d', 2, lock=False)  # current left, right gripper action(2) data.
            gripper_ctrl = Dex1_1_Gripper_Controller(left_gripper_value, right_gripper_value, dual_gripper_data_lock, 
                                                     dual_gripper_state_array, dual_gripper_action_array, simulation_mode=args.sim, xr_motion_data_ready_in=xr_motion_data_ready)
        elif args.ee == "inspire_dfx":
            from teleop.robot_control.robot_hand_inspire import Inspire_Controller_DFX
            left_hand_pos_array = Array('d', 75, lock = True)      # [input]
            right_hand_pos_array = Array('d', 75, lock = True)     # [input]
            dual_hand_data_lock = Lock()
            dual_hand_state_array = Array('d', 12, lock = False)   # [output] current left, right hand state(12) data.
            dual_hand_action_array = Array('d', 12, lock = False)  # [output] current left, right hand action(12) data.
            hand_ctrl = Inspire_Controller_DFX(left_hand_pos_array, right_hand_pos_array, dual_hand_data_lock, dual_hand_state_array, dual_hand_action_array, simulation_mode=args.sim, xr_motion_data_ready_in=xr_motion_data_ready)
        elif args.ee == "inspire_ftp":
            from teleop.robot_control.robot_hand_inspire import Inspire_Controller_FTP
            left_hand_pos_array = Array('d', 75, lock = True)      # [input]
            right_hand_pos_array = Array('d', 75, lock = True)     # [input]
            dual_hand_data_lock = Lock()
            dual_hand_state_array = Array('d', 12, lock = False)   # [output] current left, right hand state(12) data.
            dual_hand_action_array = Array('d', 12, lock = False)  # [output] current left, right hand action(12) data.
            hand_ctrl = Inspire_Controller_FTP(left_hand_pos_array, right_hand_pos_array, dual_hand_data_lock, dual_hand_state_array, dual_hand_action_array, simulation_mode=args.sim, xr_motion_data_ready_in=xr_motion_data_ready)
        elif args.ee == "sharpa" and args.input_mode == "hand":
            from teleop.robot_control.robot_hand_sharpa import Sharpa_Controller
            left_hand_pos_array = Array('d', 75, lock = True)      # [input]
            right_hand_pos_array = Array('d', 75, lock = True)     # [input]
            dual_hand_data_lock = Lock()
            dual_hand_state_array = Array('d', 44, lock = False)   # [output] current left, right hand state(44) data.
            dual_hand_action_array = Array('d', 44, lock = False)  # [output] current left, right hand action(44) data.
            hand_ctrl = Sharpa_Controller(left_hand_pos_array, right_hand_pos_array, dual_hand_data_lock, dual_hand_state_array, dual_hand_action_array, simulation_mode=args.sim, xr_motion_data_ready_in=xr_motion_data_ready)
        elif args.ee == "sharpa" and args.input_mode == "controller":
            from teleop.robot_control.robot_hand_sharpa import Sharpa_Controller_ctrl
            left_gripper_trigger_in = Value('d', 10.0, lock=True)  # [input]
            right_gripper_trigger_in = Value('d', 10.0, lock=True) # [input]
            dual_hand_data_lock = Lock()
            dual_hand_state_array = Array('d', 44, lock = False)   # [output] current left, right hand state(44) data.
            dual_hand_action_array = Array('d', 44, lock = False)  # [output] current left, right hand action(44) data.
            sharpa_host, sharpa_port = args.sharpa_server.rsplit(':', 1)
            hand_ctrl = Sharpa_Controller_ctrl(left_gripper_trigger_in, right_gripper_trigger_in, dual_hand_data_lock,
                                               dual_hand_state_array, dual_hand_action_array, simulation_mode=args.sim, xr_motion_data_ready_in=xr_motion_data_ready,
                                               hand_server=(sharpa_host, int(sharpa_port)))
        elif args.ee == "brainco" and args.input_mode == "hand":
            from teleop.robot_control.robot_hand_brainco import Brainco_Controller_hand
            left_hand_pos_array = Array('d', 75, lock = True)      # [input]
            right_hand_pos_array = Array('d', 75, lock = True)     # [input]
            dual_hand_data_lock = Lock()
            dual_hand_state_array = Array('d', 12, lock = False)   # [output] current left, right hand state(12) data.
            dual_hand_action_array = Array('d', 12, lock = False)  # [output] current left, right hand action(12) data.
            hand_ctrl = Brainco_Controller_hand(left_hand_pos_array, right_hand_pos_array, dual_hand_data_lock, 
                                                dual_hand_state_array, dual_hand_action_array, simulation_mode=args.sim, xr_motion_data_ready_in=xr_motion_data_ready)
        elif args.ee == "brainco" and args.input_mode == "controller":
            from teleop.robot_control.robot_hand_brainco import Brainco_Controller_ctrl
            left_gripper_trigger_in = Value('d', 10.0, lock=True)  # [input]
            left_gripper_squeeze_in = Value('d', 0.0, lock=True)   # [input]
            right_gripper_trigger_in = Value('d', 10.0, lock=True) # [input]
            right_gripper_squeeze_in = Value('d', 0.0, lock=True)  # [input]
            dual_hand_data_lock = Lock()
            dual_hand_state_array = Array('d', 12, lock = False)   # [output] current left, right hand state(12) data.
            dual_hand_action_array = Array('d', 12, lock = False)  # [output] current left, right hand action(12) data.
            hand_ctrl = Brainco_Controller_ctrl(left_gripper_trigger_in, left_gripper_squeeze_in, right_gripper_trigger_in, right_gripper_squeeze_in,
                                                dual_hand_data_lock, dual_hand_state_array, dual_hand_action_array, simulation_mode=args.sim, xr_motion_data_ready_in=xr_motion_data_ready)
        else:
            pass
        
        # affinity mode (if you dont know what it is, then you probably don't need it)
        if args.affinity:
            import psutil
            p = psutil.Process(os.getpid())
            p.cpu_affinity([0,1,2,3]) # Set CPU affinity to cores 0-3
            try:
                p.nice(-20)           # Set highest priority
                logger_mp.info("Set high priority successfully.")
            except psutil.AccessDenied:
                logger_mp.warning("Failed to set high priority. Please run as root.")
                
            for child in p.children(recursive=True):
                try:
                    logger_mp.info(f"Child process {child.pid} name: {child.name()}")
                    child.cpu_affinity([5,6])
                    child.nice(-20)
                except psutil.AccessDenied:
                    pass

        # simulation mode
        if args.sim:
            reset_pose_publisher = ChannelPublisher("rt/reset_pose/cmd", String_)
            reset_pose_publisher.Init()
            from teleop.utils.sim_state_topic import start_sim_state_subscribe
            sim_state_subscriber = start_sim_state_subscribe()

        # record + headless / non-headless mode
        if args.record:
            recorder = EpisodeWriter(task_dir = os.path.join(args.task_dir, args.task_name),
                                     task_goal = args.task_goal,
                                     task_desc = args.task_desc,
                                     task_steps = args.task_steps,
                                     frequency = args.frequency, 
                                     rerun_log = not args.headless)
        tactile = None
        if args.tactile:
            from teleop.utils.tactile_client import TactileClient
            t_host, t_port = args.tactile.rsplit(':', 1)
            tactile = TactileClient(t_host, int(t_port))
        remote = None
        if args.collect:
            if not (args.record and args.arm == "H2"):
                raise ValueError("--collect needs --record and --arm H2")
            if not args.head_pose:
                raise ValueError("--collect needs --head-pose PITCH,YAW so every episode has the same head camera view")
            meta_extra = {"operator": args.operator, "station": args.station, "scene": args.scene,
                          "frequency": args.frequency, "input_mode": args.input_mode, "ee": args.ee,
                          "sim": args.sim,   # head pose: per frame in states.body
                          "tactile": args.tactile,
                          "camera_config": camera_config}
            SESSION = CollectSession(arm_ik, recorder, load_home_q(args.home_pose), args.home_pose, args.task_goal,
                                     meta_extra=meta_extra, align_cm=args.align_cm, align_deg=args.align_deg,
                                     frequency=args.frequency, min_free_gb=args.min_free_gb,
                                     allow_root_fs=args.allow_root_fs)
            remote = RemoteServer(SESSION, port=args.remote_port)
            remote.start()

        logger_mp.info("----------------------------------------------------------------")
        logger_mp.info("🟢  Press [r] to start syncing the robot with your movements.")
        logger_mp.info("⏸️  Press [p] to PAUSE / RESUME teleoperation.")
        if args.collect:
            logger_mp.info("🟡  --collect: after [r] the arms go to the home pose. PICO right A = start / save OK, "
                           "right B = save FAIL, left X = mark perturbation, hold left Y = discard "
                           "(keys a / g / f / m / x, c = capture current arm pose as home).")
        elif args.record:
            logger_mp.info("🟡  Press [s] to START or SAVE recording (toggle cycle).")
        else:
            logger_mp.info("🔵  Recording is DISABLED (run with --record to enable).")
        logger_mp.info("🔴  Press [q] to stop and exit the program.")
        logger_mp.info("⚠️  IMPORTANT: Please keep your distance and stay safe.")
        READY = True                  # now ready to (1) enter START state
        while not START and not STOP: # wait for start or stop signal.
            time.sleep(0.033)
            tele_data = tv_wrapper.get_tele_data()
            adjust_head(tele_data, 0.033)
            if args.ee == "sharpa" and args.input_mode == "controller":   # hands can be checked before [r]
                with left_gripper_trigger_in.get_lock():
                    left_gripper_trigger_in.value = tele_data.left_ctrl_triggerValue
                with right_gripper_trigger_in.get_lock():
                    right_gripper_trigger_in.value = tele_data.right_ctrl_triggerValue
            if camera_config['head_camera']['enable_zmq'] and xr_need_local_img:
                head_img = img_client.get_head_frame()
                if head_img.bgr is not None:
                    tv_wrapper.render_to_xr(head_img.bgr)

        logger_mp.info("---------------------🚀start Tracking🚀-------------------------")
        arm_ctrl.speed_gradual_max()

        head_img = None
        left_wrist_img = None
        right_wrist_img = None

        # main loop. robot start to follow VR user's motion
        was_paused = False
        while not STOP:
            start_time = time.time()
            # get image
            if camera_config['head_camera']['enable_zmq']:
                if args.record or xr_need_local_img:
                    head_img = img_client.get_head_frame()
                if xr_need_local_img and head_img.bgr is not None:
                    if SESSION is not None:
                        tv_wrapper.render_to_xr(draw_overlay(head_img.bgr, SESSION.overlay_lines(),
                                                             camera_config['head_camera']['binocular']))
                    else:
                        tv_wrapper.render_to_xr(head_img.bgr)
            if camera_config['left_wrist_camera']['enable_zmq']:
                if args.record:
                    left_wrist_img = img_client.get_left_wrist_frame()
            if camera_config['right_wrist_camera']['enable_zmq']:
                if args.record:
                    right_wrist_img = img_client.get_right_wrist_frame()

            if PAUSED:
                if not was_paused:
                    logger_mp.info("[Pause] Going home...")
                    try:
                        if h2_arm_sdk is not None:
                            arm_ctrl.ctrl_dual_arm_go_home(release=False)   # H2 standing: park, keep arm_sdk
                        else:
                            arm_ctrl.ctrl_dual_arm_go_home()
                    except Exception as e:
                        logger_mp.error(f"Failed to go home on pause: {e}")
                    was_paused = True
                
                current_time = time.time()
                time_elapsed = current_time - start_time
                sleep_time = max(0, (1 / args.frequency) - time_elapsed)
                time.sleep(sleep_time)
                continue

            if was_paused:
                logger_mp.info("[Resume] Resetting speed gradual start...")
                arm_ctrl.speed_gradual_max()
                was_paused = False

            # record mode (with --collect the session decides when episodes start and end)
            if args.record and RECORD_TOGGLE and SESSION is None:
                RECORD_TOGGLE = False
                if not RECORD_RUNNING:
                    if recorder.create_episode():
                        RECORD_RUNNING = True
                    else:
                        logger_mp.error("Failed to create episode. Recording not started.")
                else:
                    RECORD_RUNNING = False
                    recorder.save_episode()
                    if args.sim:
                        publish_reset_category(1, reset_pose_publisher)

            # get xr's tele data
            tele_data = tv_wrapper.get_tele_data()
            if args.ee in ("dex3", "inspire_ftp", "inspire_dfx", "brainco", "sharpa")  and args.input_mode == "hand":
                with left_hand_pos_array.get_lock():
                    left_hand_pos_array[:] = tele_data.left_hand_pos.flatten()
                with right_hand_pos_array.get_lock():
                    right_hand_pos_array[:] = tele_data.right_hand_pos.flatten()
            elif args.ee == "sharpa" and args.input_mode == "controller":
                hands_open = SESSION is not None and SESSION.hands_open   # 10.0 = trigger released = open
                with left_gripper_trigger_in.get_lock():
                    left_gripper_trigger_in.value = 10.0 if hands_open else tele_data.left_ctrl_triggerValue
                with right_gripper_trigger_in.get_lock():
                    right_gripper_trigger_in.value = 10.0 if hands_open else tele_data.right_ctrl_triggerValue
            elif args.ee == "brainco" and args.input_mode == "controller":
                with left_gripper_trigger_in.get_lock():
                    left_gripper_trigger_in.value = tele_data.left_ctrl_triggerValue
                with left_gripper_squeeze_in.get_lock():
                    left_gripper_squeeze_in.value = tele_data.left_ctrl_squeezeValue
                with right_gripper_trigger_in.get_lock():
                    right_gripper_trigger_in.value = tele_data.right_ctrl_triggerValue
                with right_gripper_squeeze_in.get_lock():
                    right_gripper_squeeze_in.value = tele_data.right_ctrl_squeezeValue
            elif args.ee == "dex1" and args.input_mode == "controller":
                with left_gripper_value.get_lock():
                    left_gripper_value.value = tele_data.left_ctrl_triggerValue
                with right_gripper_value.get_lock():
                    right_gripper_value.value = tele_data.right_ctrl_triggerValue
            elif args.ee == "dex1" and args.input_mode == "hand":
                with left_gripper_value.get_lock():
                    left_gripper_value.value = tele_data.left_hand_pinchValue
                with right_gripper_value.get_lock():
                    right_gripper_value.value = tele_data.right_hand_pinchValue
            else:
                pass
            with xr_motion_data_ready.get_lock():
                xr_motion_data_ready.value = tele_data.motion_data_ready
            adjust_head(tele_data, 1.0 / args.frequency)
            
            # high level control
            if args.input_mode == "controller" and args.motion and args.arm != "H2":
                # (H2: no walking / A-quit / stick damping from the teleop - the buttons belong to --collect)
                # quit teleoperate
                if tele_data.right_ctrl_aButton:
                    START = False
                    STOP = True
                # command robot to enter damping mode. soft emergency stop function
                if tele_data.left_ctrl_thumbstick and tele_data.right_ctrl_thumbstick:
                    loco_wrapper.Damp()
                # https://github.com/unitreerobotics/xr_teleoperate/issues/135, control, limit velocity to within 0.3
                loco_wrapper.Move(-tele_data.left_ctrl_thumbstickValue[1] * 0.3,
                                  -tele_data.left_ctrl_thumbstickValue[0] * 0.3,
                                  -tele_data.right_ctrl_thumbstickValue[0]* 0.3)

            # get current robot state data.
            current_lr_arm_q  = arm_ctrl.get_current_dual_arm_q()
            current_lr_arm_dq = arm_ctrl.get_current_dual_arm_dq()

            # solve ik using motor data and wrist pose, then use ik results to control arms.
            time_ik_start = time.time()
            if SESSION is not None:
                # home / align / return use the home pose; record = IK (blended in from home). sol_q is what
                # is commanded, ik_q the raw IK solution (None outside record).
                sol_q, sol_tauff, sess_info = SESSION.step(tele_data, current_lr_arm_q, current_lr_arm_dq)
                ik_q = sess_info["ik_q"]
                RECORD_RUNNING = SESSION.recording
                if args.ee == "sharpa" and not args.sim and not hand_ctrl.server_alive.value:
                    SESSION.warn("hand", "手部服务器没有回复，检查 Thor 上的 thor_sharpa_hand_server")
            else:
                sol_q, sol_tauff  = arm_ik.solve_ik(tele_data.left_wrist_pose, tele_data.right_wrist_pose, current_lr_arm_q, current_lr_arm_dq)
                ik_q = sol_q
            time_ik_end = time.time()
            logger_mp.debug(f"ik:\t{round(time_ik_end - time_ik_start, 6)}")
            arm_ctrl.ctrl_dual_arm(sol_q, sol_tauff)

            # record data
            if args.record:
                READY = recorder.is_ready() # now ready to (2) enter RECORD_RUNNING state
                # dex hand or gripper
                if args.ee == "dex3" and args.input_mode == "hand":
                    with dual_hand_data_lock:
                        left_ee_state = dual_hand_state_array[:7]
                        right_ee_state = dual_hand_state_array[-7:]
                        left_hand_action = dual_hand_action_array[:7]
                        right_hand_action = dual_hand_action_array[-7:]
                        current_body_state = []
                        current_body_action = []
                elif args.ee == "dex1" and args.input_mode == "hand":
                    with dual_gripper_data_lock:
                        left_ee_state = [dual_gripper_state_array[0]]
                        right_ee_state = [dual_gripper_state_array[1]]
                        left_hand_action = [dual_gripper_action_array[0]]
                        right_hand_action = [dual_gripper_action_array[1]]
                        current_body_state = []
                        current_body_action = []
                elif args.ee == "dex1" and args.input_mode == "controller":
                    with dual_gripper_data_lock:
                        left_ee_state = [dual_gripper_state_array[0]]
                        right_ee_state = [dual_gripper_state_array[1]]
                        left_hand_action = [dual_gripper_action_array[0]]
                        right_hand_action = [dual_gripper_action_array[1]]
                        current_body_state = arm_ctrl.get_current_motor_q().tolist()
                        current_body_action = [-tele_data.left_ctrl_thumbstickValue[1]  * 0.3,
                                               -tele_data.left_ctrl_thumbstickValue[0]  * 0.3,
                                               -tele_data.right_ctrl_thumbstickValue[0] * 0.3]
                elif (args.ee == "inspire_dfx" or args.ee == "inspire_ftp" or args.ee == "brainco") and args.input_mode == "hand":
                    with dual_hand_data_lock:
                        left_ee_state = dual_hand_state_array[:6]
                        right_ee_state = dual_hand_state_array[-6:]
                        left_hand_action = dual_hand_action_array[:6]
                        right_hand_action = dual_hand_action_array[-6:]
                        current_body_state = []
                        current_body_action = []
                elif (args.ee == "brainco" and args.input_mode == "controller"):
                    with dual_hand_data_lock:
                        left_ee_state = dual_hand_state_array[:6]
                        right_ee_state = dual_hand_state_array[-6:]
                        left_hand_action = dual_hand_action_array[:6]
                        right_hand_action = dual_hand_action_array[-6:]
                        current_body_state = arm_ctrl.get_current_motor_q().tolist()
                        current_body_action = [-tele_data.left_ctrl_thumbstickValue[1]  * 0.3,
                                               -tele_data.left_ctrl_thumbstickValue[0]  * 0.3,
                                               -tele_data.right_ctrl_thumbstickValue[0] * 0.3]
                elif args.ee == "sharpa":
                    # state: 22 joint angles per hand (measured on the real robot); action: hand mode = 22 targets,
                    # controller mode = the 1-D grasp command in [0, 1] that the trigger drives
                    with dual_hand_data_lock:
                        left_ee_state = dual_hand_state_array[:22]
                        right_ee_state = dual_hand_state_array[-22:]
                        left_hand_action = dual_hand_action_array[:22]
                        right_hand_action = dual_hand_action_array[-22:]
                    if args.input_mode == "controller":
                        left_hand_action, right_hand_action = [[g] for g in hand_ctrl.get_grasp()]
                    # body: H2 head (pitch, yaw) in rad, measured / commanded; fixed within an episode
                    current_body_state = arm_ctrl.get_current_head_q().tolist() if args.arm == "H2" else []
                    current_body_action = arm_ctrl.get_head_target().tolist() if args.arm == "H2" else []
                else:
                    left_ee_state = []
                    right_ee_state = []
                    left_hand_action = []
                    right_hand_action = []
                    current_body_state = []
                    current_body_action = []

                # arm state and action
                arm_tau = arm_ctrl.get_current_dual_arm_tau().tolist() if hasattr(arm_ctrl, "get_current_dual_arm_tau") else []
                left_arm_state  = current_lr_arm_q[:7]
                right_arm_state = current_lr_arm_q[-7:]
                left_arm_action = sol_q[:7]
                right_arm_action = sol_q[-7:]
                if RECORD_RUNNING:
                    colors = {}
                    depths = {}
                    if camera_config['head_camera']['binocular']:
                        if head_img is not None:
                            colors[f"color_{0}"] = head_img.bgr[:, :camera_config['head_camera']['image_shape'][1]//2]
                            colors[f"color_{1}"] = head_img.bgr[:, camera_config['head_camera']['image_shape'][1]//2:]
                        else:
                            logger_mp.warning("Head image is None!")
                        if camera_config['left_wrist_camera']['enable_zmq']:
                            if left_wrist_img is not None:
                                colors[f"color_{2}"] = left_wrist_img.bgr
                            else:
                                logger_mp.warning("Left wrist image is None!")
                        if camera_config['right_wrist_camera']['enable_zmq']:
                            if right_wrist_img is not None:
                                colors[f"color_{3}"] = right_wrist_img.bgr
                            else:
                                logger_mp.warning("Right wrist image is None!")
                    else:
                        if head_img is not None:
                            colors[f"color_{0}"] = head_img.bgr
                        else:
                            logger_mp.warning("Head image is None!")
                        if camera_config['left_wrist_camera']['enable_zmq']:
                            if left_wrist_img is not None:
                                colors[f"color_{1}"] = left_wrist_img.bgr
                            else:
                                logger_mp.warning("Left wrist image is None!")
                        if camera_config['right_wrist_camera']['enable_zmq']:
                            if right_wrist_img is not None:
                                colors[f"color_{2}"] = right_wrist_img.bgr
                            else:
                                logger_mp.warning("Right wrist image is None!")
                    states = {
                        "left_arm": {                                                                    
                            "qpos":   left_arm_state.tolist(),    # numpy.array -> list
                            "qvel":   current_lr_arm_dq[:7].tolist(),
                            "torque": arm_tau[:7],
                        }, 
                        "right_arm": {                                                                    
                            "qpos":   right_arm_state.tolist(),       
                            "qvel":   current_lr_arm_dq[-7:].tolist(),
                            "torque": arm_tau[7:],
                        },                        
                        "left_ee": {                                                                    
                            "qpos":   left_ee_state,           
                            "qvel":   [],                           
                            "torque": [],                          
                        }, 
                        "right_ee": {                                                                    
                            "qpos":   right_ee_state,       
                            "qvel":   [],                           
                            "torque": [],  
                        }, 
                        "body": {
                            "qpos": current_body_state,
                        }, 
                    }
                    actions = {
                        "left_arm": {                                   
                            "qpos":   left_arm_action.tolist(),       
                            "qvel":   [],       
                            "torque": [],      
                        }, 
                        "right_arm": {                                   
                            "qpos":   right_arm_action.tolist(),       
                            "qvel":   [],       
                            "torque": [],       
                        },                         
                        "left_ee": {                                   
                            "qpos":   left_hand_action,       
                            "qvel":   [],       
                            "torque": [],       
                        }, 
                        "right_ee": {                                   
                            "qpos":   right_hand_action,       
                            "qvel":   [],       
                            "torque": [], 
                        }, 
                        "body": {
                            "qpos": current_body_action,
                        }, 
                    }
                    # timing + raw teleop signals (see h2_train/DATA_SPEC.md)
                    extra = {
                        "t": start_time,                                   # loop start, wall clock (s)
                        "t_lowstate": arm_ctrl.get_lowstate_time() if hasattr(arm_ctrl, "get_lowstate_time") else None,
                        "arm_cmd_sent": arm_ctrl.get_arm_q_cmd().tolist() if hasattr(arm_ctrl, "get_arm_q_cmd") else None,
                        "arm_ik": None if ik_q is None else np.asarray(ik_q).tolist(),
                        "xr": {"ready": bool(tele_data.motion_data_ready),
                               "head": np.asarray(tele_data.head_pose).round(5).tolist(),
                               "left_wrist": np.asarray(tele_data.left_wrist_pose).round(5).tolist(),
                               "right_wrist": np.asarray(tele_data.right_wrist_pose).round(5).tolist(),
                               "left_trigger": float(tele_data.left_ctrl_triggerValue),
                               "right_trigger": float(tele_data.right_ctrl_triggerValue)},
                        "img_fps": {k: (None if v is None else round(float(v.fps), 1)) for k, v in
                                    (("head", head_img), ("left_wrist", left_wrist_img), ("right_wrist", right_wrist_img))},
                    }
                    if args.ee == "sharpa" and not args.sim:
                        extra["hand_server_alive"] = bool(hand_ctrl.server_alive.value)
                    if tactile is not None:
                        extra["tactile"], tactile_arrays = tactile.snapshot()   # meta in data.json, arrays -> tactile/<idx>.npz
                        if tactile_arrays:
                            extra["tactile_arrays"] = tactile_arrays
                        if SESSION is not None and tactile.stale():
                            SESSION.warn("tactile", "触觉数据断了，检查 Thor 上的手服务器和 .240 地址")
                    if SESSION is not None and (head_img is None or head_img.bgr is None):
                        SESSION.warn("img", "头部相机没有画面")
                    if args.sim:
                        sim_state = sim_state_subscriber.read_data()            
                        recorder.add_item(colors=colors, depths=depths, states=states, actions=actions, sim_state=sim_state, **extra)
                    else:
                        recorder.add_item(colors=colors, depths=depths, states=states, actions=actions, **extra)

            current_time = time.time()
            time_elapsed = current_time - start_time
            sleep_time = max(0, (1 / args.frequency) - time_elapsed)
            time.sleep(sleep_time)
            logger_mp.debug(f"main process sleep: {sleep_time}")

    except KeyboardInterrupt:
        logger_mp.info("⛔ KeyboardInterrupt, exiting program...")
    except Exception:
        import traceback
        logger_mp.error(traceback.format_exc())
    finally:
        try:
            if remote is not None:
                remote.stop()
        except Exception:
            pass
        h2_standing = 'h2_arm_sdk' in locals() and h2_arm_sdk is not None
        park_ok = False
        try:
            if h2_standing:
                arm_ctrl.ctrl_dual_arm_go_home(release=False)   # park (cameras clear of the hips), keep holding
            else:
                arm_ctrl.ctrl_dual_arm_go_home()
            park_ok = True
        except Exception as e:
            logger_mp.error(f"Failed to ctrl_dual_arm_go_home: {e}")
        
        try:
            if args.ipc:
                ipc_server.stop()
            else:
                stop_listening()
                listen_keyboard_thread.join()
        except Exception as e:
            logger_mp.error(f"Failed to stop keyboard listener or ipc server: {e}")
        
        try:
            if img_client is not None:
                img_client.close()
        except Exception as e:
            logger_mp.error(f"Failed to close image client: {e}")

        try:
            tv_wrapper.close()
        except Exception as e:
            logger_mp.error(f"Failed to close televuer wrapper: {e}")

        try:
            if not args.motion:
                pass
                # status, result = motion_switcher.Exit_Debug_Mode()
                # logger_mp.info(f"Exit debug mode: {'Success' if status == 3104 else 'Failed'}")
        except Exception as e:
            logger_mp.error(f"Failed to exit debug mode: {e}")

        try:
            if args.sim:
                sim_state_subscriber.stop_subscribe()
        except Exception as e:
            logger_mp.error(f"Failed to stop sim state subscriber: {e}")
        
        try:
            if args.record:
                recorder.close()
        except Exception as e:
            logger_mp.error(f"Failed to close recorder: {e}")
        if 'h2_standing' in locals() and h2_standing:
            # Arms wait at the park pose. Releasing hands them to Unitree, whose rest pose puts the wrist cameras on
            # the hips, so only release when the operator says so (e.g. right before hanging / powering off).
            if args.web_park_release_file:
                parked_file = args.web_park_release_file + ('.parked' if park_ok else '.fault')
                with open(parked_file, 'w') as marker:
                    marker.write(str(os.getpid()))
                logger_mp.info('[H2] %s; waiting for operator dashboard release',
                               'Arms parked' if park_ok else 'Park failed')
                while not os.path.exists(args.web_park_release_file):
                    time.sleep(0.2)
                os.unlink(parked_file)
                os.unlink(args.web_park_release_file)
            else:
                try:
                    input("\n[H2] Arms parked (cameras clear of the hips). Press Enter to hand them back to Unitree "
                          "(they will move to the rest pose; cameras touch the hips) ... ")
                except (EOFError, KeyboardInterrupt):
                    pass
            try:
                arm_ctrl.release_arm_sdk()
                logger_mp.info(f"[H2] DisableArmSDK -> {h2_arm_sdk.disable()}")
            except Exception as e:
                logger_mp.error(f"Failed to release / DisableArmSDK: {e}")
        logger_mp.info("✅ Finally, exiting program.")
        exit(0)
