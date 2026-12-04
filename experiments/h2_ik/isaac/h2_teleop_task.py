"""H2 + Sharpa Wave bottle scene for Isaac Lab XR teleop (Isaac Teleop + CloudXR).

Modelled on Isaac Lab's Isaac-PickPlace-G1-InspireFTP-Abs-v0, with:
  * robot: h2_ik/h2_sharpa.urdf (31 body + 2x22 Sharpa DoF), pelvis fixed, facing +y
    (the XR operator's forward), bottle on a table in front;
  * arms: Pink IK on <side>_wrist_yaw_link following the operator's wrists (Se3AbsRetargeter);
  * fingers: Isaac Teleop's SharpaHandRetargeter (Pink IK on the official Sharpa MJCF, from
    robotic_grounding); its joint names match the URDF;
  * 60 Hz control (G1 demo: 20 Hz) and tracking active at start (no START press needed).

    CLOUDXR_ATTACH=1 isaac/run.sh /opt/isaaclab/scripts/environments/teleoperation/teleop_se3_agent.py \
        --task Isaac-H2-Sharpa-Bottle-Teleop-v0 --xr --external_callback h2_teleop_task.register
"""
import os
import tempfile

import gymnasium as gym
from isaaclab_physx.physics import PhysxCfg
from isaaclab_teleop.isaac_teleop_cfg import IsaacTeleopCfg
from isaaclab_teleop.xr_cfg import XrCfg

import isaaclab.envs.mdp as base_mdp
import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.controllers.pink_ik import FrameTaskCfg, NullSpacePostureTaskCfg, PinkIKControllerCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.envs.mdp.actions.pink_actions_cfg import PinkInverseKinematicsActionCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils.configclass import configclass

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # h2_ik
URDF = os.path.join(HERE, "h2_sharpa.urdf")
PELVIS_Z = 1.039
YAW90 = (0.0, 0.0, 0.7071068, 0.7071068)  # xyzw: robot +x -> world +y
BOTTLE_R, BOTTLE_H = 0.08, 0.25
BOTTLE_POS = (0.0, 0.45, PELVIS_Z + 0.13 + 0.001)  # same height/reach as h2_teleop_sim.py
TABLE_TOP = PELVIS_Z + 0.13 - BOTTLE_H / 2

SIDES = ("left", "right")
ARM = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")
HAND = ("thumb_CMC_FE", "thumb_CMC_AA", "thumb_MCP_FE", "thumb_MCP_AA", "thumb_IP",
        "index_MCP_FE", "index_MCP_AA", "index_PIP", "index_DIP",
        "middle_MCP_FE", "middle_MCP_AA", "middle_PIP", "middle_DIP",
        "ring_MCP_FE", "ring_MCP_AA", "ring_PIP", "ring_DIP",
        "pinky_CMC", "pinky_MCP_FE", "pinky_MCP_AA", "pinky_PIP", "pinky_DIP")
HAND_JOINTS = [f"{s}_{j}" for s in SIDES for j in HAND]  # 44, left then right (Sharpa SDK order)
EEF = {s: f"{s}_wrist_yaw_link" for s in SIDES}


def _build_pipeline():
    """Operator wrists -> Pink IK targets, operator fingers -> Sharpa joints, flattened to
    [left_wrist(7), right_wrist(7), HAND_JOINTS(44)] (the Pink action's layout)."""
    import importlib.resources

    from isaacteleop.retargeters import Se3AbsRetargeter, Se3RetargeterConfig, TensorReorderer
    from isaacteleop.retargeters.sharpa_hand_retargeter import SharpaHandRetargeter, SharpaHandRetargeterConfig
    from isaacteleop.retargeting_engine.deviceio_source_nodes import HandsSource
    from isaacteleop.retargeting_engine.interface import OutputCombiner, ValueInput
    from isaacteleop.retargeting_engine.tensor_types import TransformMatrix

    hands = HandsSource(name="hands")
    world_T_anchor = ValueInput("world_T_anchor", TransformMatrix())
    hands_w = hands.transformed(world_T_anchor.output(ValueInput.VALUE))
    src = {"left": HandsSource.LEFT, "right": HandsSource.RIGHT}

    # OpenXR wrist frame -> H2 wrist_yaw_link frame. Derived from "forearm forward, palm medial"
    # (H2 zero pose); identical to the G1 demo's offsets since both use the same wrist convention.
    rpy = {"left": (0.0, 90.0, 0.0), "right": (180.0, -90.0, 0.0)}
    ee, fingers = {}, {}
    xmls = importlib.resources.files("robotic_grounding") / "assets" / "xmls" / "sharpawave"
    for s in SIDES:
        se3 = Se3AbsRetargeter(Se3RetargeterConfig(
            input_device=src[s], zero_out_xy_rotation=False, use_wrist_rotation=True, use_wrist_position=True,
            target_offset_roll=rpy[s][0], target_offset_pitch=rpy[s][1], target_offset_yaw=rpy[s][2]),
            name=f"{s}_ee_pose")
        ee[s] = se3.connect({src[s]: hands_w.output(src[s])})
        hand = SharpaHandRetargeter(SharpaHandRetargeterConfig(
            robot_asset_path=str(xmls / f"{s}_sharpawave_nomesh.xml"), hand_side=s,
            hand_joint_names=[f"{s}_{j}" for j in HAND]), name=f"{s}_hand")
        fingers[s] = hand.connect({src[s]: hands.output(src[s])})

    pose = {s: [f"{s[0]}_{k}" for k in ("pos_x", "pos_y", "pos_z", "quat_x", "quat_y", "quat_z", "quat_w")]
            for s in SIDES}
    reorder = TensorReorderer(
        input_config={"left_ee_pose": pose["left"], "right_ee_pose": pose["right"],
                      "left_hand_joints": HAND_JOINTS[:22], "right_hand_joints": HAND_JOINTS[22:]},
        output_order=pose["left"] + pose["right"] + HAND_JOINTS,
        name="action_reorderer",
        input_types={"left_ee_pose": "array", "right_ee_pose": "array",
                     "left_hand_joints": "scalar", "right_hand_joints": "scalar"})
    out = reorder.connect({"left_ee_pose": ee["left"].output("ee_pose"),
                           "right_ee_pose": ee["right"].output("ee_pose"),
                           "left_hand_joints": fingers["left"].output("hand_joints"),
                           "right_hand_joints": fingers["right"].output("hand_joints")})
    return OutputCombiner({"action": out.output("output")})


H2_SHARPA_CFG = ArticulationCfg(
    prim_path="/World/envs/env_.*/Robot",
    spawn=sim_utils.UrdfFileCfg(
        asset_path=URDF, fix_base=True, usd_dir=os.path.join(HERE, "isaac/usd"), force_usd_conversion=False,
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False, solver_position_iteration_count=16, solver_velocity_iteration_count=4),
    ),
    init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, PELVIS_Z), rot=YAW90, joint_pos={".*": 0.0},
                                               joint_vel={".*": 0.0}),
    actuators={
        "body": ImplicitActuatorCfg(joint_names_expr=[".*_hip_.*", ".*_knee_joint", ".*_ankle_.*", "waist_.*", "head_.*"],
                                    stiffness=1000.0, damping=100.0),
        "arms": ImplicitActuatorCfg(joint_names_expr=[".*_shoulder_.*", ".*_elbow_joint", ".*_wrist_.*"],
                                    stiffness=400.0, damping=40.0),
        "hands": ImplicitActuatorCfg(joint_names_expr=[".*_(thumb|index|middle|ring|pinky)_.*"],
                                     stiffness=4.0, damping=0.2, effort_limit_sim=2.0),
    },
)


@configclass
class SceneCfg(InteractiveSceneCfg):
    robot: ArticulationCfg = H2_SHARPA_CFG
    table = AssetBaseCfg(
        prim_path="/World/envs/env_.*/Table",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.45, TABLE_TOP - 0.02)),
        spawn=sim_utils.CuboidCfg(size=(0.90, 0.40, 0.04), collision_props=sim_utils.CollisionPropertiesCfg(),
                                  rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
                                  visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.55, 0.42, 0.3))),
    )
    object = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Object",
        init_state=RigidObjectCfg.InitialStateCfg(pos=BOTTLE_POS),
        spawn=sim_utils.CylinderCfg(
            radius=BOTTLE_R, height=BOTTLE_H, axis="Z",
            rigid_props=sim_utils.RigidBodyPropertiesCfg(),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.3),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=1.2, dynamic_friction=1.2),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.1, 0.45, 0.85))),
    )
    ground = AssetBaseCfg(prim_path="/World/GroundPlane", spawn=sim_utils.GroundPlaneCfg())
    light = AssetBaseCfg(prim_path="/World/light", spawn=sim_utils.DomeLightCfg(color=(0.8, 0.8, 0.8), intensity=3000.0))


@configclass
class ActionsCfg:
    pink_ik_cfg = PinkInverseKinematicsActionCfg(
        pink_controlled_joint_names=[f".*_{j}_joint" for j in ARM],
        hand_joint_names=HAND_JOINTS,
        target_eef_link_names={"left_wrist": EEF["left"], "right_wrist": EEF["right"]},
        asset_name="robot",
        controller=PinkIKControllerCfg(
            articulation_name="robot",
            base_link_name="pelvis",
            urdf_path=URDF,
            num_hand_joints=len(HAND_JOINTS),
            show_ik_warnings=False,
            fail_on_joint_limit_violation=False,
            variable_input_tasks=[
                FrameTaskCfg(frame=EEF["left"], position_cost=8.0, orientation_cost=2.0, lm_damping=10, gain=0.8),
                FrameTaskCfg(frame=EEF["right"], position_cost=8.0, orientation_cost=2.0, lm_damping=10, gain=0.8),
                NullSpacePostureTaskCfg(
                    cost=0.5, lm_damping=1, controlled_frames=[EEF["left"], EEF["right"]],
                    controlled_joints=[f"{s}_{j}_joint" for s in SIDES
                                       for j in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw")],
                    gain=0.3),
            ],
            fixed_input_tasks=[],
        ),
        enable_gravity_compensation=False,
    )


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        actions = ObsTerm(func=base_mdp.last_action)
        robot_joint_pos = ObsTerm(func=base_mdp.joint_pos, params={"asset_cfg": SceneEntityCfg("robot")})
        object_pos = ObsTerm(func=base_mdp.root_pos_w, params={"asset_cfg": SceneEntityCfg("object")})

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = False

    policy: PolicyCfg = PolicyCfg()


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=base_mdp.time_out, time_out=True)
    object_dropping = DoneTerm(func=base_mdp.root_height_below_minimum,
                               params={"minimum_height": TABLE_TOP - 0.15, "asset_cfg": SceneEntityCfg("object")})


@configclass
class EventCfg:
    reset_all = EventTerm(func=base_mdp.reset_scene_to_default, mode="reset")


@configclass
class H2SharpaTeleopEnvCfg(ManagerBasedRLEnvCfg):
    scene: SceneCfg = SceneCfg(num_envs=1, env_spacing=2.5, replicate_physics=True)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events = EventCfg()
    commands = None
    rewards = None
    curriculum = None

    # Hold pose before tracking starts: wrists at the H2 zero pose (pelvis frame (0.252, +-0.183, 0.215)
    # rotated to face +y), identity link orientation rotated by YAW90; hands open.
    idle_action = ([-0.183, 0.252, PELVIS_Z + 0.215, *YAW90] + [0.183, 0.252, PELVIS_Z + 0.215, *YAW90]
                   + [0.0] * len(HAND_JOINTS))

    def __post_init__(self):
        self.decimation = 2  # 120 Hz physics, 60 Hz control
        self.episode_length_s = 600.0
        self.sim.dt = 1 / 120
        self.sim.render_interval = 2
        self.sim.physics = PhysxCfg(gpu_found_lost_pairs_capacity=2**26,
                                    gpu_found_lost_aggregate_pairs_capacity=2**25)
        self.actions.pink_ik_cfg.controller.urdf_output_dir = tempfile.gettempdir()
        # XR origin (operator's floor point) at the robot's feet, operator facing +y like the robot
        self.xr = XrCfg(anchor_pos=(0.0, 0.0, 0.0), anchor_rot=(0.0, 0.0, 0.0, 1.0))
        self.isaac_teleop = IsaacTeleopCfg(pipeline_builder=_build_pipeline, sim_device=self.sim.device,
                                           xr_cfg=self.xr, teleoperation_active_default=True)


TASK_ID = "Isaac-H2-Sharpa-Bottle-Teleop-v0"


def register():
    """--external_callback hook: register the task; returns no extra CLI args."""
    if TASK_ID not in gym.registry:
        gym.register(id=TASK_ID, entry_point="isaaclab.envs:ManagerBasedRLEnv", disable_env_checker=True,
                     kwargs={"env_cfg_entry_point": f"{__name__}:H2SharpaTeleopEnvCfg"})
    return []
