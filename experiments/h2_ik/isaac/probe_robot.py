"""Spawn h2_sharpa.urdf in Isaac Lab and print joints / link prim paths."""
import argparse
from isaaclab.app import AppLauncher
ap = argparse.ArgumentParser(); AppLauncher.add_app_launcher_args(ap); args = ap.parse_args()
app = AppLauncher(args).app

import os
import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, ArticulationCfg
from isaaclab.actuators import ImplicitActuatorCfg

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=1 / 120))
cfg = ArticulationCfg(
    prim_path="/World/Robot",
    spawn=sim_utils.UrdfFileCfg(asset_path=os.path.join(HERE, "h2_sharpa.urdf"), fix_base=True,
                                usd_dir=os.path.join(HERE, "isaac/usd"), force_usd_conversion=False),
    init_state=ArticulationCfg.InitialStateCfg(pos=(0, 0, 1.04)),
    actuators={"all": ImplicitActuatorCfg(joint_names_expr=[".*"], stiffness=100.0, damping=5.0)},
)
robot = Articulation(cfg)
sim.reset()
print("NUM_JOINTS", robot.num_joints)
print("JOINTS", robot.joint_names)
print("BODIES", robot.body_names)
import omni.usd
stage = omni.usd.get_context().get_stage()
for p in stage.Traverse():
    s = str(p.GetPath())
    if any(k in s for k in ("head_yaw", "left_wrist_yaw", "camera")) and "isual" not in s and "ollision" not in s:
        print("PRIM", s, p.GetTypeName())
app.close()
