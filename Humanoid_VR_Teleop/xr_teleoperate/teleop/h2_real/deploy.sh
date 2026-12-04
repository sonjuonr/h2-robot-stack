#!/bin/bash
# Run on parklab. Copies the teleop code to the H2: PC2 gets xr_teleoperate + unitree_sdk2_python,
# Thor gets the head camera server and the Sharpa hand server. Copies files only; starts nothing on the robot.
set -euo pipefail
THOR=${THOR:-unitree@100.94.6.9}            # tailscale; LAN: unitree@10.1.100.213
PC2=unitree@192.168.123.162
REPO=$(cd "$(dirname "$0")/../../.." && pwd)  # Humanoid_VR_Teleop
# home_pose.json may have been captured on PC2 (--collect, key c): never overwrite or delete it from here
EXCL=(--exclude .git --exclude __pycache__ --exclude '*.pyc' --exclude 'utils/data' --exclude '*.egg-info'
      --exclude 'h2_real/home_pose.json')

rsync -az --delete "${EXCL[@]}" -e "ssh -J $THOR" \
  "$REPO/xr_teleoperate" "$REPO/third_party_unitree_sdk2_python" "$PC2:h2_teleop/"
rsync -az -e "ssh -J $THOR" "$HOME/.config/xr_teleoperate/" "$PC2:.config/xr_teleoperate/"   # televuer cert
rsync -az "$REPO/xr_teleoperate/teleop/h2_real/thor_head_cam_server.py" \
  "$REPO/xr_teleoperate/teleop/h2_real/init_act_thor.sh" \
  "$REPO/xr_teleoperate/teleop/h2_real/setup_thor.sh" \
  "$REPO/xr_teleoperate/teleop/h2_real/thor_sharpa_hand_server.py" \
  "$REPO/xr_teleoperate/teleop/h2_real/tactile_wire.py" \
  "$REPO/xr_teleoperate/teleop/h2_real/sharpa_tactile_probe.py" "$THOR:h2_teleop/"
echo "deployed: $PC2:~/h2_teleop, $THOR:~/h2_teleop"
