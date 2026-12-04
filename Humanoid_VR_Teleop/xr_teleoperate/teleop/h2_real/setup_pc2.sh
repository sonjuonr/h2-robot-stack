#!/bin/bash
# Run on PC2 (x86, Ubuntu 22.04) once: conda env h2tele mirroring parklab's `tv` env. Installs only.
set -euo pipefail
export PYTHONNOUSERSITE=1   # PC2 has packages in ~/.local; keep them out of this env
source ~/anaconda3/etc/profile.d/conda.sh
cd ~/h2_teleop
if ! conda env list | grep -q '^h2tele '; then
  conda create -y -n h2tele -c conda-forge --override-channels python=3.10 pinocchio=3.1.0 casadi
fi
conda env config vars set -n h2tele PYTHONNOUSERSITE=1 >/dev/null
conda activate h2tele
pip install "numpy<2" "vuer[all]==0.0.60" "params-proto==2.13.0" logging_mp==0.2.5 sshkeyboard==2.3.1 \
  pyzmq opencv-python==4.11.0.86 meshcat==0.3.2 matplotlib==3.7.5 rerun-sdk==0.20.1 scipy nlopt pyyaml \
  torch==2.3.0 --extra-index-url https://download.pytorch.org/whl/cpu
pip install -e third_party_unitree_sdk2_python
pip install -e xr_teleoperate/teleop/televuer
pip install -e xr_teleoperate/teleop/teleimager
pip install -e xr_teleoperate/teleop/robot_control/dex-retargeting
# import checks only (no DDS, no hand connection)
python -c "import pinocchio, casadi, unitree_sdk2py, televuer, teleimager, dex_retargeting; print('imports ok')"
python -c "import sys; sys.path.insert(0,'/opt/sharpa-wave-sdk/python'); import sharpa; print('sharpa sdk ok')"
