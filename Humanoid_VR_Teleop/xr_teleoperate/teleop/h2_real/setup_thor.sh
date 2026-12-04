#!/bin/bash
# Run on the Thor once: venv for the head camera server (system gi/GStreamer + pyzmq). Installs only.
set -euo pipefail
cd ~/h2_teleop
[ -d venv ] || python3 -m venv --system-site-packages venv
venv/bin/pip install pyzmq
venv/bin/python -c "import zmq, gi; print('thor cam server deps ok')"
