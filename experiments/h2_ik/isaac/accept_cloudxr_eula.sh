#!/usr/bin/env bash
# Show the NVIDIA CloudXR EULA prompt in a real TTY (the teleop run can't read stdin).
# Answering y writes the marker under isaac/home, which every isaac/run.sh container reuses.
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
exec docker run --rm -it --user "$(id -u):$(id -g)" -e HOME=/home/robolab -e CXR_INSTALL_DIR=/home/robolab/.cloudxr \
    -v "$here/isaac/home:/home/robolab" --entrypoint /isaac-sim/python.sh \
    parklab-robolab:isaac6.0.1-teleop -c \
    "from isaacteleop.cloudxr.runtime import check_eula; check_eula(); print('CloudXR EULA accepted.')"
