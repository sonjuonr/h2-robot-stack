#!/usr/bin/env bash
# Start the NVIDIA CloudXR runtime for the PICO over the USB cable (adb reverse), detached,
# in container h2-cloudxr. Isaac Lab runs started with CLOUDXR_ATTACH=1 isaac/run.sh attach to it.
#   isaac/cloudxr_usb.sh          # start (headset on USB with adb authorized, Wi-Fi on)
#   isaac/cloudxr_usb.sh stop
#   docker logs -f h2-cloudxr     # status; it opens the client page on the headset via adb
# Needs the EULA accepted once with isaac/accept_cloudxr_eula.sh.
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ "${1:-}" == stop ]]; then
    docker rm -f h2-cloudxr >/dev/null 2>&1 && echo "stopped h2-cloudxr"
    exit 0
fi
adb get-state >/dev/null  # fail early if the headset is not on USB
docker rm -f h2-cloudxr >/dev/null 2>&1 || true
docker run -d --name h2-cloudxr \
    --gpus all --runtime nvidia --network host --shm-size=2g \
    --user "$(id -u):$(id -g)" \
    -e HOME=/home/robolab -e NVIDIA_DRIVER_CAPABILITIES=all \
    -v "$here/isaac/home:/home/robolab" \
    --entrypoint /isaac-sim/python.sh \
    "${ISAAC_IMAGE:-parklab-robolab:isaac6.0.1-teleop}" -m isaacteleop.cloudxr --setup-oob --usb-local
echo "started h2-cloudxr; follow with: docker logs -f h2-cloudxr"
