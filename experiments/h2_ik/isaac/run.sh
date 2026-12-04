#!/usr/bin/env bash
# Run an Isaac Lab script from this repo inside the parklab-robolab:isaac6.0.1-teleop image
# (isaac/docker/Dockerfile.teleop: the base image + IsaacTeleop 1.3 for CloudXR teleop)
# (Isaac Sim 6.0.1 + Isaac Lab 6.1). h2_ik is mounted at the same absolute path so
# the absolute mesh paths in h2_sharpa.urdf resolve. Kit caches are shared with
# ~/parklab/robolab-isaac6-runtime to reuse compiled shaders.
#   isaac/run.sh isaac/h2_bottle_sim.py [args]
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cache="${ISAAC_CACHE:-$HOME/parklab/robolab-isaac6-runtime}"
mkdir -p "$cache"/{home,kit-cache,kit-logs,kit-data} "$here/isaac/home"
# GUI: share the host X display (same uid, so xhost SI:localuser and the cookie both match)
x11=()
if [[ -n "${DISPLAY:-}" ]]; then
    x11=(-e "DISPLAY=$DISPLAY" -v /tmp/.X11-unix:/tmp/.X11-unix)
    if [[ -n "${XAUTHORITY:-}" && -f "$XAUTHORITY" ]]; then
        x11+=(-e XAUTHORITY=/tmp/.Xauthority -v "$XAUTHORITY:/tmp/.Xauthority:ro")
    fi
fi
# CLOUDXR_ATTACH=1: use the CloudXR runtime started by isaac/cloudxr_usb.sh instead of auto-launching one
cxr=()
if [[ "${CLOUDXR_ATTACH:-0}" == 1 ]]; then
    envf="$here/isaac/home/.cloudxr/run/cloudxr.env"
    [[ -f "$envf" ]] || { echo "no $envf: start isaac/cloudxr_usb.sh first" >&2; exit 1; }
    plain="$(mktemp)"  # docker --env-file wants KEY=value, the file has "export KEY=value"
    sed -e 's/^export //' -e "s/^\([A-Za-z_]*\)=[\"']\(.*\)[\"']$/\1=\2/" "$envf" > "$plain"
    cxr=(--env-file "$plain" -e ISAACLAB_CXR_SKIP_AUTOLAUNCH=1)
fi
# EXTRA_DOCKER_ARGS: e.g. more -v mounts (run61.sh mounts digital_twin read-only for the twin's room)
read -r -a extra <<< "${EXTRA_DOCKER_ARGS:-}"
exec docker run --rm -i --name h2-isaac "${x11[@]}" "${cxr[@]}" "${extra[@]}" \
    --gpus all --runtime nvidia --network host --shm-size=2g \
    --user "$(id -u):$(id -g)" \
    -e HOME=/home/robolab -e NVIDIA_DRIVER_CAPABILITIES=all \
    -e ACCEPT_EULA=Y -e OMNI_KIT_ACCEPT_EULA=YES -e PYTHONPATH="$here/isaac" \
    -v "$here:$here" -w "$here" \
    -v "$here/isaac/home:/home/robolab" \
    -v "$cache/kit-cache:/isaac-sim/kit/cache" \
    -v "$cache/kit-logs:/isaac-sim/kit/logs" \
    -v "$cache/kit-data:/isaac-sim/kit/data" \
    --entrypoint /isaac-sim/python.sh \
    "${ISAAC_IMAGE:-parklab-robolab:isaac6.0.1-teleop}" "$@"
