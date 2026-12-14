#!/usr/bin/env bash
set -euo pipefail

# Expose the already running, token-protected dashboard on the lab LAN.
# This leaves the dashboard process and the robot controller untouched.
LAB_INTERFACE=${LAB_INTERFACE:-enp130s0}
LAB_IP=$(ip -4 -o addr show dev "$LAB_INTERFACE" | awk '{split($4,a,"/"); print a[1]; exit}')
if [[ -z "$LAB_IP" ]]; then
  echo "No IPv4 address on $LAB_INTERFACE" >&2
  exit 1
fi
if ! command -v socat >/dev/null; then
  echo "Install socat first" >&2
  exit 1
fi
if ! ss -ltn '( sport = :8092 )' | grep -q '127.0.0.1:8092'; then
  echo "Start the local dashboard on 127.0.0.1:8092 first" >&2
  exit 1
fi
echo "Phone console listening on $LAB_IP:8092 (same lab Wi-Fi as PICO)"
exec socat TCP-LISTEN:8092,bind="$LAB_IP",reuseaddr,fork TCP:127.0.0.1:8092
