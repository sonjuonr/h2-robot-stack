#!/bin/bash
# Run on parklab. Tunnels parklab:8012 -> PC2:8012 (televuer) and parklab:8090 -> PC2:8090 (--collect web
# remote for the phone / Mac) through the Thor. Keep this terminal open.
#   bash pico_tunnel.sh wifi   PICO on FCCLab WiFi opens https://10.1.100.29:8012/?ws=wss://10.1.100.29:8012
#   bash pico_tunnel.sh usb    PICO on USB opens https://localhost:8012 (adb reverse)
# In wifi mode the USB path is also set up when a headset is on adb, so both URLs work.
set -euo pipefail
MODE=${1:-wifi}
THOR=${THOR:-unitree@10.1.100.213}          # lab LAN (~2 ms); tailscale fallback: THOR=unitree@100.94.6.9
LAN_IP=${LAN_IP:-10.1.100.29}               # parklab enp130s0; must be in the televuer cert SANs
case "$MODE" in
  wifi) BIND=0.0.0.0 ;;
  usb)  BIND=127.0.0.1 ;;
  *) echo "usage: $0 [wifi|usb]" >&2; exit 2 ;;
esac

PICO_SERIALS=$(adb devices -l 2>/dev/null | awk 'NR>1 && $2=="device" && ($0 ~ /product:sparrow/ || $0 ~ /model:A9210/) {print $1}')
if [ -n "$PICO_SERIALS" ]; then
  while IFS= read -r serial; do
    [ -z "$serial" ] && continue
    adb -s "$serial" reverse tcp:8012 tcp:8012 && echo "ADB ($serial): https://localhost:8012"
  done <<< "$PICO_SERIALS"
elif [ "$MODE" = usb ]; then
  echo "no PICO headset on adb" >&2; exit 1
fi
[ "$MODE" = wifi ] && echo "WiFi: https://$LAN_IP:8012/?ws=wss://$LAN_IP:8012   (PICO on FCCLab WiFi)"
[ "$MODE" = wifi ] && echo "Remote (phone / Mac, --collect): http://$LAN_IP:8090/?t=<token printed by the teleop>"
echo "tunnel $BIND:8012,8090 -> PC2 via $THOR (Ctrl-C to close; reconnects if the link drops)"
while true; do
  ssh -N -o ServerAliveInterval=2 -o ServerAliveCountMax=3 -o ConnectTimeout=5 -o ExitOnForwardFailure=yes \
      -L "$BIND:8012:localhost:8012" -L "$BIND:8090:localhost:8090" -J "$THOR" unitree@192.168.123.162 || true
  echo "$(date +%T) tunnel dropped, reconnecting in 2 s"; sleep 2
done
