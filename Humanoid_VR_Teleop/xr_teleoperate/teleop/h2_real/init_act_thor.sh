#!/usr/bin/env bash
# Run on Thor after a reboot. Initializes cameras and tactile network aliases;
# does not command H2 joints. Requires the locally supplied YUSHU camera bundle.
set -euo pipefail

BUNDLE="$HOME/YUSHU_4A_AGTH_G2Y_7.1.tar.gz"
if [[ ! -f "$BUNDLE" ]]; then
  echo "Camera driver bundle missing: $BUNDLE" >&2
  exit 1
fi

sudo -v
mkdir -p /tmp/h2-act-camera-init
tar -xzf "$BUNDLE" -C /tmp/h2-act-camera-init
cd /tmp/h2-act-camera-init/YUSHU_4A_AGTH_G2Y_7.1
sudo ./load_modules.sh
sudo systemctl stop nvargus-daemon
sudo setsid -f env NVCAMERA_NITO_PATH=CONFIG nvargus-daemon >/tmp/nvargus.log 2>&1 </dev/null
sleep 2
ls /dev/video0 /dev/video1 /dev/video2 /dev/video3 >/dev/null

for spec in 'eth10 192.168.123.240' 'eth11 192.168.124.240'; do
  read -r iface address <<<"$spec"
  if ip -4 addr show dev "$iface" | grep -Fq "$address"; then
    continue
  fi
  if ping -c 2 -W 1 "$address" >/dev/null 2>&1; then
    echo "$address is already in use; not adding alias" >&2
    continue
  fi
  sudo ip addr add "$address/32" dev "$iface"
done

echo THOR_SUDO_OK
