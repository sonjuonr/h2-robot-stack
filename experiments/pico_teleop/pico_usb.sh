#!/usr/bin/env bash
# Route XRoboToolkit on the PICO to this PC's PC Service over USB (adb reverse).
# In the headset app, connect to 127.0.0.1 instead of a Wi-Fi IP.
set -euo pipefail
adb get-state >/dev/null
adb reverse tcp:63901 tcp:63901
adb reverse --list
echo "PICO -> 127.0.0.1:63901 now reaches this PC over USB."
