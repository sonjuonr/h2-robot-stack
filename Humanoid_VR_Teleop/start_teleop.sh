#!/bin/bash

# Configuration
SUDO_PASS="123"
TELEOP_DIR="/home/unitree/apps/record_movements/xr_teleoperate/teleop"
CONDA_SH="/home/unitree/miniconda3/etc/profile.d/conda.sh"

# Sourcing conda
if [ -f "$CONDA_SH" ]; then
    source "$CONDA_SH"
else
    echo "Error: Conda profile script not found at $CONDA_SH"
    exit 1
fi

# 1. Start the hand controller service (g1hands alias command) in the background
echo "Starting DFX Inspire hand service..."
echo "$SUDO_PASS" | sudo -S /home/unitree/apps/dfx_inspire_service/build/inspire_g1 --network wlan0 > /tmp/inspire_g1.log 2>&1 &
HANDS_PID=$!

# 2. Start the image server (teleimager) in the background
echo "Starting TeleImager image server..."
/usr/bin/python3 -m teleimager.image_server --rs > /tmp/image_server.log 2>&1 &
IMAGER_PID=$!

# Ensure all background processes are cleaned up when this script exits
cleanup() {
    echo -e "\nStopping background services..."
    if [ -n "$IMAGER_PID" ]; then
        kill "$IMAGER_PID" 2>/dev/null
    fi
    if [ -n "$HANDS_PID" ]; then
        echo "$SUDO_PASS" | sudo -S kill "$HANDS_PID" 2>/dev/null
    fi
    echo "All services stopped successfully."
}
trap cleanup EXIT INT TERM

# Give background services 2 seconds to initialize
echo "Waiting for services to initialize..."
sleep 2

# 3. Start the interactive teleoperation script in the foreground
echo "Launching teleoperation script..."
conda activate unitree_deploy
export LD_PRELOAD=/home/unitree/miniconda3/envs/unitree_deploy/lib/python3.10/site-packages/torch.libs/libgomp-58a43326.so.1.0.0
cd "$TELEOP_DIR" || exit 1

python3 teleop_hand_and_arm.py --arm=G1_29 --ee=inspire_dfx --img-server-ip=10.1.100.100 --network-interface=eth0 --headless "$@"
