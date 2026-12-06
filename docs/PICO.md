# PICO connection and common failures

The working route is **PICO → parklab → SSH tunnel through Thor → PC2 Vuer service on port 8012**. The active PC2 collector or correction runner starts the Vuer service; connecting a tunnel alone cannot display the current session. For USB, `adb reverse tcp:8012 tcp:8012` makes the page reachable as `https://localhost:8012/?ws=wss://localhost:8012`. For WiFi, the current lab URL uses `https://10.1.100.29:8012/?ws=wss://10.1.100.29:8012`; the certificate must cover that address.

## Current web workflow

1. On parklab, connect the PICO USB cable and verify that `adb devices` shows an authorized device. Accept the USB debugging dialog in the headset if needed.
2. In the Data Collection tab, click **Connect PICO tunnel**. Mount the SSD and click **Connect data collector**; wait until the PC2 service on port 8012 is online.
3. Click **Open current page + VR on USB PICO**. This sets ADB reverse, leaves any stale VR view, opens the current Vuer page and enters Virtual Reality. If using WiFi instead, open the WiFi URL in the PICO browser and enter Virtual Reality there.
4. Check the headset itself: left and right eyes both show continuously changing live video, no checkerboard or black screen, and the overlay matches the current collector state. Only then tick the **fresh live video** checkbox and begin an episode.

The manual tunnel is `THOR=unitree@10.1.100.213 bash Humanoid_VR_Teleop/xr_teleoperate/teleop/h2_real/pico_tunnel.sh wifi` from this repository root; use `usb` for a USB-only bind. Keep it running, or let the console manage it.

## What went wrong in earlier sessions

| Symptom | Check and action |
| --- | --- |
| Headset still shows an older scene | Check collector state and Vuer service, then use **Open current page + VR** to leave the stale view and reload the current page. A previous page can stay visible even when a tunnel connects. |
| `adb devices` lists nothing or `unauthorized` | Check the USB cable and debugging authorization in PICO; reconnect the cable, then retry the page/VR button. |
| Tunnel online but no headset session | Confirm the PC2 collector is connected and its port 8012 service is online. Open the page in the headset and enter Virtual Reality. A TCP listener alone is insufficient. |
| One eye is checkerboard or black | Stop before recording. Check Thor camera service, each eye's camera stream, and Vuer image routing. A temporary duplicate-eye workaround used in an earlier session does not survive a browser restart. Resume only after both eyes show fresh video. |
| HTTPS certificate warning or WebSocket failure | Accept the local service certificate in the headset and verify that the page's `wss://` address matches the route and certificate. |
| A/B buttons do not change episode state | Check that the collector is in `home`, `align` or `record` as appropriate, the PICO page is the current session, and controllers are connected. Confirm the state on the web console before assuming an episode was saved. |

PICO connection is a camera/controller path. It does not verify that an arm is safe to move. Keep the on-site E-stop operator and physical motion checks in place.

In **Model Correction**, PICO left X freezes the autonomous policy and requests takeover. Align both controller wrists before human control begins. Right A/B label the correction success/failure, and a long left Y discards it. These mappings apply only while the correction runner owns the arms; Data Collection uses its own state machine.
