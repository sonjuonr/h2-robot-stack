# Humanoid VR Teleoperation (Meta Quest 3 + Unitree G1)

This repository contains the teleoperation and movement recording pipeline for a **Unitree G1 (29 DoF)** humanoid robot equipped with **Inspire DFX dexterous hands** using a **Meta Quest 3** VR headset.

---

## 📂 Repository Structure

* **`start_teleop.sh`**: A unified startup shell script designed to run on the robot (PC2). It automates launching the hand controller service, the image server, and the interactive teleoperation script with proper system preloads.
* **`playback.sh`**: A shell script designed to run on the robot (PC2) to replay recorded movements by initializing the hand controller and starting the playback engine.
* **`xr_teleoperate/`**: The core teleoperation codebase, including inverse kinematics (IK) solvers, hand retargeting logic, assets, and configurations.

---

## 🚀 How to Run (On the Robot Side)

You can launch all required teleoperation services on the robot (DDS hand controller, camera WebRTC image server, and control loop) with a single command. 

Log in to the robot's PC2 via SSH and run the startup script:
```bash
/home/unitree/apps/record_movements/start_teleop.sh
```

---

## 🥽 Connecting the Meta Quest 3 VR Headset

First, on the Meta Quest 3, we must go to 2 websites:

1. **To accept the certs:**
   ```
   https://10.1.100.100:60001/
   ```
   *(Click "Advanced" and then "Proceed to 10.1.100.100" to bypass the security warning. You will see a blank/empty page; you can close it after proceeding.)*

2. **To teleoperate:**
   ```
   https://10.1.100.100:8012/?ws=wss://10.1.100.100:8012
   ```
   *(Click the "Enter VR" button in the bottom-right corner of the page to enter immersive mode.)*

---

## ⌨️ Interactive Terminal Controls

Manage the teleoperation session directly from the SSH terminal running the script:

* **`r` (Start/Resume):** Starts syncing the robot's arms and hands with your VR headset and hand-tracking movements.
* **`p` (Pause/Toggle):** Pauses teleoperation. The robot's arms will immediately return to their default home position safely without exiting the script (maintaining the camera stream in your headset). Pressing `p` again resumes teleoperation, gradually ramping up the joint velocities over 5 seconds for a safe startup transition.
* **`s` (Record Toggle):** Toggles data recording (only active when started with `--record`). Pressing `s` once starts recording to a new episode directory; pressing `s` again stops and saves the episode.
* **`q` (Quit):** Stops teleoperation, returns the robot to the home position, and automatically shuts down all background services (hands and camera servers) to release network ports and serial connections.

---

## 📹 Recording Trajectories (Movement Files)

To record teleoperated movements, launch the teleoperation script with the `--record` flag. You can also specify the task name (which defines the output folder):

```bash
/home/unitree/apps/record_movements/start_teleop.sh --record --task-name pick_cube
```

1. Fit the VR headset and stand in a safe teleoperation posture.
2. In the SSH terminal, press **`r`** to start teleoperation tracking.
3. When you are ready to record a movement, press **`s`** (Start recording). A new episode folder (e.g., `episode_0001`) will be created under `xr_teleoperate/teleop/utils/data/pick_cube/`.
4. Perform the manipulation/task using VR control.
5. Press **`s`** again to stop and save the recording.
6. You can record multiple episodes/movement files back-to-back by toggling `s` again.
7. When done, press **`q`** to quit.

---

## 🔁 Replaying Trajectories (Playback)

To play back any recorded movement file (without requiring the VR headset or image servers), run the playback script with the path to the episode's `data.json` file:

```bash
/home/unitree/apps/record_movements/playback.sh /home/unitree/apps/record_movements/xr_teleoperate/teleop/utils/data/pick_cube/episode_0001/data.json
```

### 🚶 Replaying Arms/Hands While Standing (High-Level Balance):
If you want to play back the recorded arm and hand movements while keeping the G1 robot stood up in normal standing mode (legs active and balancing under G1's high-level walk engine), append the `--motion` flag:

`/home/unitree/apps/record_movements/playback.sh /home/unitree/apps/record_movements/xr_teleoperate/teleop/utils/data/pick_cube/episode_0001/data.json --motion`


### 🛡️ Safety Features During Playback:
* **Gentle Start Transition:** Before replaying the trajectory, the script executes a smooth 3-second glide from the robot's current arm positions to the starting posture of the trajectory.
* **Velocity Ramp-Up:** Arm velocity limits are gradually increased over the first 3 seconds of active playback.
* **Auto-Home on Exit:** If you interrupt the playback using **`Ctrl+C`** or if it finishes successfully, the arms automatically return to their safe home position and the hands reset to fully open.
