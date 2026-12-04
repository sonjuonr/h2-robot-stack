# Episode camera / hand / tactile video

`render_episode.py` creates a 1920×1080, 30 fps H.264 video from a saved episode. It is an offline renderer and never connects to the robot.

```bash
h2_train/.venv-viz/bin/python h2_train/visualization/render_episode.py
```

The default input is the thinkplus disk's `h2_data/bottle_bowl_r0/episode_0004`. Output is `outputs/episode_0004/episode_0004_visuotactile_en.mp4`, with all overlay text in English. Use `--episode` and `--output` to change these paths. `--preview 0 16.7 33.5 50.2` renders still frames.

The heatmap covers recorded fingertip data only. The exact installed hand model and full hardware sensor configuration have not been independently confirmed; the overlay does not infer the absence of sensors elsewhere from the recorded channels.

The left panel shows head-left, wrist-left and wrist-right images without cropping or distortion. Both Sharpa hands are rendered on the right in fixed palm-facing views. Their 22 joints follow measured `states.*_ee.qpos`, using the repository's URDF joint order. Frames are selected by the recorded control-loop timestamp, resampled to 30 fps. Camera exposure timestamps were not recorded, so finer sensor-latency correction is unavailable.

The translucent shell is the actual Sharpa visual mesh. Surface heat comes from the norm of the recorded 60×60×3 `DIST_FORCE` field, displayed on the vendor's sensor surface coordinates. Spatial downsampling to 30×30 and mild Gaussian smoothing improve readability. A single relative color scale is used for the whole episode. It is a tactile-intensity visualization, not calibrated pressure. The numeric bars show the raw F6 force-vector magnitude in newtons, without tare; magnitudes are not summed into a net hand force. Missing samples are shown as unavailable, not zero contact.

The user selected the official ROS example's default channel mapping: right 0–4 and left 5–9 correspond to thumb, index, middle, ring and pinky. This physical installation has not been verified by a controlled contact experiment; this limitation is retained in the manifest and documentation. The channel-mapping notice was removed from the video overlay at the user’s request. A validated mapping can be supplied using `--mapping mapping.json`, with `{"verified": true, "mapping": {"left": {"thumb": 5, ...}, "right": {"thumb": 0, ...}}}`.

Sources:

- [Sharpa official ROS channel mapping](https://github.com/sharpa-robotics/sharpa-manus-sdk/blob/main/retargeting_alg_release_V4.0/include/SharpaWaveSDK_4.6.6/sample/ROS/wave_ros_server.py)
- [Sharpa model assets and tactile coordinate frames](https://github.com/sharpa-robotics/sharpa-urdf-usd-xml)
- [Sharpa sensor surface coordinates](https://github.com/sharpa-robotics/sharpa-tactile-sensor-assets); downloaded coordinate assets and their license are in `assets/`.

Rendering environment: Python 3.12, NumPy 2.5.5, SciPy 1.18.1, PyVista 0.49.3, VTK 9.7.2, Pillow 13.0.0, OpenCV 5.1.0.95, PyYAML 6.0.4, imageio-ffmpeg 0.8.2. Each export also includes `render_manifest.json` with data provenance, mapping and display scale.
