# NAVSIM DiffusionDrive in HR CARLA

This integration extracts DiffusionDrive inference into `agent/navsim/` and uses the existing
`envs/carla_gym` observation-manager lifecycle. It is an implementation awaiting validation,
not a claim of calibrated sensor equivalence or successful closed-loop operation.

The entry point is `navsim_test.py` with `configs/test_navsim.yaml`. Sensor parameters are in
`configs/agent/navsim/obs_configs/camera_lidar.yaml`. The default
`camera_lidar_birdview` profile extends that configuration with HR's BEV and state observations;
select `agent/navsim/obs_configs=camera_lidar` for camera and LiDAR without BEV. Other observation
combinations can be declared in the same `obs_configs` format. The default uses an already running CARLA
server on the configured port; `navsim_run.start_server=true` uses HR's server launcher, which
can terminate the process occupying that port. Provide compatible checkpoint and anchor files:

```sh
cd /home/syk/workspace/HR
python navsim_test.py navsim_run.checkpoint=/absolute/path/model.ckpt navsim_run.anchor=/absolute/path/anchors.npy
```

The runtime needs CARLA and HR's environment dependencies plus PyTorch, NumPy, OpenCV,
torchvision, timm and einops. The model's DDIM sampler is included locally; no runtime
diffusers import is required. Compatibility of installed versions and checkpoint
format has not been verified. The trained checkpoint and its original (20, 8, 2) anchor array
are required; both are checked for consistency during model loading.

The environment advances in synchronous 0.05-second ticks. Each camera and LiDAR observation
must carry the same frame ID as the world snapshot. When a timestamp is present it is also
checked against the simulation time; the supplied DiffusionDrive sensor config enables it.
Out-of-order, missing or oversized frames fail rather than silently mixing observations. DiffusionDrive
uses the latest frame only and the default planning period is 0.5 seconds. Its eight output
poses correspond to 0.5 through 4.0 seconds after the observation. The tracker anchors each
plan to that observation's CARLA world pose and re-samples it using elapsed simulation time;
it brakes if the plan expires. Synchronous simulation does not advance during inference.

The NAVSIM configuration uses `envs/gym_carla_rlbirdview.py` and the configured HR observation
managers. The wrapper keeps the existing HR `state`/`image` output when BEV is configured;
`get_raw_observation()` returns the same-frame named observations, including BEV and sensors,
without copying them into the Dreamer replay. DiffusionDrive uses only its camera, LiDAR and
ego-state inputs; the runner does not run a Dreamer model. Routes are selected by the existing
HR environment and its task configuration; there is no NAVSIM-specific route selector.
Sensor frames retain only
the compact RGB data, and trajectory inference omits auxiliary detection and segmentation
outputs. Neither reduced precision nor a different trajectory network is used. Actual peak
memory and complete model equivalence have not been measured.

Before using the code for experiments, calibrate the camera intrinsics and extrinsics and the
LiDAR geometry/point-cloud reference against the training data. The supplied sensor poses, FOV,
LiDAR pattern and `trajectory_reference_offset` are initial assumptions, not verified
NAVSIM calibration. CARLA LiDAR simulates individual scans, not nuPlan's combined sensors;
its height origin and physical sampling are not yet established as equivalent. The route
command uses a configurable geometric approximation, because HR's route points and NAVSIM's
rear-axle route do not necessarily match. CARLA vehicle dynamics and HR's tracker also differ
from NAVSIM's simulated LQR/bicycle tracking. Neither checkpoint equivalence nor CARLA
performance has been evaluated.

`navsim_run.trajectory_reference_offset` is the forward offset in metres from the CARLA actor
origin to the reference point of the predicted trajectory. Set it only after confirming the
checkpoint's pose convention. The LiDAR point cloud is rotated using its configured sensor
rotation and converted from CARLA's right-positive coordinates to left-positive model
coordinates. Its origin remains at the sensor; the vertical origin and mounting still need
calibration. Avoid interpreting placeholder values as a confirmed match.
