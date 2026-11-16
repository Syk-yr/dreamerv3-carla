"""CARLA observation adapter for the NAVSIM DiffusionDrive checkpoint.

Source: hustvl/DiffusionDrive, repository revision 9b52ed0, MIT license.
Image and point-cloud feature construction adapted from transfuser_features.py.
"""
from pathlib import Path

import cv2
import numpy as np
import torch

from .transfuser_config import TransfuserConfig
from .transfuser_model_v2 import V2TransfuserModel


def route_command(route, distance=20.0, threshold=2.0):
    """Heuristic NAVSIM command from HR route points; finite route may be shorter than distance.

    NAVSIM uses a centerline 20 m from the rear axle and a 2 m lateral threshold;
    HR route points are actor-relative and may cover a shorter distance.
    """
    points = np.asarray(route.get("location", []), dtype=np.float64).reshape(-1, 2)
    if not len(points) or not np.isfinite(points).all():
        return np.array([0, 0, 0, 1], dtype=np.float32)
    points = np.concatenate([np.zeros((1, 2)), points], axis=0)
    lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    cumulative = np.concatenate([[0.0], np.cumsum(lengths)])
    if cumulative[-1] < 1e-3:
        return np.array([0, 0, 0, 1], dtype=np.float32)
    lateral = np.interp(min(distance, cumulative[-1]), cumulative, points[:, 1])
    index = 0 if lateral < -threshold else 2 if lateral > threshold else 1
    return np.eye(4, dtype=np.float32)[index]


def carla_rotation_matrix(rotation):
    """CARLA sensor-local to parent axes for [roll, pitch, yaw] in degrees.

    Matches envs.carla_gym.utils.transforms.carla_rot_to_mat without importing
    CARLA. Translation is deliberately excluded so the sensor origin stays put.
    """
    rpy = np.asarray(rotation, dtype=np.float64)
    if rpy.shape != (3,) or not np.isfinite(rpy).all():
        raise ValueError("lidar_rotation must contain finite roll, pitch, yaw degrees")
    roll, pitch, yaw = np.deg2rad(rpy)
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    ry = np.array([[cp, 0, -sp], [0, 1, 0], [sp, 0, cp]])
    rx = np.array([[1, 0, 0], [0, cr, sr], [0, -sr, cr]])
    return (rz @ ry @ rx).astype(np.float32)


def build_features(obs, config, lidar_rotation_matrix, route_distance=20.0, route_threshold=2.0):
    cams = [np.asarray(obs[name]["data"]) for name in ("cam_l0", "cam_f0", "cam_r0")]
    if any(cam.shape != (1080, 1920, 3) or cam.dtype != np.uint8 for cam in cams):
        raise ValueError("DiffusionDrive camera inputs must be RGB uint8 1080x1920")
    image = np.concatenate([cams[0][28:-28, 416:-416], cams[1][28:-28],
                            cams[2][28:-28, 416:-416]], axis=1)
    image = cv2.resize(image, (1024, 256))
    camera = torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1))).float().div_(255.0)

    lidar = obs["lidar_pc"]
    count = int(lidar["count"])
    data = np.asarray(lidar["data"], dtype=np.float32)
    if data.ndim != 2 or data.shape[1] < 3 or count < 0 or count > len(data):
        raise ValueError("invalid LiDAR shape or valid point count")
    # Rotate LiDAR-local vectors into CARLA parent axes about the sensor origin,
    # then reflect right-positive CARLA y to NAVSIM left-positive y.
    xyz = data[:count, :3] @ lidar_rotation_matrix.T
    xyz[:, 1] *= -1
    xyz = xyz[(xyz[:, 2] < config.max_height_lidar) & (xyz[:, 2] > config.lidar_split_height)]
    xbins = np.linspace(config.lidar_min_x, config.lidar_max_x,
                        int((config.lidar_max_x - config.lidar_min_x) * config.pixels_per_meter) + 1)
    ybins = np.linspace(config.lidar_min_y, config.lidar_max_y,
                        int((config.lidar_max_y - config.lidar_min_y) * config.pixels_per_meter) + 1)
    hist = np.histogramdd(xyz[:, :2], bins=(xbins, ybins))[0]
    lidar_feature = torch.from_numpy((np.minimum(hist, config.hist_max_per_pixel) /
                                      config.hist_max_per_pixel).astype(np.float32)[None])
    velocity = np.asarray(obs["velocity"]["vel_xy"], dtype=np.float32).copy()
    acceleration = np.asarray(obs["velocity"]["acc_xy"], dtype=np.float32).copy()
    if velocity.shape != (2,) or acceleration.shape != (2,):
        raise ValueError("velocity and acceleration must each have two components")
    velocity[1] *= -1
    acceleration[1] *= -1
    command = route_command(obs["route_plan"], route_distance, route_threshold)
    status = torch.from_numpy(np.concatenate((command, velocity, acceleration)))
    return {"camera_feature": camera, "lidar_feature": lidar_feature, "status_feature": status}


class DiffusionDrivePlanner:
    """Outputs 8 ego-local [x,y,yaw] poses at 0.5..4.0 seconds, y left."""
    trajectory_interval = 0.5

    def __init__(self, checkpoint_path, anchor_path, device="cuda", seed=0,
                 route_distance=20.0, route_threshold=2.0, lidar_rotation=None):
        checkpoint_path, anchor_path = Path(checkpoint_path), Path(anchor_path)
        if not checkpoint_path.is_file() or not anchor_path.is_file():
            raise FileNotFoundError("DiffusionDrive requires an existing checkpoint and anchor file")
        anchors = np.load(anchor_path, allow_pickle=False)
        if anchors.shape != (20, 8, 2) or not np.isfinite(anchors).all():
            raise ValueError("expected finite DiffusionDrive anchors of shape (20, 8, 2)")
        self.device = torch.device(device)
        self.config = TransfuserConfig()
        self.config.plan_anchor_path = str(anchor_path)
        self.model = V2TransfuserModel(self.config)
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        state = checkpoint.get("state_dict", checkpoint)
        if not isinstance(state, dict):
            raise ValueError("checkpoint does not contain a state dictionary")
        normalized = {}
        for key, value in state.items():
            if key.startswith("agent."):
                key = key[len("agent."):]
            if key.startswith("_transfuser_model."):
                key = key[len("_transfuser_model."):]
            normalized[key] = value
        # The trained checkpoint also stores the anchor tensor. Refuse an
        # inconsistent sidecar instead of silently replacing its values.
        saved_anchor = normalized.get("_trajectory_head.plan_anchor")
        if saved_anchor is None:
            raise ValueError("checkpoint is missing _trajectory_head.plan_anchor")
        checkpoint_anchors = saved_anchor.detach().cpu().numpy()
        if checkpoint_anchors.shape != anchors.shape or not np.allclose(
                checkpoint_anchors, anchors, rtol=1e-5, atol=1e-6):
            raise ValueError("checkpoint anchor tensor does not match the provided anchor file")
        self.model.load_state_dict(normalized, strict=True)
        # Free checkpoint and optimizer buffers before allocating model weights on GPU.
        del checkpoint_anchors, saved_anchor, normalized, state, checkpoint, value
        self.model.to(self.device).eval()
        if lidar_rotation is None:
            raise ValueError("lidar_rotation must be provided from the LiDAR obs config")
        self.lidar_rotation_matrix = carla_rotation_matrix(lidar_rotation)
        self.route_distance = float(route_distance)
        self.route_threshold = float(route_threshold)
        if self.route_distance <= 0 or self.route_threshold < 0:
            raise ValueError("route distance must be positive and threshold nonnegative")
        self.seed = int(seed)
        self.calls = 0

    def predict(self, obs):
        trajectory = self.predict_batch([obs], [self.seed + self.calls])[0]
        self.calls += 1
        return trajectory

    @torch.inference_mode()
    def predict_batch(self, observations, seeds):
        """One input, independent diffusion noise and one output per requested server, in order."""
        if not observations or len(observations) != len(seeds):
            raise ValueError("expected one diffusion seed per observation")
        rows = [build_features(obs, self.config, self.lidar_rotation_matrix, self.route_distance,
                               self.route_threshold) for obs in observations]
        features = {k: torch.stack([row[k] for row in rows]).to(self.device) for k in rows[0]}
        shape = self.model._trajectory_head.plan_anchor.shape
        features["plan_noise"] = torch.stack([
            torch.randn(shape, device=self.device, generator=torch.Generator(device=self.device).manual_seed(seed))
            for seed in seeds])
        trajectories = self.model(features, trajectory_only=True)["trajectory"].cpu().numpy()
        if trajectories.shape != (len(rows), 8, 3) or not np.isfinite(trajectories).all():
            raise ValueError("model returned invalid trajectories")
        return trajectories
