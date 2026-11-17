"""Offline checkpoint and batch isolation check; run as a module from the HR root."""
from pathlib import Path

import cv2
import numpy as np

from agent.navsim.drift_planner.adapter import DriftPlanner


def main():
    root = Path(__file__).resolve().parents[3]
    checkpoint = (root.parent / 'planner-navsim/exp/drift_agent_train/'
                  '2026.11.01.18.01-updrit_bevloss/lightning_logs/version_0/'
                  'checkpoints/epoch99-step66500.ckpt')
    anchor = Path(__file__).parent / 'drift_assets/anchor_traj_20.pt'
    cv2.setNumThreads(1)
    planner = DriftPlanner(checkpoint, anchor, device='cpu', lidar_rotation=(0, 0, 0))

    def observation(value):
        image = np.full((1080, 1920, 3), value, dtype=np.uint8)
        cameras = {name: {'data': image} for name in ('cam_l0', 'cam_f0', 'cam_r0')}
        return dict(cameras, lidar_pc={'data': np.zeros((1, 4), np.float32), 'count': 1},
                    velocity={'vel_xy': [value / 30, 0], 'acc_xy': [0, 0]},
                    route_plan={'location': [[10, value / 20]]})

    inputs = [observation(30), observation(90)]
    batch = planner.predict_batch(inputs, [1, 2])
    single = np.stack([planner.predict_batch([item], [1])[0] for item in inputs])
    np.testing.assert_allclose(batch, single, rtol=1e-4, atol=1e-4)
    assert not np.allclose(batch[0], batch[1])
    print('Drift checkpoint and two-observation inference passed')


if __name__ == '__main__':
    main()
