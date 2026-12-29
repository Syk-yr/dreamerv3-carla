"""Phase 2. Frozen Stage-1 plus temporal rescoring, no teacher or map inputs."""

from collections import deque
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from dino_drift_hr import b2d_sensor_agent as base
from dino_drift_hr.wm_distill.student import STBEVScorer, utility


def get_entry_point():
    return "DistilledSensorAgent"


def attach(model, spec):
    if (
        spec["eval_track"] != "SENSORS"
        or spec["no_rendering"]
        or spec["use_hr_teacher"]
        or spec["condition_on_belief"]
        or spec.get("discorl_ckpt")
    ):
        raise ValueError("requires standalone rendered Stage-1 SENSORS policy")
    cfg = spec["model_config"]["wm_distill"]
    path = Path(cfg["path"])
    if sha256(path.read_bytes()).hexdigest() != cfg["sha256"]:
        raise ValueError("student checksum mismatch")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload["source"]["stage1"] != spec["sha256"]:
        raise ValueError("Stage-1 differs from frozen cache")
    scorer = STBEVScorer()
    scorer.load_state_dict(payload["state"], strict=True)
    del scorer.world.aux_bev, scorer.world.aux_occ
    model.wm_scorer = (
        scorer.eval().requires_grad_(False).to(next(model.parameters()).device)
    )
    return model


def load_policy(manifest_path):
    model, spec = base.load_policy(manifest_path)
    return attach(model, spec), spec


class DistilledSensorAgent(base.DinoDriftHRSensorAgent):
    def setup(self, path_to_conf_file):
        super().setup(path_to_conf_file)
        self.model = attach(self.model, self.spec)
        self.history = deque(maxlen=4)
        self.evolve = self.spec["model_config"]["wm_distill"].get("evolve", True)
        self.stop_prob = 0.0

    @torch.no_grad()
    def _replan(self, input_data, timestamp, pose):
        t0 = perf_counter()
        images = self._images_tensor(input_data)
        ego = self._build_ego_13d(pose)
        self.action_buf_10hz.clear()
        with torch.autocast(
            self.device.type, dtype=self.amp_dtype, enabled=self.use_amp
        ):
            scene = self.model.vision(images)
            paths, modes, _, _ = self.model.planner(
                scene, ego, belief_feat=None, compute_overlap=False
            )
            anchor = self.model.phys_scorer(modes, paths, scene).float().sigmoid()
            self.history.append(scene)
            while len(self.history) < 4:
                self.history.append(scene)
            out = self.model.wm_scorer(
                torch.stack(list(self.history), 1),
                ego,
                paths.float(),
                evolve=self.evolve,
            )
        self.stop_prob = out["stop"].sigmoid().item()
        score = (
            utility(out["phys"].sigmoid(), out["imit"], out["risk"].sigmoid(), anchor)[
                0
            ]
            .cpu()
            .numpy()
        )
        props = paths[0].float().cpu().numpy()
        if not (
            np.isfinite(score).all()
            and np.isfinite(props).all()
            and np.isfinite(self.stop_prob)
        ):
            raise ValueError("non-finite camera scorer output")
        if self.route_align > 0:
            scale = (
                base.compute_robust_score_scale(score)
                if self.use_robust_route_scale
                else score.std()
            )
            score = score + self.route_align * scale * self._route_align_bonus(
                props, pose
            )
        self._set_plan(props[score.argmax()], pose, timestamp)
        self.replan_count += 1
        self.step_latencies_ms.append(1000 * (perf_counter() - t0))

    def _track(self, timestamp, pose):
        # Inhibit the inherited 12s creep override while the visual stop head is active.
        if self.stop_prob >= 0.65:
            self.creep_left = 0
            self.creep_cool = max(self.creep_cool, 1)
        return super()._track(timestamp, pose)
