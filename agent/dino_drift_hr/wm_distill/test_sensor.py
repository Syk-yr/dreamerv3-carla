import hashlib
import importlib
from pathlib import Path

import pytest
import torch

from .student import STBEVScorer


def test_deployment(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]))
    agent = importlib.import_module("dino_drift_hr.wm_distill.sensor_agent")
    ckpt = tmp_path / "wm.pt"
    torch.save(
        {"source": {"stage1": "test"}, "state": STBEVScorer().state_dict()}, ckpt
    )
    cfg = {"path": str(ckpt), "sha256": hashlib.sha256(ckpt.read_bytes()).hexdigest()}
    spec = {
        "eval_track": "SENSORS",
        "no_rendering": False,
        "use_hr_teacher": False,
        "condition_on_belief": False,
        "sha256": "test",
        "model_config": {"wm_distill": cfg},
    }
    net = agent.attach(torch.nn.Linear(1, 1), spec)
    assert not hasattr(net.wm_scorer.world, "aux_bev")
    assert not hasattr(net.wm_scorer.world, "aux_occ")
    assert all(not p.requires_grad for p in net.wm_scorer.parameters())
    with pytest.raises(ValueError):
        agent.attach(net, {**spec, "sha256": "wrong"})
    with pytest.raises(ValueError):
        agent.attach(net, {**spec, "use_hr_teacher": True})
    with pytest.raises(ValueError):
        agent.attach(net, {**spec, "no_rendering": True})
