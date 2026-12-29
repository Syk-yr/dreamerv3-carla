import json

import pytest
import torch

from .prepare import digest, prepare


def test_pin(tmp_path):
    anchor = tmp_path / "stage1.ckpt"
    anchor.write_bytes(b"test")
    scorer = tmp_path / "student.pt"
    torch.save({"source": {"stage1": digest(anchor)}}, scorer)
    dest = tmp_path / "eval"
    prepare(tmp_path, dest, "SENSORS", scorer)
    assert (dest / "1.pt").resolve() == anchor
    assert json.loads((dest / "config.json").read_text())["wm_distill"][
        "sha256"
    ] == digest(scorer)
    with pytest.raises(FileExistsError):
        prepare(tmp_path, dest, "SENSORS", scorer)
    anchor.write_bytes(b"changed")
    with pytest.raises(ValueError):
        prepare(tmp_path, tmp_path / "invalid", "SENSORS", scorer)
