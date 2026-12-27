import io
from dataclasses import replace

import pytest
import torch

from titantrain.config import Config, ParallelConfig, TrainConfig
from titantrain.optim.engine import Optimizer
from titantrain.optim.offload import MappedMoments
from titantrain.parallel.topology import Mesh
from titantrain.planning import estimate


def test_file_backed_moments_match_restart(tmp_path):
    layer = torch.nn.Linear(11, 3)
    ref = torch.nn.Linear(11, 3)
    ref.load_state_dict(layer.state_dict())
    mesh = Mesh(ParallelConfig(nvme_dir=str(tmp_path)))
    oracle = torch.optim.AdamW(ref.parameters(), lr=0.002, weight_decay=0.1)
    opt = Optimizer(layer, mesh)
    for step in range(4):
        opt.zero_grad()
        oracle.zero_grad()
        x = torch.randn(7, 11)
        ref(x).sum().backward()
        layer(x).sum().backward()
        oracle.step()
        opt.prepare()
        opt.step(0.002)
        torch.testing.assert_close(layer.state_dict(), ref.state_dict())
        assert opt.moments.path.stat().st_size == 36 * 8
        assert (
            opt.moments.views("weight")["m"].data_ptr()
            == opt.slots[layer.weight].state["m"].data_ptr()
        )
        if step == 1:
            checkpoint = io.BytesIO()
            torch.save(opt.state_dict(), checkpoint)
            opt.close()
            assert not list(tmp_path.iterdir())
            checkpoint.seek(0)
            opt = Optimizer(layer, mesh)
            opt.load_state_dict(torch.load(checkpoint, weights_only=True))
            assert opt.steps == 2
    opt.close()
    assert not list(tmp_path.iterdir())
    baseline = Config()
    host = replace(baseline, parallel=mesh.config)
    assert estimate(host).host_states == estimate(baseline).optimizer
    assert estimate(host).optimizer == 0


def test_offload_layout_validation(tmp_path):
    with pytest.raises(ValueError):
        Config(parallel=ParallelConfig(nvme_dir=str(tmp_path)), train=TrainConfig(optimizer="sgd"))
    with pytest.raises(ValueError):
        MappedMoments(str(tmp_path), 3, {"invalid": -1})
    moments = MappedMoments(str(tmp_path), 1, {"tail": 0, "normal": 5})
    assert moments.views("tail")["v"].numel() == 0
    assert not moments.views("normal")["m"].any()
    moments.close()
    with pytest.raises(RuntimeError):
        moments.views("tail")
