import gc

import pytest
import torch

from titantrain.config import Config, ModelConfig, ParallelConfig
from titantrain.parallel.pipeline import make_stages
from titantrain.parallel.topology import Mesh
from titantrain.planning import _counts, estimate, max_microbatch, recommend
from titantrain.runtime import (
    CopyEngine,
    CudaReplay,
    LifetimeTracker,
    TensorSpec,
    Workspace,
    hardware,
    storage_dtype,
)


def test_workspace():
    x = torch.ones(2, 12)
    spec = TensorSpec.of(x)
    assert spec.bytes == 96 and spec.partition(2, 1).shape == (2, 6)
    with pytest.raises(ValueError):
        spec.partition(5, 1)
    pool = Workspace(96)
    with pool.lease(spec) as first:
        address = first.data_ptr()
        with pool.lease(TensorSpec.of(torch.ones(30))):
            assert pool.active == 216
    assert pool.peak == 216 and pool.cached == 96
    with pool.lease(spec) as second:
        assert second.data_ptr() == address
    pool.clear()
    assert not pool.cached
    track = LifetimeTracker()
    obj = track.track(x.clone())
    assert track.live == 96
    del obj
    gc.collect()
    assert track.live == 0
    torch.testing.assert_close(CopyEngine().submit(x, torch.device("cpu")).wait(), x)
    with pytest.raises(ValueError):
        CudaReplay(lambda t: t, x)
    assert storage_dtype("fp8", x.device) == torch.float32
    with pytest.raises(ValueError):
        storage_dtype("fp8", x.device, strict=True)


def test_estimates():
    cfg = Config()
    estimate0 = estimate(cfg)
    assert estimate0.parameters == cfg.model.parameters() * 4
    assert estimate0.report(estimate0.total)["error_fraction"] == 0
    assert max_microbatch(cfg, 1) == 0
    assert max_microbatch(cfg, 10**9) == 2
    for item in recommend(cfg, 4, 2**30, 2):
        assert ParallelConfig(**item["parallel"]).world_size == 4
    assert recommend(cfg, 4, 128, 2) == []
    assert hardware().python


@pytest.mark.parametrize("kv", [1, 2, 4])
def test_plan_exact_parameter_count(kv):
    cfg = Config(
        ModelConfig(64, 12, 16, 5, 4, kv, 32, bias=True, norm="layer", position="learned"),
        ParallelConfig(dp=2, tp=2, pp=2),
    )
    mesh = Mesh(cfg.parallel)
    mesh.tp.ranks = (0, 1)
    mesh.pp.ranks = (0, 2)
    for rank in range(2):
        mesh.pp.index = rank
        stages = make_stages(cfg, mesh)
        assert _counts(cfg, rank)[0] == sum(p.numel() for p in stages.parameters())
