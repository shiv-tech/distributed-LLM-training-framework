import gc

import pytest
import torch

from titantrain.config import Config, ModelConfig, ParallelConfig
from titantrain.parallel.pipeline import make_stages
from titantrain.parallel.topology import Mesh
from titantrain.planning import _counts, estimate, estimate_stages, max_microbatch, recommend
from titantrain.runtime import (
    CopyEngine,
    CudaReplay,
    LifetimeTracker,
    TensorSpec,
    Workspace,
    gpu_links,
    hardware,
    rdma_ports,
    storage_dtype,
)


def test_hardware_scope_and_fabric_parsing(tmp_path, monkeypatch):
    assert gpu_links(None) is None
    table = " GPU0 GPU1 GPU2 CPU Affinity\nGPU0 X NV4 SYS 0-11\nGPU1 NV4 X PHB 0-11\nGPU2 SYS PHB X 12-23"
    assert gpu_links(table) == {"GPU0-GPU1": "NV4", "GPU0-GPU2": "SYS", "GPU1-GPU2": "PHB"}
    assert rdma_ports(tmp_path) is None
    port = tmp_path / "mlx5_1" / "ports" / "1"
    port.mkdir(parents=True)
    (port / "link_layer").write_text("Ethernet\n")
    assert rdma_ports(tmp_path) == {"mlx5_1/1": {"link_layer": "Ethernet"}}

    def forbidden(*args):
        pytest.fail("a CPU worker should not query a CUDA context")

    monkeypatch.setattr(torch.cuda, "device_count", forbidden)
    monkeypatch.setattr(torch.cuda, "get_device_properties", forbidden)
    monkeypatch.setattr("titantrain.runtime._command", forbidden)
    assert hardware(torch.device("cpu")).gpus == []


def test_training_workspace_budget(monkeypatch):
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    gpu = Config.load("configs/gpu.toml")
    base = estimate(gpu)
    assert base.blas_workspace == 2 * 8320 * 1024
    assert base.report()["estimated_peak"] == base.total
    assert estimate(Config.load(overrides=("train.device=cpu",))).blas_workspace == 0
    deterministic = Config.load(overrides=("train.deterministic=true",))
    assert estimate(deterministic).blas_workspace == 2 * 32768 * 1024
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":16:8:128:1")
    assert estimate(gpu).blas_workspace == 2 * 256 * 1024
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", "invalid")
    assert estimate(gpu).total == base.total
    manual = Config.load("configs/gpu.toml", ("run.blas_workspace_kib=77",))
    assert estimate(manual).total == base.total - base.blas_workspace + 77 * 1024
    with pytest.raises(ValueError, match="blas_workspace"):
        Config.load(overrides=("run.blas_workspace_kib=-2",))
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":0:0")
    assert estimate(gpu).total == base.total - base.blas_workspace
    assert max_microbatch(gpu, base.total - 1, safety=1) == 2
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG")
    assert max_microbatch(gpu, base.total - 1, safety=1) == 1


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
    with pytest.raises(ValueError, match="positive microbatch"):
        estimate(cfg, 0)
    pipeline = Config(parallel=ParallelConfig(pp=3))
    stages = estimate_stages(pipeline)
    assert [e.stage for e in stages] == [0, 1, 2]
    assert stages[1].parameters < stages[0].parameters
    assert stages[1].workspace < stages[2].workspace
    assert max(e.total for e in stages) == estimate(pipeline).total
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
