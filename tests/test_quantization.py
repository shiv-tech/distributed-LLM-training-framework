"""Numerical and storage contracts of frozen 4-bit projections and portable exports."""

import os
from dataclasses import replace
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from distributed_utils import launch
from torch import nn

from titantrain.checkpoint import Checkpoints
from titantrain.config import Config, ModelConfig, ParallelConfig, TrainConfig
from titantrain.data.loader import BatchSource
from titantrain.export import export
from titantrain.model import Transformer
from titantrain.parallel.tensor import gather
from titantrain.parallel.topology import Mesh
from titantrain.planning import estimate
from titantrain.quantization import FIELDS, LEVELS, FrozenProjection, pack, storage_bytes, unpack
from titantrain.trainer import Trainer


@pytest.mark.parametrize("shape", [(1, 1), (3, 7), (7, 10), (251, 101), (1025, 1025)])
def test_packing(shape):
    matrix = torch.randn(shape, generator=torch.Generator().manual_seed(89))
    parts = pack(matrix)
    assert parts[0].numel() == (matrix.numel() + 1) // 2
    assert sum(p.numel() * p.element_size() for p in parts) + 64 == storage_bytes(matrix.numel())
    approx = unpack(shape, *parts)
    assert (approx - matrix).norm() / matrix.norm() < 0.15
    constant = torch.zeros_like(matrix)
    assert torch.equal(unpack(shape, *pack(constant)), constant)
    with pytest.raises(ValueError, match="buffers"):
        unpack(shape, parts[0][1:], *parts[1:])


def test_levels_and_invalid():
    assert len(LEVELS) == 16 and LEVELS[0] == -1 and LEVELS[-1] == 1 and LEVELS[7] == 0
    table = torch.tensor(LEVELS).view(4, 4)
    torch.testing.assert_close(unpack((4, 4), *pack(table)), table)
    with pytest.raises(ValueError, match="nonfinite"):
        pack(torch.tensor([[float("nan")]]))
    with pytest.raises(ValueError, match="freeze"):
        FrozenProjection(nn.Linear(4, 2))


def _check_linear(device):
    source = nn.Linear(67, 73, device=device).requires_grad_(False)
    projection = FrozenProjection(source)
    x = torch.randn(2, 3, 67, device=device, requires_grad=True)
    restored = unpack((73, 67), *(getattr(projection, name) for name in FIELDS))
    incoming = torch.randn(2, 3, 73, device=device)
    ref = F.linear(x, restored, source.bias)
    saved = []
    with torch.autograd.graph.saved_tensors_hooks(lambda t: saved.append(t) or t, lambda t: t):
        out = projection(x)
        (dx,) = torch.autograd.grad(out, x, incoming)
    torch.testing.assert_close(out, ref)
    torch.testing.assert_close(dx, incoming @ restored)
    assert all(t.shape != restored.shape for t in saved)
    assert not any(p.requires_grad for p in projection.parameters())


def test_projection_backward():
    _check_linear(torch.device("cpu"))


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_projection_cuda():
    _check_linear(torch.device("cuda"))


def _cfg(path, **kwargs):
    return Config(
        model=ModelConfig(64, 8, 32, 2, 4, 1, 63, bias=True),
        train=TrainConfig(
            steps=3,
            micro_batch=2,
            global_batch=5,
            mode="qlora",
            weights=str(path),
            lora_rank=3,
            **kwargs,
        ),
    )


@pytest.mark.parametrize("stage", [0, 3])
@pytest.mark.parametrize("precision", ["fp32", "bf16"])
def test_qlora_resume_and_merge(tmp_path, stage, precision):
    path = tmp_path / "base.pt"
    cfg = replace(_cfg(path, precision=precision), parallel=ParallelConfig(zero=stage))
    Transformer(cfg.model).save(path)
    mesh = Mesh(cfg.parallel)
    run = Trainer(cfg, mesh)
    try:
        params = dict(run.stages.named_parameters())
        before = {k: p.detach().clone() for k, p in params.items()}
        buffers = {k: p.clone() for k, p in run.stages.named_buffers()}
        assert sum(name.endswith(".codes") for name in buffers) == 7 * cfg.model.layers
        counts = estimate(cfg)
        assert counts.gradients == sum(p.numel() * 4 for p in params.values() if p.requires_grad)
        assert counts.optimizer == 2 * counts.gradients
        assert counts.parameters == sum(p.numel() * 4 for p in params.values()) + sum(
            p.element_size() * p.numel()
            for k, p in buffers.items()
            if not k.endswith((".sin", ".cos"))
        )
        assert (
            counts.parameters
            < estimate(replace(cfg, train=replace(cfg.train, mode="lora"))).parameters
        )
        source = BatchSource(cfg, mesh)
        row = run.step(source.next())
        assert not row["skipped"]
        changed = [k for k, p in params.items() if not torch.equal(p, before[k])]
        assert changed and all(k.endswith((".a", ".b")) for k in changed)
        assert all(torch.equal(v, buffers[k]) for k, v in run.stages.named_buffers())
        directory = tmp_path / "checkpoints"
        with Checkpoints(directory, mesh) as store:
            store.save(1, run.state(), asynchronous=False)
        path.unlink()
        data = source.next()
        run.step(data)
        with Checkpoints(directory, mesh) as store:
            retry = Trainer(replace(cfg, run=replace(cfg.run, resume=True)), mesh, store=store)
            try:
                retry.step(BatchSource(cfg, mesh, retry.progress.cursor).next())
                torch.testing.assert_close(
                    retry.stages.state_dict(), run.stages.state_dict(), rtol=0, atol=0
                )
                store.save(2, retry.state())
            finally:
                retry.close()
        export(directory, tmp_path / "merged.pt")
        merged = Transformer.load(tmp_path / "merged.pt")
        test = torch.arange(8)[None, :]
        run.stages.eval()
        torch.testing.assert_close(merged(test), run.stages["0"](test), rtol=1e-5, atol=1e-6)
    finally:
        run.close()


def _two_workers(mesh):
    folder = Path(os.environ["TT_QLORA_TEST"])
    cfg = _cfg(folder / "base.pt")
    cfg = replace(cfg, parallel=mesh.config, model=replace(cfg.model, hidden=64))
    run = Trainer(cfg, mesh)
    try:
        row = run.step(BatchSource(cfg, mesh).next())
        assert not row["skipped"]
        with Checkpoints(folder / "cp", mesh) as store:
            store.save(1, run.state())
        run.stages.eval()
        inputs = torch.arange(8)[None, :]
        logits = gather(run.stages["0"](inputs), mesh.tp)
        if mesh.rank == 0:
            export(folder / "cp", folder / "merged.pt")
            decoded = Transformer.load(folder / "merged.pt")
            torch.testing.assert_close(decoded(inputs), logits, atol=1e-6, rtol=1e-5)
        mesh.barrier()
    finally:
        run.close()


@pytest.mark.distributed
@pytest.mark.parametrize("tp", [1, 2])
def test_distributed_qlora(tmp_path, monkeypatch, tp):
    monkeypatch.setenv("TT_QLORA_TEST", str(tmp_path))
    cfg = _cfg(tmp_path / "base.pt")
    Transformer(replace(cfg.model, hidden=64)).save(cfg.train.weights)
    launch(
        tmp_path,
        ParallelConfig(dp=2 // tp, tp=tp, sequence=tp == 2, zero=3, timeout_s=90),
        _two_workers,
    )
