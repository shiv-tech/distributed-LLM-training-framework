"""FP8 reference arithmetic and opt-in device tests. CPU checks never select an FP8 trainer."""

from dataclasses import replace

import pytest
import torch

from titantrain.config import Config, ModelConfig, TrainConfig
from titantrain.data.loader import BatchSource
from titantrain.kernels import fp8
from titantrain.model import Transformer
from titantrain.optim.precision import precision_dtype
from titantrain.parallel.topology import Mesh
from titantrain.trainer import Trainer


def _rounded(x, kind):
    # Independent expression for round-to-storage followed by decoding.
    limit = torch.finfo(kind).max
    amax = x.abs().max().float()
    if not amax:
        return torch.zeros_like(x, dtype=torch.float32)
    normalized = x.float() / amax
    return (normalized * limit).to(kind).float() * (amax / limit)


@pytest.mark.parametrize("kind", [torch.float8_e4m3fn, torch.float8_e5m2])
def test_fp8_encoding(kind):
    data = torch.tensor([0.0, -3.0, 2.0, 1.0, 0.75, 0.05])
    packed, scale = fp8.encode(data, kind)
    assert packed.dtype == kind and packed.element_size() == 1
    torch.testing.assert_close(packed.float() * scale, _rounded(data, kind))
    zeros, multiplier = fp8.encode(torch.zeros(17), kind)
    assert multiplier > 0 and not zeros.float().any()
    with pytest.raises(ValueError):
        fp8.encode(torch.empty(0), kind)


def test_projection_forward_and_adjoint():
    seed = torch.Generator().manual_seed(36)
    x = torch.randn(2, 9, 37, generator=seed, requires_grad=True)
    w = torch.randn(51, 37, generator=seed, requires_grad=True)
    b = torch.randn(51, generator=seed, requires_grad=True)
    y = fp8.reference_linear(x, w, b)
    grad = torch.randn(y.shape, generator=seed).bfloat16()
    dx, dw, db = torch.autograd.grad(y, (x, w, b), grad)
    xx = _rounded(x.detach(), fp8.E4M3).flatten(0, 1)
    ww = _rounded(w.detach(), fp8.E4M3)
    g = _rounded(grad, fp8.E5M2).flatten(0, 1)
    torch.testing.assert_close(y, (xx @ ww.T + b).view_as(y).bfloat16())
    torch.testing.assert_close(dx, (g @ ww).reshape_as(x), atol=1e-5, rtol=2e-5)
    torch.testing.assert_close(dw, g.T @ xx, atol=1e-5, rtol=2e-5)
    torch.testing.assert_close(db, grad.float().sum((0, 1)))


def test_cpu_rejection_and_scope():
    cpu = torch.device("cpu")
    assert not fp8.available(cpu)
    with pytest.raises(ValueError, match="SM90"):
        precision_dtype("fp8", cpu)
    with pytest.raises(ValueError, match="SM90"):
        fp8.linear(torch.ones(2, 3), torch.ones(4, 3))
    with pytest.raises(ValueError, match="QLoRA"):
        TrainConfig(mode="qlora", weights="test.pt", precision="fp8")
    model = Transformer(ModelConfig(32, 8, 16, 1, 2, 1, 32))
    fp8.enable(model)
    assert model.blocks["0"].attention.out.fp8
    assert model.blocks["0"].mlp.up.fp8
    assert not model.output.head.fp8


@pytest.mark.cuda
def test_real_fp8_projection_and_training():
    device = torch.device("cuda", 0)
    if not fp8.available(device):
        pytest.skip("requires native SM90 or later and Triton")
    x = torch.randn(2, 19, 51, device=device, requires_grad=True)
    w = torch.randn(67, 51, device=device, requires_grad=True)
    b = torch.randn(67, device=device, requires_grad=True)
    y = fp8.linear(x, w, b)
    expected = fp8.reference_linear(x, w, b)
    torch.testing.assert_close(y, expected, atol=0.025, rtol=0.008)
    g = torch.randn_like(y)
    torch.testing.assert_close(
        torch.autograd.grad(y, (x, w, b), g),
        torch.autograd.grad(expected, (x, w, b), g),
        atol=1e-4,
        rtol=2e-4,
    )
    cfg = Config(model=ModelConfig(64, 16, 64, 2, 4, 2, 128))
    cfg = replace(cfg, train=TrainConfig(device="cuda", precision="fp8", steps=3))
    mesh = Mesh(device=device)
    trainer = Trainer(cfg, mesh)
    try:
        source = BatchSource(cfg, mesh)
        for _ in range(3):
            assert not trainer.step(source.next())["skipped"]
        assert trainer.optimizer.steps == 3
    finally:
        trainer.close()
