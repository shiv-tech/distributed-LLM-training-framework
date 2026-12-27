"""Experimental per-tensor FP8 projection math with an explicit CPU arithmetic reference.

Forward operands use E4M3, upstream derivatives use E5M2. Reductions accumulate
in FP32. The scale convention is x ~= encoded * scale, independently for each
local operand and microbatch. No global amax state needs to be checkpointed.
"""

from __future__ import annotations

import importlib.util
from collections.abc import Callable
from typing import Any

import torch
from torch import Tensor, nn

from ..parallel.tensor import ColumnParallelLinear, RowParallelLinear

E4M3 = torch.float8_e4m3fn
E5M2 = torch.float8_e5m2
# A 32-row tile lowers to conversions and FP16 MMA on the tested SM90 compiler.
# Check the emitted matrix instruction for this exact warp-group shape in test_codegen.
TILE = 64
STAGES = 2
Dot = Callable[[Tensor, Tensor, Tensor, Tensor], Tensor]


def available(device: torch.device) -> bool:
    return (
        device.type == "cuda"
        and torch.version.cuda is not None
        and torch.cuda.is_available()
        and torch.cuda.get_device_capability(device) >= (9, 0)
        and importlib.util.find_spec("triton") is not None
    )


@torch.no_grad()
def encode(x: Tensor, dtype: torch.dtype = E4M3) -> tuple[Tensor, Tensor]:
    if dtype not in (E4M3, E5M2) or not x.is_floating_point() or not x.numel():
        raise ValueError("expected a nonempty floating tensor and E4M3 or E5M2 output")
    limit = torch.finfo(dtype).max
    scale = (x.detach().abs().amax().float() / limit).clamp_min(1e-30)
    low = (x.float() / scale).clamp_(-limit, limit).to(dtype)
    return low.contiguous(), scale


def _device_dot(a: Tensor, b: Tensor, sa: Tensor, sb: Tensor) -> Tensor:
    import triton

    from .triton_ops import _mm

    m, k = a.shape
    n = b.shape[1]
    out = torch.empty(m, n, device=a.device, dtype=torch.float32)
    _mm[(triton.cdiv(m, TILE), triton.cdiv(n, TILE), 1)](
        a,
        b,
        out,
        m,
        n,
        k,
        *a.stride(),
        *b.stride(),
        TILE,
        TILE,
        TILE,
        num_warps=4,
        num_stages=STAGES,
    )
    return out.mul_(sa * sb)


def _reference_dot(a: Tensor, b: Tensor, sa: Tensor, sb: Tensor) -> Tensor:
    with torch.autocast(device_type=a.device.type, enabled=False):
        return (a.float() @ b.float()) * (sa * sb)


class _Projection(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: Tensor, w: Tensor, bias: Tensor | None, dot: Dot) -> Tensor:
        if x.ndim < 2 or w.ndim != 2 or x.shape[-1] != w.shape[-1] or x.device != w.device:
            raise ValueError("FP8 projection expects [...,K] and [N,K] on one device")
        if bias is not None and (bias.shape != (w.shape[0],) or bias.device != w.device):
            raise ValueError("FP8 projection bias must match output features")
        xx, sx = encode(x.reshape(-1, x.size(-1)))
        ww, sw = encode(w)
        ctx.save_for_backward(xx, ww, sx, sw)
        ctx.dot, ctx.shape, ctx.x_dtype, ctx.w_dtype = dot, x.shape, x.dtype, w.dtype
        ctx.b_dtype = bias.dtype if bias is not None else None
        out = dot(xx, ww.t(), sx, sw)
        if bias is not None:
            out.add_(bias.float())
        return out.view(*x.shape[:-1], w.size(0)).to(torch.bfloat16)

    @staticmethod
    def backward(ctx: Any, grad: Tensor):
        xx, ww, sx, sw = ctx.saved_tensors
        g = grad.reshape(-1, grad.size(-1))
        gg, sg = encode(g, E5M2)
        dx = dw = db = None
        if ctx.needs_input_grad[0]:
            dx = ctx.dot(gg, ww, sg, sw).reshape(ctx.shape).to(ctx.x_dtype)
        if ctx.needs_input_grad[1]:
            dw = ctx.dot(gg.t(), xx, sg, sx).to(ctx.w_dtype)
        if ctx.needs_input_grad[2]:
            db = g.float().sum(0).to(ctx.b_dtype)
        return dx, dw, db, None


def reference_linear(x: Tensor, weight: Tensor, bias: Tensor | None = None) -> Tensor:
    """Quantize to real FP8 storage but perform dot products in FP32, for tests only."""
    return _Projection.apply(x, weight, bias, _reference_dot)


def linear(x: Tensor, weight: Tensor, bias: Tensor | None = None) -> Tensor:
    """Triton FP8 matrix products. The explicit device path has no implicit fallback."""
    if not available(x.device):
        raise ValueError("FP8 training requires NVIDIA SM90 or newer and Triton")
    with torch.cuda.device(x.device):
        return _Projection.apply(x, weight, bias, _device_dot)


def enable(model: nn.Module) -> None:
    """Leave the LM head, normalizations, embeddings and replicated KV layers in AMP."""
    for name, layer in model.named_modules():
        if isinstance(layer, (ColumnParallelLinear, RowParallelLinear)) and not name.endswith(
            "output.head"
        ):
            layer.fp8 = True
