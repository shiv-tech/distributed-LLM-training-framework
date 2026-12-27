"""PyTorch ownership and autograd rules for the optional C++20 CUDA module."""

from __future__ import annotations

import torch

SUPPORTED = {
    "add",
    "mul",
    "relu",
    "silu",
    "swiglu",
    "sum",
    "transpose",
    "matmul",
    "bmm",
    "rms_norm",
}


def _call(name, x, y=None, grad=None, eps=1e-5):
    import _titantrain_cuda as cuda

    with torch.cuda.device(x.device):
        if name in {"matmul", "bmm", "cublaslt", "cutlass"}:
            out = x.new_empty((*x.shape[:-1], y.size(-1)))
        elif name == "transpose":
            out = x.new_empty((x.size(1), x.size(0)))
        elif name == "sum":
            out = x.new_empty(())
            y = x.new_empty(1024)
        else:
            out = torch.empty_like(x)
        cuda.dispatch(name, x, y, grad, out, eps)
        return out


class _Native(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, y, name, eps):
        ctx.save_for_backward(x, y)
        ctx.name, ctx.eps = name, eps
        return _call(name, x, y, eps=eps)

    @staticmethod
    def backward(ctx, grad):
        x, y = ctx.saved_tensors
        op = ctx.name
        g = grad.contiguous()
        dy = None
        if op == "add":
            dx, dy = g, g
        elif op == "mul":
            dx, dy = _call(op, g, y), _call(op, g, x)
        elif op in ("silu", "relu"):
            dx = _call(op, x, grad=g)
        elif op == "sum":
            dx = grad.expand_as(x)
        elif op == "transpose":
            dx = _call(op, g)
        elif op in ("matmul", "bmm"):
            dx = _call(op, g, y.transpose(-1, -2).contiguous())
            dy = _call(op, x.transpose(-1, -2).contiguous(), g)
        else:
            import _titantrain_cuda as cuda

            with torch.cuda.device(x.device):
                dx, dy = torch.empty_like(x), torch.empty_like(y)
                scratch = x.new_empty(x.numel() // x.size(-1)) if op == "rms_norm" else None
                cuda.pair_backward(op, x, y, g, dx, dy, scratch, ctx.eps)
        return dx, dy, None, None


def dispatch(name, inputs, options):
    if name not in SUPPORTED:
        raise ValueError(f"native backend has no {name} kernel")
    if any(x.dtype != torch.float32 or not x.numel() for x in inputs):
        raise ValueError("native kernels require nonempty FP32 inputs")
    if name == "transpose" and inputs[0].ndim != 2:
        raise ValueError("native transpose requires a matrix")
    if len(inputs) != (2 if name in {"mul", "add", "swiglu", "matmul", "bmm", "rms_norm"} else 1):
        raise ValueError(f"wrong input count for {name}")
    y = inputs[1].contiguous() if len(inputs) == 2 else None
    return _Native.apply(inputs[0].contiguous(), y, name, options.get("eps", 1e-5))


@torch.no_grad()
def library_mm(a, b, library="cublaslt"):
    """Optional independent forward baselines. Time includes any descriptor setup."""
    if library not in {"cutlass", "cublaslt"} or a.ndim != 2 or b.ndim != 2:
        raise ValueError("expected two matrices and library cutlass or cublaslt")
    if not a.is_cuda or a.device != b.device or a.dtype != torch.float32 or b.dtype != a.dtype:
        raise ValueError("expected two FP32 matrices on one CUDA device")
    if not a.numel() or not b.numel() or a.shape[1] != b.shape[0]:
        raise ValueError("invalid matrix multiplication dimensions")
    return _call(library, a.contiguous(), b.contiguous())
