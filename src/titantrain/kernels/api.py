"""Explicit kernel dispatch. Requested backends never silently benchmark a fallback."""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor

from .reference import OPS


def run(name: str, *inputs: Tensor, backend: str = "torch", **kwargs: Any) -> Tensor:
    if name not in OPS:
        raise ValueError(f"unknown operator {name!r}")
    if backend == "torch":
        return OPS[name](*inputs, **kwargs)
    if not inputs or not all(x.is_cuda and x.device == inputs[0].device for x in inputs):
        raise ValueError("GPU operators require tensors on one CUDA device")
    if any(
        x.is_floating_point() and x.dtype not in (torch.float32, torch.float16, torch.bfloat16)
        for x in inputs
    ):
        raise ValueError("GPU operators support FP32, FP16 and BF16")
    with torch.cuda.device(inputs[0].device):
        if backend == "triton":
            from .triton_ops import dispatch
        elif backend == "native":
            from .native import dispatch
        else:
            raise ValueError(f"unknown backend {backend!r}")
        return dispatch(name, inputs, kwargs)
