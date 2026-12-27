"""Small, intentionally readable mathematical references for the kernel contracts."""

from __future__ import annotations

import math
from collections.abc import Callable

import torch
import torch.nn.functional as F
from torch import Tensor


def wide(x: Tensor) -> Tensor:
    return x.float() if x.dtype in (torch.float16, torch.bfloat16) else x


def rms_norm(x: Tensor, weight: Tensor, eps: float = 1e-5) -> Tensor:
    values = wide(x)
    return (values * torch.rsqrt(values.square().mean(-1, keepdim=True) + eps) * weight).to(x.dtype)


def layer_norm(x: Tensor, weight: Tensor, bias: Tensor, eps: float = 1e-5) -> Tensor:
    return F.layer_norm(x, (x.size(-1),), weight, bias, eps)


def rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Adjacent real/imag pairs, x=[B,H,S,D], tables=[S,D/2]."""
    if x.size(-1) % 2 or cos.shape != sin.shape or cos.shape != (x.size(-2), x.size(-1) // 2):
        raise ValueError("invalid rotary dimensions")
    a, b = x[..., 0::2], x[..., 1::2]
    return torch.stack((a * cos - b * sin, b * cos + a * sin), -1).flatten(-2).to(x.dtype)


def causal_mask(scores: Tensor, window: int = 0) -> Tensor:
    rows, cols = scores.shape[-2:]
    i = torch.arange(rows, device=scores.device)[:, None]
    j = torch.arange(cols, device=scores.device)
    mask = j <= i
    if window:
        mask &= j > i - window
    return scores.masked_fill(~mask, float("-inf"))


def attention(q: Tensor, k: Tensor, v: Tensor, window: int = 0, causal: bool = True) -> Tensor:
    if (
        q.ndim != 4
        or k.shape != v.shape
        or q.shape[-2:] != k.shape[-2:]
        or q.size(0) != k.size(0)
        or q.size(1) % k.size(1)
    ):
        raise ValueError("attention needs [B,H,S,D], matching B,S,D and Hq divisible by Hkv")
    repeat = q.size(1) // k.size(1)
    k, v = k.repeat_interleave(repeat, 1), v.repeat_interleave(repeat, 1)
    scores = wide(q) @ wide(k).transpose(-1, -2) / math.sqrt(q.size(-1))
    if causal:
        scores = causal_mask(scores, window)
    return (scores.softmax(-1) @ wide(v)).to(q.dtype)


def dropout(x: Tensor, mask: Tensor, p: float = 0.5) -> Tensor:
    """Use a supplied keep mask to compare implementations and exactly replay backward."""
    if x.shape != mask.shape or mask.dtype != torch.bool or not 0 <= p < 1:
        raise ValueError("dropout needs a matching bool mask and 0 <= p < 1")
    return x * mask / (1 - p)


def cross_entropy(x: Tensor, labels: Tensor, ignore_index: int = -100) -> Tensor:
    return F.cross_entropy(
        wide(x).reshape(-1, x.size(-1)),
        labels.reshape(-1),
        ignore_index=ignore_index,
        reduction="none",
    ).view_as(labels)


OPS: dict[str, Callable[..., Tensor]] = {
    "add": torch.add,
    "mul": torch.mul,
    "sum": lambda x: wide(x).sum(),
    "transpose": lambda x: x.transpose(-1, -2).contiguous(),
    "matmul": torch.mm,
    "bmm": torch.bmm,
    "relu": F.relu,
    "gelu": F.gelu,
    "silu": F.silu,
    "swiglu": lambda gate, up: F.silu(gate) * up,
    "softmax": lambda x: wide(x).softmax(-1).to(x.dtype),
    "log_softmax": lambda x: wide(x).log_softmax(-1).to(x.dtype),
    "layer_norm": layer_norm,
    "rms_norm": rms_norm,
    "dropout": dropout,
    "embedding": lambda weight, ids: F.embedding(ids, weight),
    "cross_entropy": cross_entropy,
    "causal_mask": causal_mask,
    "rope": rope,
    "attention": attention,
    "mha": attention,
    "gqa": attention,
    "tiled_attention": attention,
    "residual_rms": lambda x, residual, weight, eps=1e-5: rms_norm(x + residual, weight, eps),
    "bias_gelu": lambda x, bias: F.gelu(x + bias),
}
