"""Blockwise 4-bit storage for frozen decoder projections and their input gradients.

The codebook uses normal quantiles with one exact zero and an extra positive level.
Signed byte residuals compress the block scales in groups of 256. Only the packed
representation survives between calls. This implementation needs no quantization SDK.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from statistics import NormalDist
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .parallel.comm import Group
from .parallel.tensor import (
    ColumnParallelLinear,
    RowParallelLinear,
    combine_output,
    expand_input,
    gather,
    scatter,
    shard_axis,
)

BLOCK = 64
SCALE_GROUP = 256
CHUNK = 16384  # Work on at most 1,048,576 values per temporary conversion buffer.
FIELDS = ("codes", "scale_codes", "scale_steps", "center")


def _levels() -> tuple[float, ...]:
    normal = NormalDist()
    end = 0.9677083333333334
    maximum = normal.inv_cdf(end)

    def side(index: int, bins: int) -> float:
        return normal.inv_cdf(0.5 + (end - 0.5) * index / bins) / maximum

    negative = [-side(i, 7) for i in range(7, 0, -1)]
    positive = [side(i, 8) for i in range(1, 9)]
    return (*negative, 0.0, *positive)


LEVELS = _levels()


def storage_bytes(elements: int) -> int:
    """Logical resident size of codes, nested scales, mean and local lookup table."""
    if elements < 1:
        raise ValueError("empty quantized tensor")
    blocks = math.ceil(elements / BLOCK)
    return (
        math.ceil(elements / 2) + blocks + 4 * (math.ceil(blocks / SCALE_GROUP) + 1 + len(LEVELS))
    )


@torch.no_grad()
def pack(weight: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Store the first element in the low nibble. Padding never changes a block maximum."""
    if weight.ndim != 2 or not weight.numel() or not weight.is_floating_point():
        raise ValueError("4-bit packing expects a nonempty floating-point matrix")
    flat = weight.detach().contiguous().view(-1)
    n = flat.numel()
    blocks = math.ceil(n / BLOCK)
    levels = torch.tensor(LEVELS, dtype=torch.float32, device=weight.device)
    edges = (levels[:-1] + levels[1:]) * 0.5
    codes = torch.empty(math.ceil(n / 2), dtype=torch.uint8, device=weight.device)
    scales = levels.new_empty(blocks)
    for first in range(0, blocks, CHUNK):
        lo, hi = first * BLOCK, min(n, (first + CHUNK) * BLOCK)
        x = F.pad(flat[lo:hi].float(), (0, (lo - hi) % BLOCK)).view(-1, BLOCK)
        maximum = x.abs().amax(1)
        scales[first : first + len(maximum)] = maximum
        x = x / maximum.masked_fill(maximum == 0, 1)[:, None]
        indices = torch.bucketize(x, edges).to(torch.uint8).flatten()
        encoded = indices[0::2] | (indices[1::2] << 4)
        codes[lo // 2 : (hi + 1) // 2] = encoded[: math.ceil((hi - lo) / 2)]
    if not torch.isfinite(scales).all():
        raise ValueError("cannot quantize a nonfinite weight")
    center = scales.mean().reshape(1)
    residuals = F.pad(scales - center, (0, -blocks % SCALE_GROUP)).view(-1, SCALE_GROUP)
    steps = residuals.abs().amax(1) / 127
    quantized = (residuals / steps.masked_fill(steps == 0, 1)[:, None]).round().clamp_(-127, 127)
    return codes, quantized.flatten()[:blocks].to(torch.int8), steps, center


@torch.no_grad()
def unpack(
    shape: tuple[int, int],
    codes: Tensor,
    scale_codes: Tensor,
    scale_steps: Tensor,
    center: Tensor,
    levels: Tensor | None = None,
    dtype: torch.dtype = torch.float32,
) -> Tensor:
    """Decode a single local projection, preserving odd dimensions and partial groups."""
    if len(shape) != 2 or min(shape) < 1:
        raise ValueError("invalid packed projection shape")
    n = math.prod(shape)
    blocks = math.ceil(n / BLOCK)
    if (
        codes.shape != (math.ceil(n / 2),)
        or codes.dtype != torch.uint8
        or scale_codes.shape != (blocks,)
        or scale_codes.dtype != torch.int8
        or scale_steps.shape != (math.ceil(blocks / SCALE_GROUP),)
        or center.shape != (1,)
        or scale_steps.dtype != torch.float32
        or center.dtype != torch.float32
    ):
        raise ValueError("invalid packed projection buffers")
    if levels is None:
        levels = torch.tensor(LEVELS, dtype=torch.float32, device=codes.device)
    scales = (
        scale_codes.float() * scale_steps.repeat_interleave(SCALE_GROUP)[:blocks] + center
    ).clamp_min_(0)
    result = torch.empty(n, dtype=dtype, device=codes.device)
    for first in range(0, blocks, CHUNK):
        lo, hi = first * BLOCK, min(n, (first + CHUNK) * BLOCK)
        encoded = codes[lo // 2 : (hi + 1) // 2]
        indices = torch.stack((encoded & 15, encoded >> 4), 1).flatten()
        vals = levels[indices.long()][: hi - lo]
        factors = scales[first : first + CHUNK].repeat_interleave(BLOCK)[: hi - lo]
        result[lo:hi].copy_(vals * factors)
    return result.view(shape)


class _Linear4(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: Tensor, shape: tuple[int, int], *buffers: Tensor) -> Tensor:
        ctx.shape, ctx.input_dtype = shape, x.dtype
        ctx.save_for_backward(*buffers)
        dtype = (
            torch.get_autocast_dtype(x.device.type)
            if torch.is_autocast_enabled(x.device.type)
            else x.dtype
        )
        return F.linear(x, unpack(shape, *buffers, dtype=dtype))

    @staticmethod
    def backward(ctx: Any, grad: Tensor):
        # A regular autograd linear would retain a dense frozen matrix for every projection.
        weight = unpack(ctx.shape, *ctx.saved_tensors, dtype=grad.dtype)
        return (grad.matmul(weight).to(ctx.input_dtype), None, *(None for _ in range(5)))


class FrozenProjection(nn.Module):
    """Drop-in frozen dense, column-parallel or row-parallel projection."""

    def __init__(self, linear: nn.Linear, *, packed: tuple[Tensor, ...] | None = None):
        super().__init__()
        if linear.weight.requires_grad:
            raise ValueError("freeze the source layer before packing")
        self.shape = tuple(linear.weight.shape)
        self.axis = shard_axis(linear.weight)
        self.bias = linear.bias
        self.group = getattr(linear, "group", Group())
        self.sequence = getattr(linear, "sequence", False)
        self.row = isinstance(linear, RowParallelLinear)
        self.column = isinstance(linear, ColumnParallelLinear)
        self.input_is_parallel = getattr(linear, "input_is_parallel", True)
        self.gather_output = getattr(linear, "gather_output", False)
        data = pack(linear.weight) if packed is None else packed
        for key, value in zip(FIELDS, data, strict=True):
            self.register_buffer(key, value)
        levels = torch.tensor(LEVELS, device=data[0].device, dtype=torch.float32)
        self.register_buffer("levels", levels, persistent=False)

    def forward(self, x: Tensor, *, expanded: bool = False) -> Tensor:
        if self.column and not expanded:
            x = expand_input(x, self.group, self.sequence)
        if self.row and not self.input_is_parallel:
            x = scatter(x, self.group)
        y = _Linear4.apply(
            x, self.shape, self.codes, self.scale_codes, self.scale_steps, self.center, self.levels
        )
        if self.row:
            y = combine_output(y, self.group, self.sequence)
        if self.bias is not None:
            y = y + self.bias.to(y.dtype)
        return gather(y, self.group) if self.gather_output else y


def compress_projections(
    model: nn.Module,
    *,
    provider: Callable[[str, nn.Linear], tuple[Tensor, ...]] | None = None,
) -> None:
    """Replace frozen block projections after LoRA injection. Keep the vocabulary head tied."""
    paths = [
        name
        for name, layer in model.named_modules()
        if isinstance(layer, nn.Linear)
        and ".blocks." in "." + name
        and not layer.weight.requires_grad
    ]
    if not paths:
        raise ValueError("no frozen block projections to compress")
    for name in paths:
        parent, _, attr = name.rpartition(".")
        linear = model.get_submodule(name)
        if not isinstance(linear, nn.Linear):
            raise TypeError("expected a linear projection")
        packed = provider(name, linear) if provider is not None else None
        setattr(model.get_submodule(parent), attr, FrozenProjection(linear, packed=packed))


def packed_shapes(model: nn.Module) -> dict:
    return {
        name: (module.shape, module.axis)
        for name, module in model.named_modules()
        if isinstance(module, FrozenProjection)
    }
