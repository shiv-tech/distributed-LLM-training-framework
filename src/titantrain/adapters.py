"""Low-rank updates to attention and MLP input projections."""

from __future__ import annotations

import hashlib
import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .parallel.tensor import ColumnParallelLinear, expand_input, mark


class LoRA(nn.Module):
    def __init__(self, base: ColumnParallelLinear, rank: int, alpha: float, seed: int):
        super().__init__()
        self.base = base
        self.scale = alpha / rank
        base.requires_grad_(False)
        device = torch.device("cpu") if base.weight.is_meta else base.weight.device
        self.a = nn.Parameter(base.weight.new_empty((rank, base.in_features), device=device))
        self.b = nn.Parameter(base.weight.new_zeros((base.out_features, rank), device=device))
        generator = torch.Generator(device=device).manual_seed(seed)
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5), generator=generator)
        mark(self.a, partial=True)
        mark(self.b, 0)

    def forward(self, x: Tensor, *, expanded: bool = False) -> Tensor:
        if not expanded:
            x = expand_input(x, self.base.group, self.base.sequence)
        return self.base(x, expanded=True) + F.linear(F.linear(x, self.a), self.b) * self.scale


def inject_lora(model: nn.Module, rank: int, alpha: float, seed: int) -> int:
    """Freeze the decoder. A is replicated with partial gradients and B is column-parallel."""
    model.requires_grad_(False)
    for name, layer in list(model.named_modules()):
        if isinstance(layer, ColumnParallelLinear) and not name.endswith("output.head"):
            parent, _, attr = name.rpartition(".")
            key = hashlib.blake2b(f"{seed}/{name}".encode(), digest_size=8).digest()
            replacement = LoRA(layer, rank, alpha, int.from_bytes(key, "little"))
            setattr(model.get_submodule(parent), attr, replacement)
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def merge_lora(weights: dict[str, Tensor], alpha: float) -> dict[str, Tensor]:
    result = weights.copy()
    for key in list(weights):
        if key.endswith(".a"):
            prefix = key[:-1]
            a = result.pop(key)
            b = result.pop(prefix + "b")
            result[prefix + "weight"] = result.pop(prefix + "base.weight") + b @ a * (
                alpha / a.size(0)
            )
            if prefix + "base.bias" in result:
                result[prefix + "bias"] = result.pop(prefix + "base.bias")
    return result
