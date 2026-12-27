"""Tensor- and sequence-parallel primitives. Activations use [batch, sequence, width]."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import Tensor, nn

from .comm import Group


def split(x: Tensor, group: Group, dim: int) -> Tensor:
    if x.size(dim) % group.size:
        raise ValueError(f"axis {dim} must divide evenly into {group.size} shards")
    return x.narrow(
        dim, group.index * (x.size(dim) // group.size), x.size(dim) // group.size
    ).contiguous()


class _Copy(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, group):
        ctx.group = group
        return x

    @staticmethod
    def backward(ctx, grad):
        return ctx.group.all_reduce(grad.contiguous().clone()), None


class _Sum(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, group):
        return group.all_reduce(x.contiguous().clone())

    @staticmethod
    def backward(ctx, grad):
        return grad, None


class _Gather(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, group, dim, reduce):
        ctx.group, ctx.dim, ctx.reduce = group, dim, reduce
        return group.all_gather(x, dim)

    @staticmethod
    def backward(ctx, grad):
        if ctx.reduce:
            return ctx.group.reduce_scatter(grad, ctx.dim), None, None, None
        return split(grad, ctx.group, ctx.dim), None, None, None


class _Scatter(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, group, dim, reduce):
        ctx.group, ctx.dim = group, dim
        if reduce:
            return group.reduce_scatter(x, dim)
        return split(x, group, dim)

    @staticmethod
    def backward(ctx, grad):
        return ctx.group.all_gather(grad, ctx.dim), None, None, None


def expand_input(x: Tensor, group: Group, sequence: bool) -> Tensor:
    if group.size == 1:
        return x
    if sequence:
        return _Gather.apply(x, group, 1, True)
    return _Copy.apply(x, group)


def combine_output(x: Tensor, group: Group, sequence: bool) -> Tensor:
    if group.size == 1:
        return x
    if sequence:
        return _Scatter.apply(x, group, 1, True)
    return _Sum.apply(x, group)


def gather(x: Tensor, group: Group, dim: int = -1) -> Tensor:
    return _Gather.apply(x, group, dim, False) if group.size > 1 else x


def scatter(x: Tensor, group: Group, dim: int = -1) -> Tensor:
    return _Scatter.apply(x, group, dim, False) if group.size > 1 else x


def mark(p: nn.Parameter | None, axis: int | None = None, *, partial: bool = False) -> None:
    """Record the logical weight layout and whether replicated gradients need a sum."""
    if p is not None:
        vars(p).update(_tt_axis=axis, _tt_partial=partial)


def shard_axis(p: Tensor) -> int | None:
    return getattr(p, "_tt_axis", None)


@torch.no_grad()
def sync_replicas(
    module: nn.Module,
    group: Group,
    device: torch.device | None = None,
    gradient: Callable[[nn.Parameter], Tensor | None] | None = None,
) -> None:
    """Sum TP contributions to the same logical slice, including ZeRO-2 owner views."""
    for p in module.parameters():
        if not getattr(p, "_tt_partial", False):
            continue
        grad = gradient(p) if gradient else p.grad
        if grad is not None and grad.numel():
            work = grad.to(device) if device is not None else grad
            group.all_reduce(work)
            if work is not grad:
                grad.copy_(work)


@torch.no_grad()
def full_weights(module: nn.Module, group: Group) -> dict[str, Tensor]:
    """Collective on TP. Includes aliases such as tied LM heads."""
    result = {}
    for name, p in module.named_parameters(remove_duplicate=False):
        axis = shard_axis(p)
        result[name] = (p if axis is None else group.all_gather(p, axis)).detach().cpu().clone()
    return result


def weight_slice(name: str, p: nn.Parameter, weights: dict[str, Tensor], group: Group) -> Tensor:
    """Select one TP shard from a portable state dictionary and verify its local shape."""
    full = weights[name]
    axis = shard_axis(p)
    value = split(full, group, axis) if axis is not None else full
    if value.shape != p.shape:
        raise ValueError(f"{name}: expected shard {tuple(p.shape)}, got {tuple(value.shape)}")
    return value


@torch.no_grad()
def load_full_weights(module: nn.Module, weights: dict[str, Tensor], group: Group) -> None:
    for name, p in module.named_parameters():
        p.copy_(weight_slice(name, p, weights, group))


class ColumnParallelLinear(nn.Linear):
    """Split output features. Optionally gather outputs, e.g. for inference."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        group: Group,
        bias: bool = False,
        *,
        gather_output: bool = False,
        sequence: bool = False,
    ):
        if out_features % group.size:
            raise ValueError("out_features must divide evenly over TP")
        super().__init__(in_features, out_features // group.size, bias=bias)
        self.group, self.gather_output, self.sequence = group, gather_output, sequence
        self.fp8 = False
        mark(self.weight, 0)
        mark(self.bias, 0)

    def forward(self, x: Tensor, *, expanded: bool = False) -> Tensor:
        x = x if expanded else expand_input(x, self.group, self.sequence)
        if self.fp8:
            from ..kernels.fp8 import linear

            y = linear(x, self.weight, self.bias)
        else:
            y = F.linear(x, self.weight, self.bias)
        return gather(y, self.group) if self.gather_output else y


class RowParallelLinear(nn.Linear):
    """Split input features. Add a single replicated bias after summation."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        group: Group,
        bias: bool = False,
        *,
        input_is_parallel: bool = True,
        sequence: bool = False,
    ):
        if in_features % group.size:
            raise ValueError("in_features must divide evenly over TP")
        super().__init__(in_features // group.size, out_features, bias=bias)
        self.group, self.input_is_parallel, self.sequence = group, input_is_parallel, sequence
        self.fp8 = False
        mark(self.weight, 1)
        mark(self.bias, partial=sequence)

    def forward(self, x: Tensor) -> Tensor:
        local = x if self.input_is_parallel else scatter(x, self.group)
        if self.fp8:
            from ..kernels.fp8 import linear

            partial = linear(local, self.weight)
        else:
            partial = F.linear(local, self.weight)
        out = combine_output(partial, self.group, self.sequence)
        return out if self.bias is None else out + self.bias.to(out.dtype)


def _validate_ids(ids: Tensor, vocab: int, ignore: int | None = None) -> None:
    """Validate global IDs before masking non-owned entries on each tensor rank."""
    valid = (ids >= 0) & (ids < vocab)
    if ignore is not None:
        valid.logical_or_(ids == ignore)
    message = f"token index outside global vocabulary [0, {vocab})"
    if ids.is_cuda:
        # No host synchronization in the GPU training path.
        torch._assert_async(valid.all(), message)
    elif not valid.all():
        raise IndexError(message)


class VocabParallelEmbedding(nn.Embedding):
    def __init__(self, vocab: int, dim: int, group: Group):
        if vocab % group.size:
            raise ValueError("vocabulary must be divisible by TP")
        super().__init__(vocab // group.size, dim)
        self.start = group.index * self.num_embeddings
        self.group = group
        mark(self.weight, 0)

    def forward(self, tokens: Tensor) -> Tensor:
        if self.group.size == 1:
            return F.embedding(tokens, self.weight)
        _validate_ids(tokens, self.num_embeddings * self.group.size)
        ids = tokens - self.start
        remote = (ids < 0) | (ids >= self.num_embeddings)
        out = F.embedding(ids.masked_fill(remote, 0), self.weight)
        return combine_output(out.masked_fill(remote.unsqueeze(-1), 0), self.group, False)


class _ShardedCE(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, logits: Tensor, labels: Tensor, group: Group, ignore: int) -> Tensor:
        width = logits.size(-1)
        flat = logits.reshape(-1, width).float()
        y = labels.reshape(-1)
        valid = y != ignore
        local = y - group.index * width
        owned = valid & (local >= 0) & (local < width)
        index = local.masked_fill(~owned, 0).unsqueeze(1)
        maximum = group.all_reduce(flat.amax(1), dist.ReduceOp.MAX)
        shifted = flat - maximum.unsqueeze(1)
        correct = shifted.gather(1, index).squeeze(1).masked_fill(~owned, 0)
        exp = shifted.exp_()
        # Pack both statistics into one SUM and never reconstruct full vocabulary logits.
        denom, target = group.all_reduce(torch.stack([exp.sum(1), correct])).unbind()
        probs = exp.div_(denom[:, None])
        ctx.save_for_backward(probs, index, owned, valid)
        ctx.shape, ctx.dtype = logits.shape, logits.dtype
        return (denom.log() - target).masked_fill(~valid, 0).view_as(labels)

    @staticmethod
    def backward(ctx, grad):
        probs, index, owned, valid = ctx.saved_tensors
        dx = probs.scatter_add(1, index, -owned[:, None].to(probs.dtype))
        dx.mul_(grad.reshape(-1, 1)).masked_fill_(~valid[:, None], 0)
        return dx.view(ctx.shape).to(ctx.dtype), None, None, None


class ParallelCrossEntropy(nn.Module):
    """Unreduced stable cross-entropy on local vocabulary logits."""

    def __init__(self, group: Group, ignore_index: int = -100):
        super().__init__()
        self.group = group
        self.ignore_index = ignore_index

    def forward(self, logits: Tensor, labels: Tensor) -> Tensor:
        if logits.ndim < 2 or logits.shape[:-1] != labels.shape or labels.dtype != torch.long:
            raise ValueError("expected long labels matching all non-vocabulary dimensions")
        if logits.size(-1) == 0 or not logits.is_floating_point() or logits.device != labels.device:
            raise ValueError(
                "expected floating logits with a nonempty vocabulary on labels' device"
            )
        if self.group.size == 1:
            return F.cross_entropy(
                logits.flatten(0, -2).float(),
                labels.flatten(),
                reduction="none",
                ignore_index=self.ignore_index,
            ).view_as(labels)
        _validate_ids(labels, logits.size(-1) * self.group.size, self.ignore_index)
        return _ShardedCE.apply(logits, labels, self.group, self.ignore_index)
