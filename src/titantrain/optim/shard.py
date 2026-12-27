"""Parameter-at-a-time partition boundaries and coalesced communication per execution unit."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor, nn
from torch.func import functional_call
from torch.utils.checkpoint import checkpoint

from ..model import DecoderStage
from ..parallel.comm import Group, Pending
from ..parallel.tensor import mark, shard_axis
from ..parallel.topology import Mesh


@dataclass(frozen=True)
class Layout:
    shapes: tuple[torch.Size, ...]
    degree: int

    @property
    def widths(self) -> list[int]:
        return [math.ceil(s.numel() / self.degree) for s in self.shapes]

    def pack(self, tensors: list[Tensor | None], device: torch.device) -> Tensor:
        """Pack [parameter][owner][slice] into one contiguous [owner][parameter][slice]."""
        widths = self.widths
        buffer = torch.zeros((self.degree, sum(widths)), device=device, dtype=torch.float32)
        offset = 0
        for value, shape, width in zip(tensors, self.shapes, widths, strict=True):
            if value is not None:
                flat = value.reshape(-1)
                if flat.numel() != shape.numel():
                    raise ValueError("sharding shape mismatch")
                if flat.numel() != self.degree * width:
                    flat = torch.nn.functional.pad(flat, (0, self.degree * width - flat.numel()))
                buffer[:, offset : offset + width].copy_(flat.view(self.degree, width))
            offset += width
        return buffer.flatten()

    def unpack(self, data: Tensor) -> tuple[Tensor, ...]:
        parts = data.view(self.degree, -1).split(self.widths, dim=1)
        return tuple(
            piece.contiguous().view(-1)[: shape.numel()].view(shape)
            for piece, shape in zip(parts, self.shapes, strict=True)
        )


def local_part(tensor: Tensor, group: Group, *, pad: bool = False) -> Tensor:
    flat = tensor.view(-1)
    width = math.ceil(flat.numel() / group.size)
    start = width * group.index
    piece = flat[start : start + width]
    if pad and piece.numel() != width:
        return torch.nn.functional.pad(piece, (0, width - piece.numel()))
    return piece


@dataclass
class Unit:
    names: list[str]
    params: list[nn.Parameter]
    layout: Layout
    group: Group
    device: torch.device

    def fetch(self) -> Pending:
        # Only memory owned by this rank lives across steps. Comm runs on the compute device.
        with torch.no_grad():
            packed = torch.cat([p.detach() for p in self.params]).to(self.device, non_blocking=True)
            return self.group.gather_async(packed)


class _Materialize(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, unit: Unit, pending: Pending, *params: Tensor):
        ctx.unit = unit
        ctx.set_materialize_grads(False)
        values = unit.layout.unpack(pending.wait())
        ctx.mark_non_differentiable(
            *(x for x, p in zip(values, params, strict=True) if not p.requires_grad)
        )
        return values

    @staticmethod
    def backward(ctx: Any, *grads: Tensor | None):
        unit = ctx.unit
        packed = unit.layout.pack(list(grads), unit.device)
        owned = unit.group.reduce_scatter(packed)
        result = [
            g.to(p.device) if p.requires_grad else None
            for g, p in zip(owned.split(unit.layout.widths), unit.params, strict=True)
        ]
        return (None, None, *result)


class ParameterShards:
    """ZeRO-3 execution via stateless module calls and rematerialization in backward.

    A shared Parameter is partitioned once even when it participates in two execution units.
    Checkpointing intercepts saved tensors so full weights expire after each unit's forward.
    """

    def __init__(self, mesh: Mesh):
        self.mesh = mesh
        self.units: dict[nn.Module, Unit] = {}
        self.inflight: dict[nn.Module, Pending] = {}

    @torch.no_grad()
    def attach(
        self,
        stage: DecoderStage,
        *,
        source: Callable[[str, nn.Parameter], Tensor] | None = None,
    ) -> None:
        """Partition real tensors, or bind a callback returning this DP owner's padded slice."""
        if stage.executor is not None:
            raise ValueError("stage already has a parameter executor")
        group = self.mesh.dp
        names = {p: name for name, p in stage.named_parameters()}
        for name, buf in stage.named_buffers():
            parent, _, attr = name.rpartition(".")
            setattr(stage.get_submodule(parent), attr, buf.to(self.mesh.device))
        target = torch.device("cpu") if self.mesh.config.parameter_cpu else self.mesh.device
        copies: dict[nn.Parameter, nn.Parameter] = {}
        for unit in stage.units():
            old = dict(unit.named_parameters())
            for name, param in old.items():
                if param.dtype != torch.float32:
                    raise ValueError("ZeRO-3 uses FP32 master parameters")
                if param not in copies:
                    if source is None:
                        if param.is_meta:
                            raise ValueError("metadata-only parameters require an owned source")
                        data = local_part(param.detach(), group, pad=True).to(target, copy=True)
                    else:
                        data = source(names[param], param).to(target, copy=True)
                    if (
                        data.shape != (math.ceil(param.numel() / group.size),)
                        or data.dtype != param.dtype
                    ):
                        raise ValueError(f"invalid owned slice for {names[param]}")
                    if target.type == "cpu" and self.mesh.device.type == "cuda":
                        data = data.pin_memory()
                    owner = nn.Parameter(data, requires_grad=param.requires_grad)
                    mark(owner, shard_axis(param), partial=getattr(param, "_tt_partial", False))
                    vars(owner)["_tt_shape"] = tuple(param.shape)
                    copies[param] = owner
                parent, _, attr = name.rpartition(".")
                unit.get_submodule(parent).register_parameter(attr, copies[param])
            self.units[unit] = Unit(
                list(old),
                [copies[p] for p in old.values()],
                Layout(tuple(p.shape for p in old.values()), group.size),
                group,
                self.mesh.device,
            )
        stage.executor = self

    def __call__(self, unit: nn.Module, x: Tensor, following: nn.Module | None) -> Tensor:
        info = self.units[unit]
        flight = self.inflight.pop(unit, None)

        def execute(value: Tensor) -> Tensor:
            nonlocal flight
            pending = flight if flight is not None else info.fetch()
            flight = None
            params = _Materialize.apply(info, pending, *info.params)
            return functional_call(unit, dict(zip(info.names, params, strict=True)), (value,))

        if self.mesh.config.prefetch and following is not None:
            # Queue current gather before the next, including the first unit of a microbatch.
            if flight is None:
                flight = info.fetch()
            self.inflight[following] = self.units[following].fetch()
        if unit.training and torch.is_grad_enabled():
            return checkpoint(execute, x, use_reentrant=False)
        return execute(x)
