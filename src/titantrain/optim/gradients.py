"""Ordered ZeRO-2 reductions with one in-flight bucket and deferred accumulation."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from ..parallel.comm import Group, Pending
from .shard import Layout


@dataclass
class _Flight:
    params: list[nn.Parameter]
    layout: Layout
    operation: Pending


class GradientShards:
    """Sum accumulated full gradients into owner slices.

    arm() opts into post-accumulation hooks for the last backward only. finish()
    without arm() remains a valid synchronous path. All ranks always issue the
    same ordered reduction list, including zero contributions for unused weights.
    """

    def __init__(self, buckets: list[list[nn.Parameter]], group: Group):
        self.buckets = buckets
        self.group = group
        self._hooks: list[torch.utils.hooks.RemovableHandle] = []
        self._ready: set[nn.Parameter] = set()
        self._flight: _Flight | None = None
        self._owners: dict[nn.Parameter, Tensor] = {}
        self._missing = False
        self._armed = False
        self._next = 0
        self.launched_in_backward = 0

    def arm(self) -> None:
        if self._armed:
            raise RuntimeError("gradient sharding already armed")
        if not self._hooks:
            self._hooks = [
                p.register_post_accumulate_grad_hook(self._accumulated)
                for bucket in self.buckets
                for p in bucket
            ]
        self._armed = True

    @torch.no_grad()
    def _accumulated(self, parameter: nn.Parameter) -> None:
        if self._armed:
            if parameter in self._ready:
                raise RuntimeError("a gradient was accumulated twice after sharding was armed")
            self._ready.add(parameter)
            self._launch(force=False)

    def _drain(self) -> None:
        if self._flight is None:
            return
        flight = self._flight
        # Store views into the contiguous local shard. Each owner's
        # padding is discarded, including any empty slices.
        parts = flight.operation.wait().split(flight.layout.widths)
        for p, part in zip(flight.params, parts, strict=True):
            remaining = max(0, p.numel() - self.group.index * part.numel())
            self._owners[p] = part[:remaining]
        self._flight = None

    def _launch(self, force: bool) -> None:
        while self._next < len(self.buckets):
            bucket = self.buckets[self._next]
            if not force and not self._ready.issuperset(bucket):
                break
            self._drain()
            layout = Layout(tuple(p.shape for p in bucket), self.group.size)
            packed = layout.pack([p.grad for p in bucket], bucket[0].device)
            for p in bucket:
                self._missing |= p.grad is None
                p.grad = None
            self._flight = _Flight(bucket, layout, self.group.reduce_scatter_async(packed))
            self._next += 1
            # The Pending object keeps packed alive until the receive stream is fenced.
            del packed

    @torch.no_grad()
    def finish(self) -> tuple[dict[nn.Parameter, Tensor], bool]:
        self.launched_in_backward = self._next
        self._launch(force=True)
        self._drain()
        owners, missing = self._owners, self._missing
        self._armed = False
        self._next = 0
        self._missing = False
        self._ready.clear()
        self._owners = {}
        return owners, missing

    def close(self) -> None:
        for hook in self._hooks:
            hook.remove()
        self._hooks.clear()
