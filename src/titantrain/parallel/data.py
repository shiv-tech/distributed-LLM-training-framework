"""Gradient accumulation and ordered, asynchronous data-parallel reduction."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from .comm import Group, Pending


def bucket_plan(
    parameters: list[nn.Parameter], strategy: str, limit_bytes: int
) -> list[list[nn.Parameter]]:
    """Use reverse registration order so upper layers can overlap lower-layer backward."""
    if strategy not in {"parameter", "flat", "bucket", "async"} or limit_bytes <= 0:
        raise ValueError("invalid bucket strategy or capacity")
    buckets: list[list[nn.Parameter]] = []
    used = 0
    for p in reversed(parameters):
        size = p.numel() * p.element_size()
        if (
            not buckets
            or strategy == "parameter"
            or (strategy != "flat" and used + size > limit_bytes)
            or buckets[-1][0].dtype != p.dtype
            or buckets[-1][0].device != p.device
        ):
            buckets.append([])
            used = 0
        buckets[-1].append(p)
        used += size
    return buckets


@dataclass
class Bucket:
    params: list[nn.Parameter]
    storage: Tensor | None = None
    flight: Pending | None = None

    def pack(self) -> Tensor:
        if self.storage is None:
            self.storage = self.params[0].new_empty(sum(p.numel() for p in self.params))
        offset = 0
        for p in self.params:
            part = self.storage.narrow(0, offset, p.numel())
            if p.grad is None:
                part.zero_()
            else:
                part.copy_(p.grad.reshape(-1))
            offset += p.numel()
        return self.storage

    def unpack(self, divisor: int) -> None:
        if self.flight is None:
            raise RuntimeError("bucket was not launched")
        data = self.flight.wait()
        if divisor != 1:
            data.div_(divisor)
        offset = 0
        for p in self.params:
            if p.grad is not None:
                p.grad.copy_(data.narrow(0, offset, p.numel()).view_as(p))
            offset += p.numel()
        self.flight = None


class GradientReducer:
    """Call arm() immediately before the final backward, then finish() once per update.

    Set average=False when the loss is already divided by the global valid-token count.
    Unused parameters are reported collectively after draining every scheduled bucket.
    """

    def __init__(
        self,
        module: nn.Module,
        group: Group,
        strategy: str = "async",
        bucket_mb: float = 16,
        average: bool = True,
    ):
        self.group, self.strategy, self.average = group, strategy, average
        self.names = {p: n for n, p in module.named_parameters() if p.requires_grad}
        if not self.names:
            raise ValueError("no trainable parameters")
        self.buckets = [
            Bucket(bucket)
            for bucket in bucket_plan(list(self.names), strategy, max(1, int(bucket_mb * 1024**2)))
        ]
        self._next = 0
        self._ready: set[nn.Parameter] = set()
        self._armed = False
        self._paused = 0
        self._hooks = []
        if strategy == "async" and group.size > 1:
            self._hooks = [p.register_post_accumulate_grad_hook(self._on_grad) for p in self.names]

    @contextmanager
    def no_sync(self) -> Iterator[None]:
        self._paused += 1
        try:
            yield
        finally:
            self._paused -= 1

    def arm(self) -> None:
        if self._armed or self._paused:
            raise RuntimeError("arm only once outside no_sync")
        self._armed = True

    @torch.no_grad()
    def _on_grad(self, p: nn.Parameter) -> None:
        if self._armed and not self._paused:
            if p in self._ready:
                raise RuntimeError("a parameter was accumulated twice after the reducer was armed")
            self._ready.add(p)
            self._launch(force=False)

    def _launch(self, force: bool) -> None:
        while self._next < len(self.buckets):
            bucket = self.buckets[self._next]
            if not force and not self._ready.issuperset(bucket.params):
                break
            bucket.flight = self.group.all_reduce_async(bucket.pack())
            self._next += 1
            if self.strategy != "async":
                bucket.unpack(self.group.size if self.average else 1)

    @torch.no_grad()
    def finish(self) -> None:
        if self._paused:
            raise RuntimeError("cannot finish inside no_sync")
        unused = [name for p, name in self.names.items() if p.grad is None]
        if self.group.size > 1:
            self._launch(force=True)
            for bucket in self.buckets:
                if bucket.flight:
                    bucket.unpack(self.group.size if self.average else 1)
        self._ready.clear()
        self._next = 0
        self._armed = False
        device = next(iter(self.names)).device
        flag = torch.tensor(int(bool(unused)), dtype=torch.int32, device=device)
        if self.group.all_reduce(flag).item():
            raise RuntimeError(f"unused parameters in the data group, local names: {unused}")

    def close(self) -> None:
        for hook in self._hooks:
            hook.remove()
        self._hooks.clear()
