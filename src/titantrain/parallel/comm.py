"""Group-local tensor communication. Public rank arguments are group-relative."""

from __future__ import annotations

import math
import zlib
from collections import Counter
from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.distributed as dist
from torch import Tensor


@dataclass
class Pending:
    """Keep tensor storage alive until Work.wait has fenced the caller's stream."""

    work: Any
    tensor: Tensor
    inputs: tuple[Tensor, ...] = ()

    def wait(self) -> Tensor:
        if self.work is not None:
            self.work.wait()
            self.work = None
        self.inputs = ()
        return self.tensor


@dataclass
class Group:
    ranks: tuple[int, ...] = (0,)
    index: int = 0
    handle: Any = None
    validate: bool = False
    calls: Counter[str] = field(default_factory=Counter)
    payload: Counter[str] = field(default_factory=Counter)
    _sequence: int = 0
    _stream: torch.cuda.Stream | None = None

    @property
    def size(self) -> int:
        return len(self.ranks)

    @property
    def root(self) -> int:
        return self.ranks[0]

    def _record(self, op: str, x: Tensor, *, point: bool = False) -> None:
        if self.size == 1:
            return
        self.calls[op] += 1
        self.payload[op] += x.numel() * x.element_size()
        if not point and self.validate:
            # A fixed-size rendezvous detects ordering/shape errors before a variable collective.
            signature = (op, tuple(x.shape), str(x.dtype))
            tag = torch.tensor(
                [self._sequence, zlib.crc32(repr(signature).encode())],
                device=x.device,
                dtype=torch.int64,
            )
            signatures = [torch.empty_like(tag) for _ in self.ranks]
            dist.all_gather(signatures, tag, group=self.handle)
            if not all(torch.equal(t, tag) for t in signatures):
                raise RuntimeError(
                    f"collective mismatch at {self._sequence} in {self.ranks}: {signature}"
                )
            self._sequence += 1

    def stream(self, x: Tensor):
        if x.is_cuda and self.size > 1:
            if self._stream is None:
                self._stream = torch.cuda.Stream(device=x.device)
            self._stream.wait_stream(torch.cuda.current_stream(x.device))
            x.record_stream(self._stream)
            return torch.cuda.stream(self._stream)
        return nullcontext()

    def all_reduce_async(self, x: Tensor, op=dist.ReduceOp.SUM) -> Pending:
        if self.size == 1:
            return Pending(None, x)
        self._record(f"all_reduce/{op}", x)
        with self.stream(x):
            work = dist.all_reduce(x, op, group=self.handle, async_op=True)
        return Pending(work, x)

    def all_reduce(self, x: Tensor, op=dist.ReduceOp.SUM) -> Tensor:
        return self.all_reduce_async(x, op).wait()

    def broadcast(self, x: Tensor, src: int = 0) -> Tensor:
        if self.size > 1:
            self._record(f"broadcast/{src}", x)
            dist.broadcast(x, self.ranks[src], group=self.handle)
        return x

    def reduce(self, x: Tensor, dst: int = 0) -> Tensor:
        if self.size > 1:
            self._record(f"reduce/{dst}", x)
            dist.reduce(x, self.ranks[dst], group=self.handle)
        return x

    def gather_async(self, x: Tensor) -> Pending:
        """Concatenate same-sized shards on axis zero, avoiding a second cat buffer."""
        if self.size == 1:
            return Pending(None, x)
        x = x.contiguous()
        out = x.new_empty((self.size * x.size(0), *x.shape[1:]))
        self._record("all_gather", x)
        with self.stream(x):
            if x.is_cuda:
                out.record_stream(self._stream)
            work = dist.all_gather_into_tensor(out, x, group=self.handle, async_op=True)
        return Pending(work, out, (x,))

    def all_gather(self, x: Tensor, dim: int = 0) -> Tensor:
        if self.size == 1:
            return x
        return self.gather_async(x.movedim(dim, 0)).wait().movedim(0, dim).contiguous()

    def reduce_scatter_async(self, x: Tensor) -> Pending:
        if x.size(0) % self.size:
            raise ValueError("reduce_scatter requires equal leading chunks")
        if self.size == 1:
            return Pending(None, x)
        x = x.contiguous()
        out = x.new_empty((x.size(0) // self.size, *x.shape[1:]))
        self._record("reduce_scatter", x)
        with self.stream(x):
            if x.is_cuda:
                out.record_stream(self._stream)
            work = dist.reduce_scatter_tensor(out, x, group=self.handle, async_op=True)
        return Pending(work, out, (x,))

    def reduce_scatter(self, x: Tensor, dim: int = 0) -> Tensor:
        return self.reduce_scatter_async(x.movedim(dim, 0)).wait().movedim(0, dim).contiguous()

    def gather(self, x: Tensor, dst: int = 0) -> list[Tensor] | None:
        if self.size == 1:
            return [x]
        self._record(f"gather/{dst}", x)
        outputs = [torch.empty_like(x) for _ in self.ranks] if self.index == dst else None
        if x.is_cuda:
            # Use point-to-point primitives on NCCL versions without native gather.
            if outputs is None:
                self.send(x, dst).wait()
            else:
                for i, out in enumerate(outputs):
                    if i == dst:
                        out.copy_(x)
                    else:
                        self.recv(out, i).wait()
        else:
            dist.gather(x, outputs, dst=self.ranks[dst], group=self.handle)
        return outputs

    def scatter(self, out: Tensor, inputs: list[Tensor] | None, src: int = 0) -> Tensor:
        if self.index == src and (inputs is None or len(inputs) != self.size):
            raise ValueError("source must supply one tensor per rank")
        self._record(f"scatter/{src}", out)
        if self.size == 1 or out.is_cuda:
            if self.index == src:
                assert inputs is not None
                for i, x in enumerate(inputs):
                    if i == src:
                        out.copy_(x)
                    else:
                        self.send(x, i).wait()
            else:
                self.recv(out, src).wait()
        else:
            dist.scatter(out, inputs, src=self.ranks[src], group=self.handle)
        return out

    def all_to_all(self, x: Tensor) -> Tensor:
        if x.size(0) % self.size:
            raise ValueError("all_to_all requires equal leading chunks")
        if self.size == 1:
            return x
        self._record("all_to_all", x)
        out = torch.empty_like(x, memory_format=torch.contiguous_format)
        dist.all_to_all_single(out, x.contiguous(), group=self.handle)
        return out

    def send(self, x: Tensor, dst: int, tag: int = 0) -> Pending:
        self._record("send", x, point=True)
        x = x.contiguous()
        return Pending(dist.isend(x, self.ranks[dst], group=self.handle, tag=tag), x)

    def recv(self, out: Tensor, src: int, tag: int = 0) -> Pending:
        self._record("recv", out, point=True)
        return Pending(dist.irecv(out, self.ranks[src], group=self.handle, tag=tag), out)


def ring_all_reduce(x: Tensor, group: Group) -> Tensor:
    """Educational SUM using a ring reduce-scatter followed by ring all-gather."""
    n, rank = group.size, group.index
    if n == 1 or not x.numel():
        return x.clone()
    width = math.ceil(x.numel() / n)
    chunks = x.new_zeros(n, width)
    chunks.view(-1)[: x.numel()].copy_(x.reshape(-1))
    scratch = x.new_empty(width)
    for phase in range(2):
        for step in range(n - 1):
            i = (rank + phase - step) % n
            j = (i - 1) % n
            send_to, recv_from = group.ranks[(rank + 1) % n], group.ranks[(rank - 1) % n]
            ops = [
                dist.P2POp(dist.isend, chunks[i], send_to, group.handle),
                dist.P2POp(dist.irecv, scratch, recv_from, group.handle),
            ]
            group._record("ring/send", chunks[i], point=True)
            for work in dist.batch_isend_irecv(ops):
                work.wait()
            if phase == 0:
                chunks[j].add_(scratch)
            else:
                chunks[j].copy_(scratch)
    return chunks.flatten()[: x.numel()].reshape_as(x)


def tree_all_reduce(x: Tensor, group: Group) -> Tensor:
    """Binomial tree with reverse broadcast, including non-power-of-two sizes."""
    out = x.contiguous().clone()
    rank, n = group.index, group.size
    levels = [(1 << i) for i in range((n - 1).bit_length())]
    for width in levels:
        if rank % (2 * width) == width:
            group.send(out, rank - width).wait()
        elif rank % (2 * width) == 0 and rank + width < n:
            out.add_(group.recv(torch.empty_like(out), rank + width).wait())
    for width in reversed(levels):
        if rank % (2 * width) == width:
            group.recv(out, rank - width).wait()
        elif rank % (2 * width) == 0 and rank + width < n:
            group.send(out, rank + width).wait()
    return out


def hierarchical_all_reduce(x: Tensor, local: Group, leaders: Group | None) -> Tensor:
    """One reduction per host, a leaders-only collective, then a host broadcast."""
    out = local.reduce(x.clone())
    if local.index == 0:
        if leaders is None:
            raise ValueError("missing host leaders process group")
        leaders.all_reduce(out)
    return local.broadcast(out)
