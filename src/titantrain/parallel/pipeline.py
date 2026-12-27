"""Deterministic pipeline scheduling, simulation and point-to-point execution."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from time import perf_counter

import torch
from torch import Tensor, nn

from ..config import Config
from ..model import DecoderStage
from .comm import Pending
from .schedule import Event as Event
from .schedule import Schedule as Schedule
from .schedule import plan as plan
from .tensor import ParallelCrossEntropy
from .topology import Mesh


def make_stages(cfg: Config, mesh: Mesh) -> nn.ModuleDict:
    p = mesh.config
    stages = nn.ModuleDict()
    for i in range(mesh.pp.index, p.pp * p.chunks, p.pp):
        stage = DecoderStage(
            cfg.model,
            mesh.tp,
            stage=i,
            stages=p.pp * p.chunks,
            sequence=p.sequence,
            seed=cfg.train.seed,
            backend=cfg.train.kernel,
            recompute=cfg.train.recompute,
        )
        # For stage 3, partition host weights before moving the owned slices to CUDA.
        if p.zero != 3 and cfg.train.mode != "qlora":
            stage.place(mesh.device)
        stages[str(i)] = stage
    return stages


@dataclass
class PipelineStats:
    operations: int = 0
    peak_buffers: int = 0
    simulated_idle_fraction: float = 0
    wait_seconds: float = 0
    elapsed_seconds: float = 0

    @property
    def wait_fraction(self) -> float:
        return self.wait_seconds / self.elapsed_seconds if self.elapsed_seconds else 0.0


class Pipeline:
    """Run one effective batch. All TP and PP peers must supply corresponding batches."""

    def __init__(self, stages: nn.ModuleDict, mesh: Mesh, config: Config):
        self.stages, self.mesh, self.config = stages, mesh, config
        self.criterion = ParallelCrossEntropy(mesh.tp)
        self.stats = PipelineStats()

    def _receive(self, edge: int, backward: bool, shape: tuple[int, ...]) -> Tensor:
        channel = self.mesh.channels[edge, backward]
        out = torch.empty(shape, device=self.mesh.device, dtype=torch.float32)
        t = perf_counter()
        channel.recv(out, 1 - channel.index).wait()
        self.stats.wait_seconds += perf_counter() - t
        return out

    def _send(self, x: Tensor, edge: int, backward: bool) -> Pending:
        channel = self.mesh.channels[edge, backward]
        return channel.send(x.detach().float().contiguous(), 1 - channel.index)

    def run(
        self,
        batches: list[tuple[Tensor, Tensor]],
        multiplier: float | Tensor = 1.0,
        train: bool = True,
        last_backward: Callable[[], None] | None = None,
        context: Callable[[], AbstractContextManager] = nullcontext,
    ) -> Tensor:
        """Return the detached local loss sum on every stage. multiplier scales backward only."""
        p = self.mesh.config
        schedule = plan(p.pp, len(batches), p.schedule, p.chunks, train)
        timeline = list(schedule.local(self.mesh.pp.index))
        last = max((i for i, e in timeline if e.backward), default=-1)
        recv_ticks = {e: i for i, row in enumerate(schedule.ticks) for e in row if e is not None}
        self.stats = PipelineStats(simulated_idle_fraction=schedule.bubble)
        live: dict[tuple[int, int], tuple[Tensor, Tensor]] = {}
        flights: list[tuple[int, Pending]] = []
        loss = torch.zeros((), device=self.mesh.device, dtype=torch.float32)
        start = perf_counter()
        for tick, e in timeline:
            self.stats.operations += 1
            # A wait is safe only once the matching receive is in an earlier simulation tick.
            keep = []
            for ready, work in flights:
                if ready < tick:
                    work.wait()
                else:
                    keep.append((ready, work))
            flights = keep
            key = e.stage, e.micro
            tokens, labels = batches[e.micro]
            first, final = e.stage == 0, e.stage == schedule.stages - 1
            if not e.backward:
                if first:
                    x = tokens
                else:
                    seq = tokens.size(1) // (p.tp if p.sequence else 1)
                    x = self._receive(
                        e.stage - 1, False, (tokens.size(0), seq, self.config.model.dim)
                    )
                    x.requires_grad_(train)
                with torch.set_grad_enabled(train), context():
                    y = self.stages[str(e.stage)](x)
                    if final:
                        y = self.criterion(y, labels).sum()
                        loss.add_(y.detach())
                    else:
                        receiver = Event(e.stage + 1, e.micro, False)
                        flights.append((recv_ticks[receiver], self._send(y, e.stage, False)))
                if train:
                    live[key] = (x, y)
                    self.stats.peak_buffers = max(self.stats.peak_buffers, len(live))
            else:
                if tick == last and last_backward is not None:
                    last_backward()
                x, y = live.pop(key)
                if final:
                    (y * multiplier).backward()
                else:
                    grad = self._receive(e.stage, True, tuple(y.shape))
                    y.backward(grad.to(y.dtype))
                if not first:
                    assert x.grad is not None
                    receiver = Event(e.stage - 1, e.micro, True)
                    flights.append((recv_ticks[receiver], self._send(x.grad, e.stage - 1, True)))
            del x, y
        for _, work in flights:
            work.wait()
        if live:
            raise RuntimeError("unconsumed pipeline activations")
        self.mesh.pp.broadcast(loss, p.pp - 1)
        self.stats.elapsed_seconds = perf_counter() - start
        return loss

    @torch.no_grad()
    def sync_tied_gradients(self) -> None:
        """Treat the first and last copies as one logical weight for the optimizer."""
        ends = self.mesh.endpoints
        if ends is None or not self.config.model.tie_embeddings:
            return
        index = 0 if ends.index == 0 else self.mesh.config.pp * self.mesh.config.chunks - 1
        p = self.stages[str(index)].tied_parameter()
        if p is not None and p.requires_grad:
            if p.grad is None:
                raise RuntimeError("missing gradient on a tied endpoint")
            work = p.grad.to(self.mesh.device)
            ends.all_reduce(work)
            if work is not p.grad:
                p.grad.copy_(work)
