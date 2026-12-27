"""Cartesian process mesh and deterministic communicator construction."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass, field
from datetime import timedelta

import torch
import torch.distributed as dist
from torch import nn

from ..config import ParallelConfig
from .comm import Group
from .placement import Coordinate as Coordinate
from .placement import coordinates as coordinates
from .placement import lines as lines


def select_device(requested: str, local_rank: int = 0) -> torch.device:
    if requested == "cpu" or (requested == "auto" and not torch.cuda.is_available()):
        return torch.device("cpu")
    if local_rank >= torch.cuda.device_count() or local_rank < 0:
        raise ValueError(f"no CUDA device at LOCAL_RANK={local_rank}")
    torch.cuda.set_device(local_rank)
    return torch.device("cuda", local_rank)


@dataclass
class Mesh:
    config: ParallelConfig = field(default_factory=ParallelConfig)
    device: torch.device = field(default_factory=lambda: torch.device("cpu"))
    rank: int = 0
    local_rank: int = 0
    world: Group = field(default_factory=Group)
    dp: Group = field(default_factory=Group)
    tp: Group = field(default_factory=Group)
    pp: Group = field(default_factory=Group)
    endpoints: Group | None = None
    channels: dict[tuple[int, bool], Group] = field(default_factory=dict)
    _owns_world: bool = False

    @property
    def coord(self) -> Coordinate:
        return Coordinate(self.dp.index, self.tp.index, self.pp.index)

    @classmethod
    def start(
        cls, config: ParallelConfig, device: str = "auto", init_method: str = "env://"
    ) -> Mesh:
        existing = dist.is_initialized()
        world = dist.get_world_size() if existing else int(os.getenv("WORLD_SIZE", "1"))
        rank = dist.get_rank() if existing else int(os.getenv("RANK", "0"))
        local = int(os.getenv("LOCAL_RANK", "0"))
        config = config.for_world(world)
        target = select_device(device, local)
        mesh = cls(config, target, rank, local)
        if world == 1:
            return mesh
        backend = "nccl" if target.type == "cuda" else "gloo"
        if not existing:
            dist.init_process_group(
                backend,
                init_method=init_method,
                rank=rank,
                world_size=world,
                timeout=timedelta(seconds=config.timeout_s),
            )
            mesh._owns_world = True
        elif dist.get_backend() != backend:
            raise ValueError(f"expected {backend} process group")
        mesh.world = Group(tuple(range(world)), rank, dist.group.WORLD, config.validate_collectives)
        try:
            topology = asdict(config)
            topology["nvme_dir"] = bool(config.nvme_dir)
            mesh.agree("parallel configuration", topology)
        except Exception:
            mesh.close()
            raise
        # Every rank visits every group in identical order, including non-members.
        for axis in "dtp":
            for ranks in lines(config, axis):
                line = mesh._group(ranks)
                if line:
                    setattr(mesh, f"{axis}p", line)
        if config.pp > 1:
            for ranks in lines(config, "p"):
                ends = mesh._group((ranks[0], ranks[-1]))
                if ends:
                    mesh.endpoints = ends
                # Distinct channels avoid tag dependence and send/receive cycles under NCCL.
                for edge in range(config.pp * config.chunks - 1):
                    pair = tuple(sorted((ranks[edge % config.pp], ranks[(edge + 1) % config.pp])))
                    for backward in (False, True):
                        channel = mesh._group(pair)
                        if channel:
                            mesh.channels[edge, backward] = channel
            # A first NCCL send may rendezvous synchronously with its peer while
            # creating the P2P communicator. Initialize every pair in group-creation
            # order, before ranks can diverge into different pipeline schedules.
            if backend == "nccl":
                mesh.prime_channels()
        return mesh

    def agree(self, label: str, value: dict) -> None:
        """Fail on inconsistent worker settings before scheduling shape-dependent work."""
        if self.world.size == 1:
            return
        digest = hashlib.sha256(json.dumps(value, sort_keys=True).encode()).digest()
        local = torch.tensor(list(digest), dtype=torch.uint8, device=self.device)
        observed = [torch.empty_like(local) for _ in self.world.ranks]
        # Use a fixed-size primitive even when the collective validation flags differ.
        dist.all_gather(observed, local, group=self.world.handle)
        if not all(torch.equal(local, candidate) for candidate in observed):
            raise ValueError(f"workers disagree on {label}")

    def prime_channels(self) -> None:
        """Materialize lazy P2P connections once, with identical ordering on shared peers."""
        byte = torch.zeros(1, dtype=torch.uint8, device=self.device)
        for channel in self.channels.values():
            if channel.index == 0:
                channel.send(byte, 1).wait()
            else:
                channel.recv(byte, 0).wait()
        self.barrier()

    def _group(self, ranks: tuple[int, ...]) -> Group | None:
        handle = None
        if len(ranks) > 1:
            handle = dist.new_group(list(ranks), timeout=timedelta(seconds=self.config.timeout_s))
        if self.rank not in ranks:
            return None
        return Group(ranks, ranks.index(self.rank), handle, self.config.validate_collectives)

    def hierarchy(self, local_size: int) -> tuple[Group, Group | None]:
        """Build equal contiguous host groups. Caller must know the physical placement."""
        if local_size < 1 or self.world.size % local_size:
            raise ValueError("host size must divide world size")
        leaders = tuple(range(0, self.world.size, local_size))
        local = None
        for first in leaders:
            candidate = self._group(tuple(range(first, first + local_size)))
            if candidate:
                local = candidate
        assert local is not None
        return local, self._group(leaders)

    @torch.no_grad()
    def broadcast_model(self, module: nn.Module) -> None:
        for tensor in (*module.parameters(), *module.buffers()):
            self.dp.broadcast(tensor)

    def barrier(self) -> None:
        if self.world.size > 1:
            dist.barrier(group=self.world.handle)

    def close(self) -> None:
        if self._owns_world and dist.is_initialized():
            dist.destroy_process_group()
            self._owns_world = False

    def __enter__(self) -> Mesh:
        return self

    def __exit__(self, *_exc) -> None:
        self.close()
