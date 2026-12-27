"""File rendezvous for independent single-machine Gloo or NCCL process groups."""

import os
import sys
from pathlib import Path

import torch
import torch.multiprocessing as mp

from titantrain.parallel.topology import Mesh


def _worker(rank, path, config, fn, device):
    torch.set_num_threads(1)
    os.environ.update(RANK=str(rank), WORLD_SIZE=str(config.world_size), LOCAL_RANK=str(rank))
    with Mesh.start(config, device, Path(path).as_uri()) as mesh:
        fn(mesh)


def launch(tmp_path, config, fn, *, device="cpu"):
    path = tmp_path / fn.__name__
    mp.start_processes(
        _worker,
        (str(path), config, fn, device),
        config.world_size,
        join=True,
        start_method="fork" if device == "cpu" and sys.platform.startswith("linux") else "spawn",
    )
