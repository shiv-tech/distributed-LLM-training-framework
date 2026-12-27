"""File rendezvous for independent single-machine Gloo or NCCL process groups."""

import faulthandler
import multiprocessing
import os
import sys
from pathlib import Path

import torch
import torch.multiprocessing as mp

from titantrain.parallel.topology import Mesh


def _worker(rank, path, config, fn, device, test_env):
    # The forkserver may predate this test's temporary directory.
    os.environ.update(test_env)
    os.environ.update(RANK=str(rank), WORLD_SIZE=str(config.world_size), LOCAL_RANK=str(rank))
    # A stuck native call can outlive the collective timeout. Dump this worker's
    # stacks and propagate a nonzero exit through the multiprocessing supervisor.
    faulthandler.dump_traceback_later(max(180, 2 * config.timeout_s), exit=True)
    try:
        torch.set_num_threads(1)
        with Mesh.start(config, device, Path(path).as_uri()) as mesh:
            fn(mesh)
    finally:
        faulthandler.cancel_dump_traceback_later()


def launch(tmp_path, config, fn, *, device="cpu"):
    path = tmp_path / fn.__name__
    method = "spawn"
    if (
        device == "cpu"
        and sys.platform.startswith("linux")
        and os.getenv("TITANTRAIN_TEST_SPAWN") != "1"
    ):
        # Share imported CPU kernels across the eight-worker test without forking
        # pytest on small Linux hosts. Use fresh interpreters on CI to isolate
        # native library state and background threads from other tests.
        method = "forkserver"
        multiprocessing.set_forkserver_preload(["torch", "torch._dynamo"])
    test_env = {k: v for k, v in os.environ.items() if k.startswith("TT_")}
    mp.start_processes(
        _worker,
        (str(path), config, fn, device, test_env),
        config.world_size,
        join=True,
        start_method=method,
    )
