"""Microbatch backoff at a fresh torchrun rendezvous, never on a damaged worker group."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import BinaryIO

import torch
import torch.distributed as dist

from .config import Config
from .monitor.files import atomic_json
from .parallel.topology import Mesh

logger = logging.getLogger(__name__)


def _claim(directory: Path) -> BinaryIO:
    """Hold an advisory writer lock. Preserve the inode so contenders lock the same file."""
    directory.mkdir(parents=True, exist_ok=True)
    handle = (directory / ".titantrain.lock").open("a+b")
    try:
        if sys.platform == "win32":
            import msvcrt

            if handle.tell() == 0:
                handle.write(b"0")
                handle.flush()
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        return handle
    except BaseException:
        handle.close()
        raise


@contextmanager
def single_writer(cfg: Config, mesh: Mesh) -> Iterator[None]:
    """Rank zero owns the output directory until all of its writes have drained."""
    directory = Path(cfg.run.output)
    handle = None
    failure = None
    try:
        if mesh.rank == 0:
            try:
                handle = _claim(directory)
            except OSError as exc:
                failure = exc
        status = torch.tensor([int(failure is not None)], device=mesh.device)
        if mesh.world.broadcast(status).item():
            raise RuntimeError(
                f"cannot lock {directory}. Check for an active writer or a filesystem error"
            ) from failure
        yield
    finally:
        if handle is not None:
            handle.close()


def _generation(cfg: Config) -> tuple[Path, int] | None:
    job = os.getenv("TORCHELASTIC_RUN_ID")
    if not cfg.run.oom_backoff or not job:
        return None
    attempt = int(os.getenv("TORCHELASTIC_RESTART_COUNT", "0"))
    key = hashlib.sha256(job.encode()).hexdigest()[:32]
    return Path(cfg.run.output) / ".backoff" / key, attempt


def record_oom(cfg: Config, rank: int) -> int | None:
    """Leave a restart hint using only local I/O. No device allocation or collective is safe."""
    generation = _generation(cfg)
    if generation is None:
        return None
    directory, attempt = generation
    active = min(cfg.train.micro_batch, math.ceil(cfg.batch_size / cfg.parallel.dp))
    if active <= 1:
        return None
    next_size = max(1, active // 2)
    atomic_json(
        directory / f"oom-{attempt}-{rank}.json",
        {
            "attempt": attempt,
            "rank": rank,
            "micro_batch": next_size,
            "global_batch": cfg.batch_size,
        },
    )
    return next_size


def restart_config(cfg: Config, mesh: Mesh) -> Config:
    """Select the smallest durable hint visible to any survivor. Keep the effective batch fixed."""
    generation = _generation(cfg)
    mesh.agree(
        "restart settings",
        {
            "oom_backoff": cfg.run.oom_backoff,
            "attempt": generation[1] if generation else None,
            "batch": cfg.batch_size,
            "micro_batch": cfg.train.micro_batch,
        },
    )
    if generation is None or generation[1] <= 0:
        return cfg
    directory, attempt = generation
    size = cfg.train.micro_batch
    for file in directory.glob("oom-*.json"):
        try:
            record = json.loads(file.read_bytes())
            limit = record["micro_batch"]
            if (
                type(limit) is int
                and 0 < limit < size
                and 0 <= record["attempt"] < attempt
                and record["global_batch"] == cfg.batch_size
            ):
                size = limit
        except (OSError, TypeError, ValueError, KeyError):
            logger.warning("ignoring unreadable memory backoff file %s", file)
    agreed = int(mesh.world.all_reduce(torch.tensor(size, device=mesh.device), dist.ReduceOp.MIN))
    if agreed < cfg.train.micro_batch:
        logger.warning(
            "restart %d reduced microbatch to %d, global batch stays %d",
            attempt,
            agreed,
            cfg.batch_size,
        )
    return replace(
        cfg,
        train=replace(cfg.train, micro_batch=agreed, global_batch=cfg.batch_size),
        run=replace(cfg.run, resume=True),
    )
