"""Restartable distributed snapshots. The manifest is the sole commit record."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import random
import re
import time
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import suppress
from dataclasses import asdict
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import numpy as np
import torch
from torch import Tensor, nn

from .config import Config, ParallelConfig
from .optim.engine import Optimizer
from .optim.precision import LossScaler
from .optim.shard import local_part
from .parallel.tensor import shard_axis
from .parallel.topology import Coordinate, Mesh, coordinates

VERSION = 1
TAG = re.compile(r"step-[0-9]{12,}-[0-9]{16,}")
logger = logging.getLogger(__name__)


class CheckpointError(RuntimeError):
    pass


def random_state(device: torch.device) -> dict[str, Any]:
    rng: Any = np.random.get_state()
    name, keys, pos, gauss, cached = rng
    return {
        "python": random.getstate(),
        "numpy": (name, keys.tolist(), pos, gauss, cached),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    }


def restore_random(data: dict[str, Any], device: torch.device) -> None:
    random.setstate(data["python"])
    name, keys, pos, gauss, cached = data["numpy"]
    np.random.set_state((name, np.array(keys, dtype=np.uint32), pos, gauss, cached))
    torch.set_rng_state(data["torch"])
    if data["cuda"] is not None and device.type == "cuda":
        torch.cuda.set_rng_state(data["cuda"], device)


def snapshot(
    cfg: Config,
    mesh: Mesh,
    model: nn.Module,
    optimizer: Optimizer,
    scaler: LossScaler,
    progress: dict[str, Any],
) -> dict[str, Any]:
    shapes = {
        n: tuple(getattr(p, "_tt_shape", p.shape))
        for n, p in model.named_parameters(remove_duplicate=False)
    }
    return {
        "version": VERSION,
        "config": cfg.to_dict(),
        "model": model.state_dict(),
        "shapes": shapes,
        "axes": {n: shard_axis(p) for n, p in model.named_parameters(remove_duplicate=False)},
        "optimizer": optimizer.state_dict(),
        "scaler": asdict(scaler),
        "rng": random_state(mesh.device),
        "scheduler": {
            "updates": optimizer.steps,
            "decay": cfg.train.decay,
            "warmup": cfg.train.warmup,
            "steps": cfg.train.steps,
        },
        "progress": progress,
    }


def _freeze(obj: Any) -> Any:
    if isinstance(obj, Tensor):
        return obj.detach().to("cpu", copy=True)
    if isinstance(obj, dict):
        return {k: _freeze(v) for k, v in obj.items()}
    if isinstance(obj, (tuple, list)):
        return type(obj)(_freeze(v) for v in obj)
    return obj


def _digest(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _durable(path: Path, writer: Callable) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.part")
    try:
        with tmp.open("wb") as f:
            writer(f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        if os.name == "posix":
            fd = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
    finally:
        tmp.unlink(missing_ok=True)


def _retry(fn: Callable, attempts: int = 3):
    for i in range(attempts):
        try:
            return fn()
        except Exception:
            if i + 1 == attempts:
                raise
            time.sleep(0.1 * 2**i)


def _filename(rank: int) -> str:
    return f"rank-{rank:06d}.pt"


class S3Mirror:
    """Mirror shards before committing a manifest. Credentials come from the SDK provider chain."""

    def __init__(self, uri: str):
        import boto3

        url = urlparse(uri)
        self.bucket, self.prefix = url.netloc, url.path.strip("/")
        if url.scheme != "s3" or not self.bucket or not self.prefix or url.query or url.fragment:
            raise ValueError("S3 checkpoints need s3://bucket/dedicated-prefix")
        self.client = boto3.client("s3")

    def key(self, tag: str, name: str) -> str:
        return f"{self.prefix}/{tag}/{name}"

    def upload(self, tag: str, path: Path) -> None:
        self.client.upload_file(str(path), self.bucket, self.key(tag, path.name))

    def download(self, tag: str, path: Path) -> None:
        _durable(
            path, lambda f: self.client.download_fileobj(self.bucket, self.key(tag, path.name), f)
        )

    def manifests(self) -> Iterator[str]:
        pager = self.client.get_paginator("list_objects_v2")
        for page in pager.paginate(Bucket=self.bucket, Prefix=self.prefix + "/"):
            for obj in page.get("Contents", []):
                name = obj["Key"][len(self.prefix) + 1 :]
                if (
                    name.endswith("/manifest.json")
                    and TAG.fullmatch(name.split("/")[0])
                    and name.count("/") == 1
                ):
                    yield name.split("/")[0]

    def remove(self, tag: str, name: str) -> None:
        self.client.delete_object(Bucket=self.bucket, Key=self.key(tag, name))


def reshard(parts: list[dict], mesh: Mesh, old: ParallelConfig) -> dict[str, Any]:
    """Repartition a single (TP, PP) line of DP shards on CPU, preserving logical order."""
    state = parts[0]
    if old.zero == 3:
        for name, shape in state["shapes"].items():
            flat = torch.cat([item["model"][name].reshape(-1) for item in parts])
            full = flat[: torch.Size(shape).numel()]
            state["model"][name] = local_part(full, mesh.dp, pad=True).clone()
    if old.zero:
        for name, values in state["optimizer"]["states"].items():
            n = torch.Size(state["shapes"][name]).numel()
            for key in values:
                flat = torch.cat([item["optimizer"]["states"][name][key] for item in parts])[:n]
                values[key] = local_part(flat, mesh.dp, pad=old.zero == 3).clone()
    return state


class Checkpoints:
    """At most one in-flight generation. Only the caller thread executes process collectives."""

    def __init__(self, directory: str | Path, mesh: Mesh, keep: int = 3, s3: str = ""):
        self.root, self.mesh, self.keep = Path(directory), mesh, keep
        if keep < 1:
            raise ValueError("retain at least one committed checkpoint")
        self.mirror = S3Mirror(s3) if s3 else None
        self.pool = ThreadPoolExecutor(1, thread_name_prefix="checkpoint")
        self.pending: tuple[str, Future] | None = None
        self.last_tag: str | None = None

    def _write(self, tag: str, data: dict) -> tuple[int, str]:
        path = self.root / tag / _filename(self.mesh.rank)
        _durable(path, lambda f: torch.save(data, f))
        digest = _digest(path)
        if self.mirror:
            self.mirror.upload(tag, path)
        return path.stat().st_size, digest

    def _agree(self, ok: bool) -> bool:
        bad = torch.tensor([int(not ok)], device=self.mesh.device)
        return self.mesh.world.all_reduce(bad).item() == 0

    def save(self, step: int, state: dict, asynchronous: bool = True) -> str:
        self.finish()
        if step < 0:
            raise ValueError("negative step")
        stamp = torch.tensor([step, time.time_ns()], device=self.mesh.device, dtype=torch.long)
        step, stamp_id = self.mesh.world.broadcast(stamp).tolist()
        tag = f"step-{step:012d}-{stamp_id}"
        # Never let background writes race a subsequent optimizer update or RNG change.
        payload = _freeze(state)
        self.pending = tag, self.pool.submit(_retry, lambda: self._write(tag, payload))
        if not asynchronous:
            self.finish()
        return tag

    def finish(self) -> None:
        if self.pending is None:
            return
        tag, future = self.pending
        self.pending = None
        try:
            size, digest = future.result()
            entry = [1, size, *bytes.fromhex(digest)]
        except Exception:
            logger.exception("rank %d could not write %s", self.mesh.rank, tag)
            entry = [0] * 34
        status = torch.tensor([entry], device=self.mesh.device, dtype=torch.long)
        rows = self.mesh.world.all_gather(status).tolist()
        if not all(row[0] for row in rows):
            raise CheckpointError(
                f"checkpoint {tag} was not committed. Retry after checking storage"
            )
        published = True
        if self.mesh.rank == 0:
            try:
                manifest = {
                    "version": VERSION,
                    "tag": tag,
                    "parallel": asdict(self.mesh.config),
                    "shards": [{"size": r[1], "sha256": bytes(r[2:]).hex()} for r in rows],
                }
                raw = json.dumps(manifest, sort_keys=True).encode()
                path = self.root / tag / "manifest.json"
                if not self.mirror and any(
                    not (path.parent / _filename(i)).is_file() for i in range(len(rows))
                ):
                    raise CheckpointError("checkpoints require shared storage or an S3 mirror")
                _retry(lambda: _durable(path, lambda f: f.write(raw)))
                if self.mirror:
                    _retry(lambda mirror=self.mirror: mirror.upload(tag, path))
            except Exception:
                logger.exception("could not publish generation %s", tag)
                published = False
        if not self._agree(published):
            raise CheckpointError("manifest publication failed")
        self.last_tag = tag
        if self.mesh.rank == 0:
            try:
                self._prune()
            except Exception:
                logger.exception("retention failed. Committed generation is intact")

    def _tags(self) -> list[str]:
        tags = {
            p.parent.name
            for p in self.root.glob("step-*/manifest.json")
            if TAG.fullmatch(p.parent.name) and not p.parent.is_symlink()
        }
        if self.mirror:
            tags.update(_retry(lambda mirror=self.mirror: list(mirror.manifests())))
        return sorted(tags, reverse=True)

    def _manifest(self, tag: str) -> dict:
        path = self.root / tag / "manifest.json"
        if not path.exists() and self.mirror:
            _retry(lambda mirror=self.mirror: mirror.download(tag, path))
        raw = json.loads(path.read_bytes())
        if raw["version"] != VERSION or raw["tag"] != tag:
            raise ValueError("invalid manifest version or generation")
        old = ParallelConfig(**raw["parallel"])
        if len(raw["shards"]) != old.world_size:
            raise ValueError("manifest references incomplete world")
        return raw

    def _prune(self) -> None:
        retained = 0
        for tag in self._tags():
            try:
                m = self._manifest(tag)
            except (KeyError, ValueError, OSError):
                continue
            directory = self.root / tag
            if directory.is_symlink():
                continue
            if retained < self.keep:
                # Never evict an older intact local snapshot to count a corrupt newer one.
                if self.mirror or all(
                    self._valid(directory / _filename(i), item)
                    for i, item in enumerate(m["shards"])
                ):
                    retained += 1
                continue
            names = ["manifest.json", *(_filename(i) for i in range(len(m["shards"])))]
            for name in names:
                if self.mirror:
                    self.mirror.remove(tag, name)
                (directory / name).unlink(missing_ok=True)
            with suppress(OSError):
                directory.rmdir()

    @staticmethod
    def _valid(path: Path, entry: dict) -> bool:
        return (
            path.is_file()
            and path.stat().st_size == entry["size"]
            and _digest(path) == entry["sha256"]
        )

    def _part(self, manifest: dict, rank: int) -> dict:
        tag = manifest["tag"]
        info = manifest["shards"][rank]
        path = self.root / tag / _filename(rank)
        if not self._valid(path, info):
            if self.mirror:
                _retry(lambda mirror=self.mirror: mirror.download(tag, path))
            if not self.mirror or not self._valid(path, info):
                raise CheckpointError(f"missing or corrupt {tag}/{path.name}")
        return torch.load(path, map_location="cpu", weights_only=True)

    def _collective_tags(self) -> list[str]:
        mesh = self.mesh
        raw = b""
        if mesh.rank == 0:
            try:
                raw = json.dumps(self._tags()).encode()
            except Exception:
                logger.exception("could not enumerate checkpoints")
        length = mesh.world.broadcast(torch.tensor([len(raw)], device=mesh.device)).item()
        if not length:
            raise CheckpointError("checkpoint listing failed")
        buf = (
            torch.tensor(list(raw), device=mesh.device, dtype=torch.uint8)
            if mesh.rank == 0
            else torch.empty(int(length), device=mesh.device, dtype=torch.uint8)
        )
        return json.loads(bytes(mesh.world.broadcast(buf).tolist()))

    def restore(self) -> dict | None:
        """All ranks choose the same last-known-good manifest, or fail together."""
        self.finish()
        mesh = self.mesh
        tags = self._collective_tags()
        for tag in tags:
            state = None
            try:
                m = self._manifest(tag)
                old = ParallelConfig(**m["parallel"])
                current = mesh.config
                if (old.tp, old.pp, old.chunks, old.zero) != (
                    current.tp,
                    current.pp,
                    current.chunks,
                    current.zero,
                ):
                    raise ValueError("TP, PP, chunks and sharding stage are immutable on resume")
                table = coordinates(old)
                if current.dp != old.dp:
                    if not current.elastic:
                        raise ValueError("enable elastic for DP changes")
                    ranks = [
                        table.index(Coordinate(i, mesh.tp.index, mesh.pp.index))
                        for i in range(old.dp)
                    ]
                    state = reshard([self._part(m, r) for r in ranks], mesh, old)
                else:
                    state = self._part(m, table.index(mesh.coord))
            except Exception as exc:
                logger.warning("rank %d rejected %s: %s", mesh.rank, tag, exc)
            if self._agree(state is not None):
                self.last_tag = tag
                return state
        if tags:
            raise CheckpointError("no complete compatible checkpoint was readable on every rank")
        return None

    def close(self) -> None:
        try:
            self.finish()
        finally:
            self.pool.shutdown(wait=True)

    def __enter__(self) -> Checkpoints:
        return self

    def __exit__(self, exc_type, *_exc) -> None:
        if exc_type is None:
            self.close()
        else:
            # Do not enter a new collective if another worker may have crashed.
            self.pool.shutdown(wait=True, cancel_futures=True)
