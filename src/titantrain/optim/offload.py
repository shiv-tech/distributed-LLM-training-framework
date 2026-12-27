"""File-backed FP32 optimizer state for an explicitly chosen local scratch volume."""

from __future__ import annotations

import logging
import os
import tempfile
from pathlib import Path

import torch
from torch import Tensor

log = logging.getLogger(__name__)


class MappedMoments:
    """Two FP32 arrays per slot. Checkpoint files are independent of this ephemeral mapping."""

    def __init__(self, directory: str, rank: int, widths: dict[str, int]):
        if any(size < 0 for size in widths.values()):
            raise ValueError("negative moment size")
        root = Path(directory)
        root.mkdir(parents=True, exist_ok=True)
        fd, name = tempfile.mkstemp(prefix=f"tt-adam-{rank:06d}-", suffix=".scratch", dir=root)
        self.path = Path(name)
        self.numel = 2 * sum(widths.values())
        self.data: Tensor | None = None
        try:
            with os.fdopen(fd, "wb") as stream:
                nbytes = self.numel * 4
                if nbytes and hasattr(os, "posix_fallocate"):
                    # Fail before training if a local Linux scratch volume cannot reserve space.
                    os.posix_fallocate(stream.fileno(), 0, nbytes)
                else:
                    stream.truncate(nbytes)
            # Fresh, zero-filled file. MAP_SHARED lets the OS evict dirty pages to local storage.
            self.data = torch.from_file(name, shared=True, size=self.numel, dtype=torch.float32)
        except BaseException:
            self.path.unlink(missing_ok=True)
            raise
        self.offsets = {}
        start = 0
        for key, size in widths.items():
            self.offsets[key] = (start, size)
            start += 2 * size

    def views(self, name: str) -> dict[str, Tensor]:
        if self.data is None:
            raise RuntimeError("optimizer storage is closed")
        offset, size = self.offsets[name]
        return {
            "m": self.data.narrow(0, offset, size),
            "v": self.data.narrow(0, offset + size, size),
        }

    def close(self) -> None:
        self.data = None
        try:
            self.path.unlink(missing_ok=True)
        except PermissionError:
            # On Windows an external live state_dict view can delay unmapping the file.
            log.warning("release all optimizer state views before removing %s", self.path)
