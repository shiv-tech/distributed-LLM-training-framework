"""The committed cursor counts real global samples, never prefetched or padded rows."""

from __future__ import annotations

import itertools
import math
import random
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

from ..config import Config
from ..parallel.topology import Mesh
from .corpus import Sample, documents, example, instructions, pack, texts
from .tokenizer import load_tokenizer


class BinaryDataset:
    """Open lazily on each worker. Validate token range in the selected page only."""

    def __init__(self, path: str, context: int, pad: int, vocab: int):
        size = Path(path).stat().st_size
        if size < 8 or size % 4:
            raise ValueError("invalid u32 binary token file")
        self.path, self.context, self.pad, self.vocab = path, context, pad, vocab
        self.length = math.ceil((size // 4 - 1) / context)
        self.data: np.memmap | None = None

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, index: int) -> Sample:
        if not 0 <= index < self.length:
            raise IndexError(index)
        if self.data is None:
            self.data = np.memmap(self.path, mode="r", dtype="<u4")
        start = index * self.context
        ids = self.data[start : start + self.context + 1]
        if int(ids.max()) >= self.vocab:
            raise ValueError("binary token exceeds configured vocabulary")
        return example(ids, self.context, self.pad)


class Synthetic:
    """An offline next-token task with a random starting point and predictable continuation."""

    def __init__(self, length: int, vocab: int, context: int, seed: int):
        self.length, self.vocab, self.context, self.seed = length, vocab, context, seed

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, index: int) -> Sample:
        if not 0 <= index < self.length:
            raise IndexError(index)
        start = random.Random(self.seed + index).randrange(self.vocab)
        ids = (torch.arange(self.context + 1) + start) % self.vocab
        return ids[:-1], ids[1:]


def read_examples(cfg: Config, path: str) -> Iterator[Sample]:
    data, m = cfg.data, cfg.model
    if path.endswith(".bin"):
        source = BinaryDataset(path, m.context, data.pad_id, m.vocab_size)
        for index in range(len(source)):
            yield source[index]
        return
    tokenizer = load_tokenizer(data.tokenizer)
    if tokenizer.vocab_size > m.vocab_size:
        raise ValueError("tokenizer exceeds model vocabulary")
    if cfg.train.mode == "sft":
        yield from instructions(path, tokenizer, m.context, data.pad_id)
    else:
        yield from pack(
            documents(texts(path, data.text_key, data.deduplicate), tokenizer),
            m.context,
            data.pad_id,
        )


class Indexed(Dataset):
    def __init__(self, cfg: Config, validation: bool):
        d, m = cfg.data, cfg.model
        path = d.validation if validation else d.path
        self.source: BinaryDataset | Synthetic | list[Sample]
        if not path:
            self.source = Synthetic(
                d.synthetic_samples,
                m.vocab_size,
                m.context,
                cfg.train.seed + int(validation) * 1_000_003,
            )
        elif path.endswith(".bin") and cfg.train.mode != "sft":
            self.source = BinaryDataset(path, m.context, d.pad_id, m.vocab_size)
        else:
            self.source = list(read_examples(cfg, path))
        if not len(self.source):
            raise ValueError("empty dataset")
        self.context, self.pad = m.context, d.pad_id

    def __len__(self):
        return len(self.source)

    def __getitem__(self, index: int):
        if index == -1:
            return torch.full((self.context,), self.pad), torch.full((self.context,), -100), index
        x, y = self.source[index]
        return x, y, index


def sample_order(
    size: int, cursor: int, batch: int, dp: int, rank: int, seed: int, shuffle: bool
) -> tuple[list[int], int]:
    """An O(1)-state affine permutation for each epoch, strided across data workers."""
    if min(size, batch, dp) < 1 or cursor < 0 or not 0 <= rank < dp:
        raise ValueError("invalid sampling domain")
    epoch, start = divmod(cursor, size)
    count = min(size - start, batch)
    offset, stride = 0, 1
    if shuffle:
        rng = random.Random(seed + epoch)
        offset = rng.randrange(size)
        stride = rng.randrange(1, size + 1)
        while math.gcd(stride, size) != 1:
            stride = stride % size + 1
    ids = [((start + i) * stride + offset) % size for i in range(rank, count, dp)]
    ids.extend([-1] * (math.ceil(count / dp) - len(ids)))
    return ids, count


class BatchSampler:
    def __init__(self, cfg: Config, size: int, cursor: int, rank: int, validation: bool = False):
        self.cfg, self.size, self.cursor, self.rank = cfg, size, cursor, rank
        self.validation = validation
        self.shuffle = cfg.data.shuffle and not validation

    def __iter__(self):
        pos = self.cursor
        while not self.validation or pos < self.size:
            ids, n = sample_order(
                self.size,
                pos,
                self.cfg.batch_size,
                self.cfg.parallel.dp,
                self.rank,
                self.cfg.train.seed,
                self.shuffle,
            )
            yield ids
            pos += n


@dataclass
class Batch:
    microbatches: list[Sample]
    consumed: int
    ids: list[int]


class BatchSource:
    """Prefetch may advance the producer. Only the caller commits Batch.consumed after a step."""

    def __init__(self, cfg: Config, mesh: Mesh, cursor: int = 0, validation: bool = False):
        if cursor < 0:
            raise ValueError("sample cursor cannot be negative")
        self.cfg, self.mesh, self.cursor = cfg, mesh, cursor
        self.validation = validation
        self.path = cfg.data.validation if validation else cfg.data.path
        self.stream = bool(cfg.data.streaming and self.path)
        self._iterator: Iterator[Sample]
        if self.stream:
            self._iterator = read_examples(cfg, self.path)
            self._skip(cursor)
        else:
            dataset = Indexed(cfg, validation)
            self.size = len(dataset)
            sampler = BatchSampler(cfg, self.size, cursor, mesh.dp.index, validation)
            workers = cfg.data.workers
            generator = torch.Generator().manual_seed(cfg.train.seed)
            self.loader = iter(
                DataLoader(
                    dataset,
                    batch_sampler=sampler,
                    num_workers=workers,
                    # Avoid forking a process after CUDA or a communicator has been initialized.
                    multiprocessing_context="spawn"
                    if workers and (mesh.device.type == "cuda" or mesh.world.size > 1)
                    else None,
                    pin_memory=mesh.device.type == "cuda",
                    generator=generator,
                    prefetch_factor=cfg.data.prefetch if workers else None,
                )
            )

    def _skip(self, count: int) -> None:
        """Replay a stable stream without retaining skipped samples."""
        while count:
            taken = sum(1 for _ in itertools.islice(self._iterator, count))
            count -= taken
            if not count:
                break
            self._iterator = read_examples(self.cfg, self.path)
            if taken == 0:
                try:
                    next(self._iterator)
                except StopIteration as exc:
                    raise ValueError("empty stream") from exc
                count -= 1

    def _stream_batch(self) -> tuple[Tensor, Tensor, list[int], int]:
        dp = self.mesh.dp
        local: list[Sample] = []
        count = 0
        for attempt in range(2):
            for row in itertools.islice(self._iterator, self.cfg.batch_size):
                if count % dp.size == dp.index:
                    local.append(row)
                count += 1
            if count:
                break
            if self.validation and self.cursor:
                raise StopIteration
            if attempt or self.validation:
                raise ValueError("empty stream")
            self._iterator = read_examples(self.cfg, self.path)
        ids = list(range(self.cursor + dp.index, self.cursor + count, dp.size))
        if len(local) < math.ceil(count / dp.size):
            pad = torch.full((self.cfg.model.context,), self.cfg.data.pad_id, dtype=torch.long)
            local.append((pad, torch.full_like(pad, -100)))
            ids.append(-1)
        return (
            torch.stack([x for x, _ in local]),
            torch.stack([y for _, y in local]),
            ids,
            count,
        )

    def next(self) -> Batch:
        """Training wraps at epoch boundaries. Validation stops after visiting each row once."""
        if self.stream:
            x, y, ids, n = self._stream_batch()
            if self.mesh.device.type == "cuda":
                x, y = x.pin_memory(), y.pin_memory()
        else:
            x, y, indices = next(self.loader)
            ids = indices.tolist()
            n = min(self.cfg.batch_size, self.size - self.cursor % self.size)
        self.cursor += n
        x = x.to(self.mesh.device, non_blocking=True)
        y = y.to(self.mesh.device, non_blocking=True)
        width = self.cfg.train.micro_batch
        return Batch(list(zip(x.split(width), y.split(width), strict=True)), n, ids)
