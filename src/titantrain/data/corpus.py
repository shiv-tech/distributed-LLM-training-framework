"""File ingestion, bounded-buffer packing and instruction masking."""

from __future__ import annotations

import hashlib
import json
import os
import unicodedata
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

from .tokenizer import Tokenizer

Sample = tuple[Tensor, Tensor]
# These are opt-in adapters. No dataset or third-party text ships in the repository.
SOURCES = {
    "tinystories": ("roneneldan/TinyStories", None),
    "wikitext": ("Salesforce/wikitext", "wikitext-2-raw-v1"),
    "fineweb-edu": ("HuggingFaceFW/fineweb-edu", "sample-10BT"),
    "openwebtext": ("Skylion007/openwebtext", None),
}


def input_files(path: Path) -> Iterator[Path]:
    if path.is_dir():
        formats = {".txt", ".json", ".jsonl", ".parquet", ".arrow", ".ipc"}
        for item in sorted(path.iterdir()):
            if item.is_file() and item.suffix.lower() in formats:
                yield item
    else:
        yield path


def records(path: str, text_key: str = "text") -> Iterator[dict[str, Any]]:
    if path.startswith("hf:"):
        from datasets import load_dataset

        name, _, split = path[3:].partition(":")
        name, _, revision = name.partition("@")
        if name not in SOURCES:
            raise ValueError(f"unknown dataset {name!r}, expected one of {sorted(SOURCES)}")
        repo, subset = SOURCES[name]
        yield from load_dataset(
            repo, subset, streaming=True, split=split or "train", revision=revision or None
        )
        return
    file = Path(path)
    if file.is_dir():
        for item in input_files(file):
            yield from records(str(item), text_key)
        return
    ext = file.suffix.lower()
    if ext == ".txt":
        with file.open(encoding="utf-8-sig") as stream:
            for line in stream:
                yield {text_key: line.rstrip("\r\n")}
    elif ext in {".jsonl", ".json"}:
        with file.open(encoding="utf-8-sig") as stream:
            if ext == ".json":
                values: Iterable[Any]
                raw = json.load(stream)
                values = raw if isinstance(raw, list) else [raw]
            else:
                values = (json.loads(line) for line in stream if line.strip())
            for i, value in enumerate(values):
                if isinstance(value, str):
                    value = {text_key: value}
                if not isinstance(value, dict):
                    raise ValueError(f"{file}: record {i + 1} must be text or an object")
                yield value
    elif ext == ".parquet":
        import pyarrow.parquet as pq

        for batch in pq.ParquetFile(file).iter_batches(batch_size=1024):
            yield from batch.to_pylist()
    elif ext in {".arrow", ".ipc"}:
        import pyarrow as pa

        with pa.memory_map(str(file), "r") as stream:
            try:
                reader = pa.ipc.open_file(stream)
            except pa.ArrowInvalid:
                stream.seek(0)
                yield from (
                    row for batch in pa.ipc.open_stream(stream) for row in batch.to_pylist()
                )
            else:
                for i in range(reader.num_record_batches):
                    yield from reader.get_batch(i).to_pylist()
    else:
        raise ValueError(f"unsupported dataset {file}")


def normalize(value: Any) -> str:
    if not isinstance(value, str):
        raise ValueError("expected a string field")
    return unicodedata.normalize("NFC", value.replace("\r\n", "\n").replace("\r", "\n"))


def texts(path: str, key: str = "text", deduplicate: bool = False) -> Iterator[str]:
    seen = set()
    for i, row in enumerate(records(path, key)):
        if key not in row:
            raise ValueError(f"record {i + 1} has no {key!r}")
        text = normalize(row[key])
        if not text.strip():
            continue
        if deduplicate:
            digest = hashlib.blake2b(text.encode(), digest_size=16).digest()
            if digest in seen:
                continue
            seen.add(digest)
        yield text


def documents(source: Iterable[str], tokenizer: Tokenizer) -> Iterator[list[int]]:
    for text in source:
        yield [*tokenizer.encode(text), tokenizer.eos_id]


def tokenize_file(source: Iterable[str], tokenizer: Tokenizer, output: str | Path) -> int:
    """Write little-endian unsigned 32-bit token ids. The reader validates the vocabulary."""
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_name(output.name + f".{os.getpid()}.part")
    total = 0
    try:
        with tmp.open("xb") as stream:
            for doc in documents(source, tokenizer):
                stream.write(np.asarray(doc, dtype="<u4").tobytes())
                total += len(doc)
            if total < 2:
                raise ValueError("need at least two tokens")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, output)
    finally:
        tmp.unlink(missing_ok=True)
    return total


def example(ids: list[int] | np.ndarray, context: int, pad: int, prompt: int = 0) -> Sample:
    if not 2 <= len(ids) <= context + 1:
        raise ValueError("example needs 2..context+1 tokens")
    x = torch.full((context,), pad, dtype=torch.long)
    y = torch.full_like(x, -100)
    valid = len(ids) - 1
    tokens = torch.tensor(ids, dtype=torch.long)
    x[:valid] = tokens[:-1]
    y[:valid] = tokens[1:]
    y[: max(0, prompt - 1)] = -100
    return x, y


def pack(docs: Iterable[list[int]], context: int, pad: int) -> Iterator[Sample]:
    """Train each next-token transition once. Keep the last token as the next input."""
    if context < 1:
        raise ValueError("context must be positive")
    buffer: list[int] = []
    for doc in docs:
        buffer.extend(doc)
        offset = 0
        while len(buffer) - offset > context:
            yield example(buffer[offset : offset + context + 1], context, pad)
            offset += context
        buffer = buffer[offset:]
    if len(buffer) > 1:
        yield example(buffer, context, pad)


def instructions(path: str, tokenizer: Tokenizer, context: int, pad: int) -> Iterator[Sample]:
    for row in records(path):
        prompt = tokenizer.encode(normalize(row.get("prompt")))
        response = tokenizer.encode(normalize(row.get("response")))
        if not prompt or not response:
            raise ValueError("SFT needs nonempty prompt and response")
        answer = [*response, tokenizer.eos_id][:context]
        prefix = prompt[-(context + 1 - len(answer)) :]
        yield example(prefix + answer, context, pad, len(prefix))
