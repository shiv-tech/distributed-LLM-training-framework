"""Stable input identities for replay checks. Sampled mode bounds reads per file."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from ..config import DataConfig
from .corpus import input_files

SAMPLE_BYTES = 65536


def file_hash(path: Path, policy: str) -> str:
    with path.open("rb") as stream:
        size = path.stat().st_size
        if policy == "full" or size <= 2 * SAMPLE_BYTES:
            return hashlib.file_digest(stream, "sha256").hexdigest()
        digest = hashlib.sha256(stream.read(SAMPLE_BYTES))
        stream.seek(-SAMPLE_BYTES, 2)
        digest.update(stream.read(SAMPLE_BYTES))
        return digest.hexdigest()


def source_identity(source: str, policy: str) -> dict[str, Any]:
    if not source:
        return {"kind": "synthetic"}
    if source.startswith("hf:"):
        return {"kind": "hub", "reference": source}
    if policy == "none":
        return {"kind": "unchecked"}
    path = Path(source)
    digest = hashlib.sha256()
    count = total = 0
    for item in input_files(path):
        size = item.stat().st_size
        leaf = (item.name, size, file_hash(item, policy))
        digest.update(json.dumps(leaf, ensure_ascii=True).encode() + b"\n")
        total += size
        count += 1
    return {"kind": policy, "files": count, "bytes": total, "sha256": digest.hexdigest()}


def input_identity(config: DataConfig) -> dict[str, Any]:
    """Fingerprint local sources and local tokenizer files. A Hub reference records its revision."""
    result = {"train": source_identity(config.path, config.fingerprint)}
    if config.validation:
        result["validation"] = source_identity(config.validation, config.fingerprint)
    if (
        config.path
        and config.tokenizer != "byte"
        and any(path and not path.endswith(".bin") for path in (config.path, config.validation))
    ):
        kind, sep, path = config.tokenizer.partition(":")
        if not sep or kind not in {"sp", "hf", "bpe"}:
            raise ValueError("expected byte, bpe:path, sp:path or hf:path")
        result["tokenizer"] = source_identity(path, "full")
    return result
