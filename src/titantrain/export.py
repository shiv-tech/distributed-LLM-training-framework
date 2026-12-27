"""Offline consolidation of CPU checkpoint shards into a portable, optionally merged decoder."""

from __future__ import annotations

import logging
from dataclasses import asdict
from pathlib import Path

import torch
from torch import Tensor

from .adapters import merge_lora
from .checkpoint import CheckpointError, Checkpoints, _durable
from .config import Config, ParallelConfig
from .model import Transformer
from .parallel.topology import Coordinate, Mesh, coordinates
from .quantization import FIELDS, unpack


def _consolidate(store: Checkpoints, manifest: dict) -> dict:
    p = ParallelConfig(**manifest["parallel"])
    table = coordinates(p)
    result: dict[str, Tensor] = {}
    cfg = None
    for stage in range(p.pp):
        group: dict[str, list[Tensor]] = {}
        axes = {}
        for tensor in range(p.tp):
            slices: dict[str, list[Tensor]] = {}
            for owner in range(p.dp if p.zero == 3 else 1):
                rank = table.index(Coordinate(owner, tensor, stage))
                state = store._part(manifest, rank)
                cfg = Config.from_dict(state["config"])
                axes = state["axes"]
                shapes = state["shapes"]
                for prefix, (form, axis) in state.get("packed", {}).items():
                    # Quantized buffers are TP local but replicated along DP at every stage.
                    buffers = [state["model"].pop(f"{prefix}.{k}") for k in FIELDS]
                    key = f"{prefix}.weight"
                    axes[key] = axis
                    if owner == 0:
                        group.setdefault(key, []).append(unpack(form, *buffers))
                for key, value in state["model"].items():
                    slices.setdefault(key, []).append(value)
                del state
            for key, parts in slices.items():
                shape = torch.Size(shapes[key])
                value = torch.cat(parts)[: shape.numel()].view(shape) if p.zero == 3 else parts[0]
                group.setdefault(key, []).append(value)
        for key, shards in group.items():
            axis = axes[key]
            if axis is None and any(not torch.equal(shards[0], v) for v in shards[1:]):
                raise CheckpointError(f"replicated TP parameters diverged for {key}")
            name = key.partition(".")[2]
            if name in result:
                raise CheckpointError(f"duplicate logical weight {name}")
            result[name] = shards[0] if axis is None else torch.cat(shards, dim=axis)
    if cfg is None:
        raise CheckpointError("empty checkpoint")
    if cfg.train.mode in {"lora", "qlora"}:
        result = merge_lora(result, cfg.train.lora_alpha)
    if cfg.model.tie_embeddings:
        if not torch.equal(result["embedding.tokens.weight"], result["output.head.weight"]):
            raise CheckpointError("tied copies disagree")
        result["output.head.weight"] = result["embedding.tokens.weight"]
    with torch.device("meta"):
        schema = Transformer(cfg.model).state_dict()
    if set(schema) != set(result) or any(
        value.shape != schema[k].shape for k, value in result.items()
    ):
        raise CheckpointError("consolidated weights do not match decoder schema")
    return {"config": asdict(cfg.model), "weights": result}


def export(directory: str | Path, output: str | Path, *, s3: str = "") -> str:
    """Read one physical PP stage at a time. A full CPU model must fit at the destination."""
    with Checkpoints(directory, Mesh(), s3=s3) as store:
        for tag in store._tags():
            try:
                payload = _consolidate(store, store._manifest(tag))
            except (CheckpointError, ValueError, KeyError, OSError) as exc:
                logging.warning("skipping %s: %s", tag, exc)
                continue
            _durable(Path(output), lambda f, payload=payload: torch.save(payload, f))
            return tag
    raise CheckpointError("could not find a complete checkpoint to export")
