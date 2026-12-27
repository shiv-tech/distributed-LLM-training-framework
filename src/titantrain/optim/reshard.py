"""Elastic DP recovery without constructing any unpartitioned parameter or moment."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import torch
from torch import Tensor

from ..config import ParallelConfig
from ..parallel.topology import Mesh


def _copy_overlap(
    src: Tensor,
    dst: Tensor | None,
    elements: int,
    owner: int,
    old: ParallelConfig,
    mesh: Mesh,
) -> Tensor:
    """Copy the intersection of two parameter-local intervals. Ignore all source padding."""
    source_width = (elements + old.dp - 1) // old.dp
    target_width = (elements + mesh.dp.size - 1) // mesh.dp.size
    source_start, target_start = source_width * owner, target_width * mesh.dp.index
    source_size = max(0, min(elements - source_start, source_width))
    target_size = max(0, min(elements - target_start, target_width))
    if src.numel() != (source_width if old.zero == 3 else source_size):
        raise ValueError("invalid source shard length")
    if dst is None:
        dst = src.new_zeros(target_width if old.zero == 3 else target_size)
    elif dst.dtype != src.dtype:
        raise ValueError("inconsistent shard dtype")
    start = max(source_start, target_start)
    end = min(source_start + source_size, target_start + target_size)
    if end > start:
        dst.narrow(0, start - target_start, end - start).copy_(
            src.reshape(-1).narrow(0, start - source_start, end - start)
        )
    return dst


def _destination(first: dict, old: ParallelConfig) -> dict:
    """Retain replicated fields, including packed QLoRA buffers, from the first owner."""
    result = first.copy()
    if old.zero == 3:
        result["model"] = {k: v for k, v in first["model"].items() if k not in first["shapes"]}
    if old.zero:
        result["optimizer"] = first["optimizer"].copy()
        result["optimizer"]["states"] = {k: {} for k in first["optimizer"]["states"]}
    return result


def _ingest(state: dict, part: dict, owner: int, old: ParallelConfig, mesh: Mesh) -> None:
    if not old.zero:
        return
    shapes = state["shapes"]
    if part["shapes"] != shapes:
        raise ValueError("inconsistent logical parameter shapes")
    if old.zero == 3:
        # Tied state_dict entries are distinct views of the same serialized storage.
        aliases: dict[tuple, Tensor] = {}
        destinations: set[int] = set()
        model = state["model"]
        for name, shape in shapes.items():
            src = part["model"][name]
            logical = torch.Size(shape).numel()
            view = src.data_ptr(), src.dtype, src.shape, src.stride(), logical
            if view not in aliases:
                if owner and id(model[name]) in destinations:
                    raise ValueError("inconsistent parameter aliases")
                aliases[view] = _copy_overlap(src, model.get(name), logical, owner, old, mesh)
                destinations.add(id(aliases[view]))
            elif owner and aliases[view] is not model[name]:
                raise ValueError("inconsistent parameter aliases")
            model[name] = aliases[view]
    states = state["optimizer"]["states"]
    source = part["optimizer"]["states"]
    if source.keys() != states.keys():
        raise ValueError("inconsistent optimizer parameters")
    for name, values in source.items():
        out = states[name]
        if owner and out.keys() != values.keys():
            raise ValueError("inconsistent optimizer slots")
        n = torch.Size(shapes[name]).numel()
        for key, tensor in values.items():
            out[key] = _copy_overlap(tensor, out.get(key), n, owner, old, mesh)


def reshard(parts: Iterable[dict], mesh: Mesh, old: ParallelConfig) -> dict[str, Any]:
    """Read all prior owners in DP order, retaining at most one source and the destination."""
    state = None
    count = 0
    for part in parts:
        if count >= old.dp:
            raise ValueError("extra checkpoint owner")
        if state is None:
            state = _destination(part, old)
        _ingest(state, part, count, old, mesh)
        count += 1
        # Release this owner's model and optimizer before asking the iterator for the next.
        del part
    if state is None or count != old.dp:
        raise ValueError("missing checkpoint owner")
    return state
