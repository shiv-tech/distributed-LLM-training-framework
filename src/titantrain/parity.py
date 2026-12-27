"""Offline verification of distributed full-model training against a dense run."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn

from .checkpoint import CheckpointError, Checkpoints
from .config import Config, ParallelConfig
from .model import DecoderStage
from .parallel.comm import Group
from .parallel.placement import Coordinate, coordinates
from .parallel.tensor import shard_axis
from .parallel.topology import Mesh


@dataclass
class _Errors:
    atol: float
    rtol: float
    tensors: int = 0
    elements: int = 0
    outside_tolerance: int = 0
    max_abs_error: float = 0.0
    worst: str | None = None
    squared: float = 0.0

    def add(self, actual: Tensor, expected: Tensor, label: str) -> None:
        if (
            actual.dtype != torch.float32
            or expected.dtype != torch.float32
            or actual.shape != expected.shape
        ):
            raise ValueError(f"unexpected shape or dtype for {label}")
        self.tensors += 1
        self.elements += expected.numel()
        # Limit temporary storage for large embedding tables. Compare in FP64
        # so subtracting two finite but distant FP32 numbers cannot overflow.
        block = 262144
        for a, b in zip(
            actual.reshape(-1).split(block), expected.reshape(-1).split(block), strict=True
        ):
            if not b.numel():
                continue
            ref = b.double()
            error = (a.double() - ref).abs_()
            largest = float(error.max())
            if not math.isfinite(largest):
                raise ValueError(f"non-finite value in {label}")
            if largest > self.max_abs_error:
                self.max_abs_error = largest
                self.worst = label
            self.outside_tolerance += int((error > self.atol + self.rtol * ref.abs()).sum())
            self.squared += float(error.square_().sum())

    def report(self) -> dict[str, Any]:
        return {
            "tensors": self.tensors,
            "elements": self.elements,
            "max_abs_error": self.max_abs_error,
            "worst": self.worst,
            "rmse": math.sqrt(self.squared / self.elements) if self.elements else None,
            "outside_tolerance": self.outside_tolerance,
        }


def _latest(store: Checkpoints) -> dict:
    tags = store._tags()
    if not tags:
        raise ValueError("no published checkpoint")
    # A failed newest generation must never be silently replaced by an older success.
    return store._manifest(tags[0])


def _schema(
    cfg: Config, physical: int
) -> tuple[dict[str, tuple[tuple[int, ...], int | None]], set[str]]:
    """Reconstruct the rank's expected names and axes independently of the checkpoint."""
    p = cfg.parallel
    group = Group(tuple(range(p.tp)))
    with torch.device("meta"):
        stages = nn.ModuleDict(
            {
                str(i): DecoderStage(
                    cfg.model, group, stage=i, stages=p.pp * p.chunks, sequence=p.sequence
                )
                for i in range(physical, p.pp * p.chunks, p.pp)
            }
        )
    weights = {
        name: (tuple(param.shape), shard_axis(param))
        for name, param in stages.named_parameters(remove_duplicate=False)
    }
    return weights, set(dict(stages.named_parameters()))


def _check_schema(state: dict, cfg: Config, physical: int) -> None:
    if cfg.train.mode in {"lora", "qlora"}:
        raise ValueError("checkpoint parity currently requires full-model training")
    weights, slots = _schema(cfg, physical)
    if state["model"].keys() != weights.keys() or state["optimizer"]["states"].keys() != slots:
        raise ValueError("checkpoint parameter or optimizer keys disagree with the decoder")
    if any(
        state["shapes"][name] != shape or state["axes"][name] != axis
        for name, (shape, axis) in weights.items()
    ):
        raise ValueError("checkpoint partition metadata disagrees with the decoder")
    for name, (shape, _) in weights.items():
        expected = (
            (math.ceil(math.prod(shape) / cfg.parallel.dp),) if cfg.parallel.zero == 3 else shape
        )
        value = state["model"][name]
        if not isinstance(value, Tensor) or value.dtype != torch.float32 or value.shape != expected:
            raise ValueError(f"invalid physical weight for {name}")
    opt = state["optimizer"]
    if opt["zero"] != cfg.parallel.zero or opt["kind"] != cfg.train.optimizer:
        raise ValueError("optimizer configuration mismatch")
    if opt["steps"] != state["scheduler"]["updates"] or opt["steps"] < 1:
        raise ValueError("need a consistent checkpoint with at least one update")
    fields = set() if opt["kind"] == "sgd" else {"m", "v"}
    if any(entry.keys() != fields for entry in opt["states"].values()):
        raise ValueError("missing or unexpected optimizer moments")
    for name, entry in opt["states"].items():
        for tensor in entry.values():
            if not isinstance(tensor, Tensor) or tensor.dtype != torch.float32 or tensor.ndim != 1:
                raise ValueError(f"invalid optimizer moment for {name}")
            if not cfg.parallel.zero and tensor.numel() != state["model"][name].numel():
                raise ValueError(f"invalid optimizer moment length for {name}")


def _workload(cfg: Config, state: dict) -> dict:
    train = asdict(cfg.train)
    for key in (
        "device",
        "cuda_graph",
        "kernel",
        "micro_batch",
        "accumulation",
        "global_batch",
        "recompute",
        "offload_activations",
    ):
        train.pop(key)
    data = asdict(cfg.data)
    for key in ("workers", "prefetch"):
        data.pop(key)
    return {
        "model": cfg.model,
        "batch": cfg.batch_size,
        "data": data,
        "train": train,
        "inputs": state["inputs"],
        "scheduler": state["scheduler"],
        "scaler": state["scaler"],
        "progress": {
            key: state["progress"][key]
            for key in ("step", "tokens", "cursor", "overflows", "stale")
        },
    }


def _slice(
    value: Tensor, axis: int | None, p: ParallelConfig, coord: Coordinate, *, moment: bool
) -> Tensor:
    # Use explicit indexing here rather than the training partition functions.
    local = value
    if axis is not None:
        if value.size(axis) % p.tp:
            raise ValueError("invalid TP dimension in reference")
        width = value.size(axis) // p.tp
        local = value.narrow(axis, coord.t * width, width)
    if p.zero == 3 or (moment and p.zero):
        width = math.ceil(local.numel() / p.dp)
        start = coord.d * width
        part = local.reshape(-1)[start : start + width]
        if p.zero == 3 and part.numel() < width:
            padded = value.new_zeros(width)
            padded[: part.numel()].copy_(part)
            return padded
        return part
    return local.reshape(-1) if moment else local


def _compare_rank(
    ref: dict,
    actual: dict,
    cfg: Config,
    rank: int,
    coord: Coordinate,
    weights: _Errors,
    moments: _Errors,
) -> None:
    _check_schema(actual, cfg, coord.p)
    baseline = ref["optimizer"]["states"]
    for key, tensor in actual["model"].items():
        name = "0." + key.partition(".")[2]
        full = ref["model"][name]
        axis = actual["axes"][key]
        shard = _slice(full, axis, cfg.parallel, coord, moment=False)
        weights.add(tensor, shard, f"rank {rank} {key}")
        if cfg.model.tie_embeddings and name == "0.output.head.weight":
            name = "0.embedding.tokens.weight"
        # Tied endpoints on separate pipeline stages have independent optimizer slots.
        for field, data in actual["optimizer"]["states"].get(key, {}).items():
            source = baseline[name][field].reshape(full.shape)
            piece = _slice(source, axis, cfg.parallel, coord, moment=True)
            moments.add(data, piece, f"rank {rank} {key} {field}")


@torch.no_grad()
def compare_checkpoints(
    reference: Path, candidate: Path, *, atol: float = 2e-5, rtol: float = 2e-4
) -> dict[str, Any]:
    """Compare every physical tensor and moment in the newest two local snapshots.

    Requires a single-rank, unsharded reference. The process needs enough CPU RAM
    for that reference plus one candidate rank and transient tensor slices.
    """
    if any(not math.isfinite(v) or v < 0 for v in (atol, rtol)):
        raise ValueError("tolerances must be finite and non-negative")
    if not reference.is_dir() or not candidate.is_dir():
        raise ValueError("provide two existing checkpoint directories")
    if reference.samefile(candidate):
        raise ValueError("provide distinct checkpoint directories")
    weights, moments = _Errors(atol, rtol), _Errors(atol, rtol)
    try:
        with Checkpoints(reference, Mesh()) as dense, Checkpoints(candidate, Mesh()) as distributed:
            first, second = _latest(dense), _latest(distributed)
            base = ParallelConfig(**first["parallel"])
            p = ParallelConfig(**second["parallel"])
            if base.world_size != 1 or base.zero:
                raise ValueError("reference requires one worker and ZeRO stage 0")
            ref = dense._part(first, 0)
            cfg = Config.from_dict(ref["config"])
            if cfg.parallel != base:
                raise ValueError("reference manifest and execution topology disagree")
            _check_schema(ref, cfg, 0)
            expected = _workload(cfg, ref)
            for rank, coord in enumerate(coordinates(p)):
                actual = distributed._part(second, rank)
                local = Config.from_dict(actual["config"])
                if local.parallel.shared_settings() != p.shared_settings():
                    raise ValueError(f"rank {rank} manifest and execution topology disagree")
                workload = _workload(local, actual)
                for key, value in expected.items():
                    if value != workload[key]:
                        raise ValueError(f"rank {rank} does not match the reference for {key}")
                _compare_rank(ref, actual, local, rank, coord, weights, moments)
                del actual
    except (CheckpointError, KeyError, TypeError, OSError) as exc:
        raise ValueError(f"cannot compare checkpoint contents: {exc}") from exc
    return {
        "type": "checkpoint_parity",
        "matched": weights.outside_tolerance == moments.outside_tolerance == 0,
        "reference": first["tag"],
        "candidate": second["tag"],
        "parameters": cfg.model.parameters(),
        "batch": cfg.batch_size,
        "step": ref["progress"]["step"],
        "updates": ref["optimizer"]["steps"],
        "tokens": ref["progress"]["tokens"],
        "cursor": ref["progress"]["cursor"],
        "world_size": p.world_size,
        "dp": p.dp,
        "tp": p.tp,
        "pp": p.pp,
        "sequence": p.sequence,
        "zero": p.zero,
        "atol": atol,
        "rtol": rtol,
        "weights": weights.report(),
        "moments": moments.report(),
    }
