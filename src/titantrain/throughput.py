"""Full training-step benchmark with a fixed measurement window across all workers."""

from __future__ import annotations

import hashlib
import json
import math
import statistics
import time
from dataclasses import asdict, replace
from typing import Any

import torch

from .config import Config
from .data.identity import source_identity
from .data.loader import BatchSource
from .parallel.topology import Mesh, coordinates
from .planning import estimate_stages
from .provenance import provenance
from .runtime import hardware
from .trainer import Trainer


def _workload(cfg: Config, inputs: dict, warmup: int, repeats: int) -> str | None:
    """Fingerprint semantic training settings independently of placement and microbatching."""
    if any(inputs.get(key, {}).get("kind") == "unchecked" for key in ("train", "tokenizer")):
        return None
    model = asdict(cfg.model)
    train = asdict(cfg.train)
    data = asdict(cfg.data)
    for name in (
        "device",
        "cuda_graph",
        "micro_batch",
        "accumulation",
        "global_batch",
        "weights",
        "recompute",
        "offload_activations",
        "evaluate_every",
        "eval_batches",
        "patience",
    ):
        train.pop(name)
    for name in ("workers", "prefetch", "path", "validation", "tokenizer"):
        data.pop(name)
    workload = {
        "model": model,
        "train": train,
        "data": data,
        "batch_size": cfg.batch_size,
        "inputs": {name: value for name, value in inputs.items() if name != "validation"},
        "tokenizer": cfg.data.tokenizer.split(":")[0],
        "warmup": warmup,
        "repeats": repeats,
        "base": source_identity(cfg.train.weights, "sampled") if cfg.train.weights else None,
    }
    return hashlib.sha256(json.dumps(workload, sort_keys=True).encode()).hexdigest()


def _ranks(cfg: Config, mesh: Mesh, rows: list[dict], elapsed: float) -> list[dict]:
    """Collect fixed-size numeric summaries only after the timed region."""
    values = [
        elapsed,
        sum(row["input_seconds"] for row in rows),
        max(row.get("peak_allocated", 0) for row in rows),
        max(row.get("peak_reserved", 0) for row in rows),
        sum(row["payload_bytes"] for row in rows),
        max(row["pp_peak_buffers"] for row in rows),
        sum(row["pp_wait_seconds"] for row in rows),
        sum(row["pp_elapsed_seconds"] for row in rows),
        sum(row.get("pp_stream_wait_seconds", 0.0) for row in rows),
        sum(row.get("pp_stream_seconds", 0.0) for row in rows),
    ]
    matrix = mesh.world.all_gather(torch.tensor([values], dtype=torch.float64, device=mesh.device))
    plans = estimate_stages(cfg)
    result = []
    for rank, (coord, fields) in enumerate(
        zip(coordinates(cfg.parallel), matrix.tolist(), strict=True)
    ):
        wall, load, peak, reserved, payload, live, wait, total, device_wait, device_total = fields
        estimate = plans[coord.p].total
        result.append(
            {
                "rank": rank,
                "dp": coord.d,
                "tp": coord.t,
                "pp": coord.p,
                "wall_seconds": wall,
                "input_seconds": load,
                "payload_bytes": int(payload),
                "pp_peak_buffers": int(live),
                "pp_wait_fraction": wait / total if total else 0.0,
                "pp_stream_wait_fraction": device_wait / device_total if device_total else None,
                "estimated_peak": estimate,
                "blas_workspace": plans[coord.p].blas_workspace,
                "peak_allocated": int(peak) or None,
                "peak_reserved": int(reserved) or None,
                "memory_error_bytes": estimate - int(peak) if peak else None,
                "memory_error_fraction": (estimate - peak) / peak if peak else None,
            }
        )
    return result


def training(cfg: Config, mesh: Mesh, warmup: int, repeats: int) -> dict[str, Any]:
    """Run real updates from initialization. No output, resume, evaluation or checkpoint I/O."""
    mesh.agree("measurement window", {"warmup": warmup, "repeats": repeats})
    if warmup < 0 or repeats < 1:
        raise ValueError("nonnegative warmup and positive repeats required")
    cfg = replace(
        cfg,
        parallel=mesh.config,
        run=replace(cfg.run, resume=False),
        train=replace(
            cfg.train,
            evaluate_every=0,
            patience=0,
            steps=max(cfg.train.steps, warmup + repeats),
        ),
    )
    runner = Trainer(cfg, mesh)
    try:
        source = BatchSource(cfg, mesh)
        for _ in range(warmup):
            runner.step(source.next())
        warmup_overflows = runner.progress.overflows
        mesh.barrier()
        if mesh.device.type == "cuda":
            torch.cuda.synchronize(mesh.device)
        rows = []
        start = time.perf_counter()
        for _ in range(repeats):
            before = time.perf_counter()
            batch = source.next()
            wait = time.perf_counter() - before
            rows.append(runner.step(batch) | {"input_seconds": wait})
        elapsed = time.perf_counter() - start
        ranks = _ranks(cfg, mesh, rows, elapsed)
        if mesh.rank != 0:
            return {}
        workload = _workload(cfg, runner.inputs, warmup, repeats)
    finally:
        runner.close()
    tokens = sum(row["valid_tokens"] for row in rows)
    wall = max(rank["wall_seconds"] for rank in ranks)
    durations = sorted(row["step_seconds"] for row in rows)
    replays = sum(row["graph_replays"] for row in rows)
    eager = sum(row["eager_microbatches"] for row in rows)
    return {
        "type": "measured",
        "suite": "training",
        "execution": "mixed" if replays and eager else "cuda_graph" if replays else "eager",
        "graph_replays": replays,
        "eager_microbatches": eager,
        **provenance(),
        "hardware": hardware(mesh.device).to_dict(),
        "device": mesh.device.type,
        "workload_sha256": workload,
        "parameters": cfg.model.parameters(),
        "global_batch": cfg.batch_size,
        "micro_batch": cfg.train.micro_batch,
        "precision": cfg.train.precision,
        "seed": cfg.train.seed,
        "world_size": mesh.world.size,
        "dp": mesh.dp.size,
        "tp": mesh.tp.size,
        "pp": mesh.pp.size,
        "sequence": mesh.config.sequence,
        "zero": mesh.config.zero,
        "schedule": mesh.config.schedule,
        "warmup": warmup,
        "repeats": repeats,
        "warmup_overflows": warmup_overflows,
        "overflows": sum(int(row["skipped"]) for row in rows),
        "valid_tokens": tokens,
        "wall_seconds": wall,
        "tokens_per_second": tokens / wall,
        "step_tokens_per_second": tokens / sum(durations),
        "median_step_ms": 1000 * statistics.median(durations),
        "p95_step_ms": 1000 * durations[math.ceil(0.95 * repeats) - 1],
        "ranks": ranks,
        "samples": [
            {
                "step": row["step"],
                "updates": row["updates"],
                "valid_tokens": row["valid_tokens"],
                "loss": row["loss"] if math.isfinite(row["loss"]) else None,
                "step_seconds": row["step_seconds"],
                "skipped": row["skipped"],
            }
            for row in rows
        ],
    }
