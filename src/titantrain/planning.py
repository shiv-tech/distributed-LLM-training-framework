"""Analytic estimates, separate from measured peaks and benchmark timings."""

from __future__ import annotations

import math
import os
import re
from dataclasses import asdict, dataclass, replace

from .config import Config
from .model import layer_range
from .parallel.pipeline import plan


@dataclass(frozen=True)
class Estimate:
    stage: int
    parameters: int
    gradients: int
    optimizer: int
    activations: int
    communication: int
    workspace: int
    host_states: int
    logical_payload_per_step: int
    blas_workspace: int = 0

    @property
    def total(self) -> int:
        return (
            self.parameters
            + self.gradients
            + self.optimizer
            + self.activations
            + self.communication
            + self.workspace
            + self.blas_workspace
        )

    def report(self, measured: int | None = None) -> dict:
        out = {**asdict(self), "estimated_peak": self.total, "unit": "bytes"}
        if measured is not None:
            out.update(
                measured_peak=measured,
                error_bytes=self.total - measured,
                error_fraction=(self.total - measured) / measured if measured else None,
            )
        return out


def blas_workspace(cfg: Config) -> int:
    """Budget persistent CUDA GEMM scratch separately from live operator temporaries.

    Plan for a forward and a backward handle/stream pair per process. Actual pool
    size depends on hardware, backend and stream use. A measured override is the
    total budget per process, in KiB, and never changes the allocator itself.
    """
    if cfg.train.device == "cpu":
        return 0
    if cfg.run.blas_workspace_kib >= 0:
        return cfg.run.blas_workspace_kib * 1024
    default = ":4096:8" if cfg.train.deterministic else ":4096:2:16:8"
    spec = os.getenv("CUBLAS_WORKSPACE_CONFIG", default)
    if not re.fullmatch(r"(?::[0-9]+:[0-9]+)+", spec):
        spec = default
    kib = sum(int(size) * int(count) for size, count in re.findall(r":([0-9]+):([0-9]+)", spec))
    return 2 * kib * 1024


def _counts(cfg: Config, rank: int) -> tuple[int, int, int]:
    p, m = cfg.parallel, cfg.model
    q = m.dim // p.tp
    kv = m.kv_heads * m.head_dim // p.tp if m.kv_heads >= p.tp else m.kv_heads * m.head_dim
    hidden = m.hidden // p.tp
    norm = m.dim * (1 + int(m.norm == "layer"))
    bias = int(m.bias)
    attn = (q + 2 * kv) * (m.dim + bias) + (q + bias) * m.dim
    ff = (1 + int(m.activation == "swiglu")) * hidden * (m.dim + bias) + (hidden + bias) * m.dim
    block = attn + ff + 2 * norm
    layers = sum(
        len(layer_range(m.layers, p.pp * p.chunks, i)) for i in range(rank, p.pp * p.chunks, p.pp)
    )
    total = layers * block
    largest = block
    table = (m.vocab_size // p.tp) * m.dim
    if rank == 0:
        embedding = table + int(m.position == "learned") * m.context * m.dim
        total += embedding
        largest = max(largest, embedding)
    if rank == p.pp - 1:
        total += norm + (0 if p.pp == 1 and m.tie_embeddings else table)
        largest = max(largest, norm + table)
    return total, layers, largest


def _adapters(cfg: Config, layers: int) -> tuple[int, int, int]:
    """Return adapter scalars, replaced base scalars and packed buffer bytes."""
    from .quantization import storage_bytes

    m, p, t = cfg.model, cfg.parallel, cfg.train
    query = m.dim // p.tp
    kv = m.kv_heads * m.head_dim // (p.tp if m.kv_heads >= p.tp else 1)
    up = m.hidden // p.tp
    inputs = [query, up]
    if m.activation == "swiglu":
        inputs.append(up)
    columns = inputs + ([kv, kv] if m.kv_heads >= p.tp else [])
    extra = layers * t.lora_rank * sum(m.dim + width for width in columns)
    if t.mode == "lora":
        return extra, 0, 0
    projections = [width * m.dim for width in (*inputs, kv, kv, query, up)]
    return extra, layers * sum(projections), layers * sum(map(storage_bytes, projections))


def estimate_stages(cfg: Config, micro_batch: int | None = None) -> tuple[Estimate, ...]:
    """Estimate each physical stage in pipeline order, including FP32 AMP masters."""
    m, p, t = cfg.model, cfg.parallel, cfg.train
    local = math.ceil(cfg.batch_size / p.dp)
    mb = min(local, t.micro_batch if micro_batch is None else micro_batch)
    if mb <= 0:
        raise ValueError("positive microbatch required")
    batches = math.ceil(local / mb)
    schedule = plan(p.pp, batches, p.schedule, p.chunks)
    width = 4 if t.precision == "fp32" else 2
    residual = mb * m.context * m.dim * 4 // (p.tp if p.sequence else 1)
    library = blas_workspace(cfg)
    estimates = []
    for rank in range(p.pp):
        count, layers, unit = _counts(cfg, rank)
        trainable, packed = count, 0
        if t.mode in {"lora", "qlora"}:
            trainable, replaced, packed = _adapters(cfg, layers)
            count += trainable - replaced
            unit += trainable // layers
        weights = math.ceil(count / (p.dp if p.zero == 3 else 1)) * 4
        # Stage 2 still has a full gradient peak before its packed reduction.
        grad = math.ceil(trainable / (p.dp if p.zero == 3 else 1)) * 4
        states = 0 if t.optimizer == "sgd" else 8 * math.ceil(trainable / (p.dp if p.zero else 1))
        host = 0
        if p.host_optimizer:
            host += states
            states = 0
        if p.parameter_cpu:
            host += weights + grad
            weights = grad = 0
        weights += packed
        checkpointed = (
            layers if p.zero == 3 else (math.ceil(layers / t.recompute) if t.recompute else 0)
        )
        projected = (m.hidden * 3 + m.dim * 5) * mb * m.context * width // p.tp
        per_mb = layers * residual + (layers - checkpointed) * (projected + residual * 3)
        live = schedule.peak_buffers(rank)
        activations = math.ceil(per_mb * live / p.chunks)
        if t.offload_activations:
            host += activations
            activations = live * residual
        exchanged = count if p.zero == 3 else trainable
        bucket = min(exchanged * 4, int(p.bucket_mb * 1024**2))
        comm = 0
        if p.dp > 1:
            comm = exchanged * 4 if p.zero < 2 else 2 * max(bucket, unit * 4)
        if p.tp > 1:
            comm += 2 * mb * m.context * m.dim * 4
        if p.pp > 1:
            comm += residual * 2
        logits = mb * m.context * m.vocab_size // p.tp * 4 if rank == p.pp - 1 else 0
        workspace = max(projected, logits * 3, unit * 4)
        if p.zero == 3:
            workspace += unit * 4 * (3 + int(p.prefetch))
        dp_bytes = int(exchanged * 4 * (p.dp - 1) / p.dp * (3 * batches if p.zero == 3 else 2))
        tp_bytes = int(8 * layers * mb * m.context * m.dim * width * (p.tp - 1) / p.tp * batches)
        pp_bytes = 2 * residual * batches * p.chunks if p.pp > 1 else 0
        estimates.append(
            Estimate(
                rank,
                weights,
                grad,
                states,
                activations,
                comm,
                workspace,
                host,
                dp_bytes + tp_bytes + pp_bytes,
                library,
            )
        )
    return tuple(estimates)


def estimate(cfg: Config, micro_batch: int | None = None) -> Estimate:
    """Select the stage with the largest estimated peak for capacity planning."""
    return max(estimate_stages(cfg, micro_batch), key=lambda e: e.total)


def max_microbatch(cfg: Config, available: int, safety: float = 0.8) -> int:
    if available <= 0 or not 0 < safety <= 1:
        raise ValueError("invalid memory budget")
    # Pipeline live sets change at integer boundaries. Check candidates independently.
    upper = math.ceil(cfg.batch_size / cfg.parallel.dp)
    for mb in range(upper, 0, -1):
        if estimate(cfg, mb).total <= available * safety:
            return mb
    return 0


def recommend(cfg: Config, world: int, vram: int, local_gpus: int, limit: int = 5) -> list[dict]:
    """Enumerate feasible factorizations. Prefer intra-host TP, low transfer volume and fewer bubbles."""
    if min(world, vram, local_gpus, limit) <= 0 or world % local_gpus:
        raise ValueError("world must be divisible by a positive local GPU count")
    choices: list[dict] = []
    for tp in range(1, world + 1):
        if world % tp or (tp <= local_gpus and local_gpus % tp):
            continue
        for pp in range(1, min(world // tp, cfg.model.layers) + 1):
            if world % (pp * tp):
                continue
            dp = world // (pp * tp)
            for zero in (0, 1, 2, 3) if dp > 1 else (0,):
                try:
                    par = replace(
                        cfg.parallel,
                        tp=tp,
                        pp=pp,
                        dp=dp,
                        zero=zero,
                        sequence=tp > 1 and cfg.model.context % tp == 0,
                        placement="dpt",
                        chunks=1,
                        schedule="1f1b",
                        parameter_cpu=False,
                    )
                    candidate = replace(
                        cfg, parallel=par, train=replace(cfg.train, global_batch=cfg.batch_size)
                    )
                except ValueError:
                    continue
                memory = estimate(candidate)
                if memory.total > vram * 0.8:
                    continue
                batches = math.ceil(cfg.batch_size / (dp * cfg.train.micro_batch))
                idle = plan(pp, batches).bubble
                # Dimensionless ranking, not predicted time or throughput.
                score = (
                    memory.logical_payload_per_step / vram
                    + idle
                    + 0.05 * zero
                    + 2 * int(tp > local_gpus)
                    + max(0, dp - cfg.batch_size)
                )
                choices.append(
                    {
                        "parallel": asdict(par),
                        "estimated_peak": memory.total,
                        "score": score,
                        "simulated_idle_fraction": idle,
                    }
                )
    return sorted(choices, key=lambda c: c["score"])[:limit]
