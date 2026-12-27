"""Measurement harnesses. Timings cover work performed here, never simulated schedules."""

from __future__ import annotations

import math
import os
import statistics
import time
from collections.abc import Callable
from dataclasses import replace
from typing import Any

import torch
from torch import Tensor

from .config import Config
from .data.loader import BatchSource
from .kernels.api import run
from .kernels.reference import OPS
from .model import rotary_tables
from .parallel.comm import hierarchical_all_reduce, ring_all_reduce, tree_all_reduce
from .parallel.topology import Mesh
from .provenance import provenance
from .runtime import CudaReplay, hardware
from .trainer import Trainer


def case(
    name: str, device: torch.device, dtype: torch.dtype, rows: int = 37, width: int = 58
) -> tuple[tuple[Tensor, ...], dict]:
    """Deterministic fixtures shared by benchmarks, numerical tests and profiler scripts."""
    if min(rows, width) < 1:
        raise ValueError("positive benchmark dimensions required")
    generator = torch.Generator(device=device).manual_seed(7331)

    def rand(*shape):
        return torch.randn(shape, device=device, dtype=dtype, generator=generator)

    x = rand(rows, width)
    if name in {"add", "mul", "swiglu"}:
        return (x, rand(rows, width)), {}
    if name == "matmul":
        return (x, rand(width, rows + 3)), {}
    if name == "bmm":
        return (rand(3, rows, width), rand(3, width, rows + 3)), {}
    if name == "layer_norm":
        return (x, rand(width), rand(width)), {}
    if name in {"bias_gelu", "rms_norm"}:
        return (x, rand(width)), {}
    if name == "residual_rms":
        return (x, rand(rows, width), rand(width)), {}
    if name == "embedding":
        return (x, torch.randint(rows, (3, 7), generator=generator, device=device)), {}
    if name == "cross_entropy":
        labels = torch.randint(width, (rows,), generator=generator, device=device)
        labels[::7] = -100
        return (x, labels), {}
    if name == "dropout":
        return (x, rand(rows, width) > 0), {"p": 0.5}
    if name == "causal_mask":
        return (x,), {"window": min(11, rows)}
    if name == "rope":
        dim = width + width % 2
        cos, sin = rotary_tables(rows, dim, 10000.0)
        return (rand(2, 3, rows, dim), cos.to(device), sin.to(device)), {}
    if name in {"attention", "mha", "gqa", "tiled_attention"}:
        q, k = {"attention": (1, 1), "mha": (3, 3), "gqa": (4, 2), "tiled_attention": (4, 1)}[name]
        return (rand(2, q, rows, width), rand(2, k, rows, width), rand(2, k, rows, width)), {
            "window": min(13, rows) if name == "tiled_attention" else 0,
            "causal": name != "attention",
        }
    if name not in OPS:
        raise ValueError(f"unknown operation {name}")
    return (x,), {}


def measure(fn: Callable, device: torch.device, warmup: int, repeats: int) -> dict[str, float]:
    if warmup < 0 or repeats < 1:
        raise ValueError("nonnegative warmup and positive repeats required")
    for _ in range(warmup):
        fn()
    samples = []
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    for _ in range(repeats):
        start = time.perf_counter_ns()
        fn()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        samples.append((time.perf_counter_ns() - start) * 1e-6)
    return {
        "median_ms": statistics.median(samples),
        "min_ms": min(samples),
        "p95_ms": sorted(samples)[math.ceil(0.95 * len(samples)) - 1],
    }


def tolerances(dtype: torch.dtype, name: str) -> tuple[float, float]:
    # Reassociation in a dot product/reduction is a different error regime from pointwise work.
    if dtype == torch.float16:
        return (0.008, 0.008) if name not in ("matmul", "bmm", "sum") else (0.02, 0.02)
    if dtype == torch.bfloat16:
        return (0.06, 0.06) if name not in ("matmul", "bmm", "sum") else (0.15, 0.08)
    return (2e-4, 2e-4) if name in ("matmul", "bmm", "sum") else (3e-5, 3e-5)


def kernels(
    device: torch.device,
    backend: str,
    dtype: torch.dtype,
    names: list[str],
    rows: int,
    width: int,
    warmup: int,
    repeats: int,
    backward: bool = False,
    graph: bool = False,
) -> dict[str, Any]:
    if graph and (device.type != "cuda" or backward or backend in {"cutlass", "cublaslt"}):
        raise ValueError("CUDA Graph comparisons require forward GPU operators")
    if backend in {"cutlass", "cublaslt"}:
        if backward or dtype != torch.float32 or names != ["matmul"]:
            raise ValueError("library baselines require forward-only FP32 matmul")
        if device.type != "cuda":
            raise ValueError("library baselines require a CUDA device")
    report = []
    for name in names:
        inputs, kwargs = case(name, device, dtype, rows, width)
        floats = tuple(x.requires_grad_(backward) for x in inputs if x.is_floating_point())

        def sample(impl, op=name, args=inputs, opts=kwargs, variables=floats):
            if impl in {"cutlass", "cublaslt"}:
                from .kernels.native import library_mm

                return (library_mm(*args, library=impl),)
            y = run(op, *args, backend=impl, **opts)
            if backward:
                return torch.autograd.grad(y, variables, torch.ones_like(y))
            return (y,)

        expected = sample("torch")
        for impl in dict.fromkeys(("torch", backend)):
            actual = sample(impl)
            atol, rtol = tolerances(dtype, name)
            for a, b in zip(actual, expected, strict=True):
                torch.testing.assert_close(a, b, atol=atol, rtol=rtol)
            error = max(
                float(torch.nan_to_num((a.float() - b.float()).abs(), nan=0.0).max())
                for a, b in zip(actual, expected, strict=True)
            )
            timing = measure(lambda impl=impl, sample=sample: sample(impl), device, warmup, repeats)
            report.append(
                {
                    "operation": name,
                    "backend": impl,
                    "execution": "eager",
                    "max_abs_error": error,
                    "shapes": [list(x.shape) for x in inputs],
                    **timing,
                }
            )
            if graph:

                def forward(*args, op=name, engine=impl, options=kwargs):
                    return run(op, *args, backend=engine, **options)

                replay = CudaReplay(forward, *inputs)
                answer = replay(*inputs)
                torch.testing.assert_close(answer, expected[0], atol=atol, rtol=rtol)
                diff = (answer.float() - expected[0].float()).abs()
                replay_time = measure(
                    lambda call=replay, args=inputs: call(*args), device, warmup, repeats
                )
                report.append(
                    {
                        **report[-1],
                        "execution": "cuda_graph",
                        "max_abs_error": float(torch.nan_to_num(diff, nan=0.0).max()),
                        **replay_time,
                    }
                )
                del replay
    return {
        "type": "measured",
        **provenance(),
        "hardware": hardware(device).to_dict(),
        "device": str(device),
        "dtype": str(dtype),
        "warmup": warmup,
        "repeats": repeats,
        "backward": backward,
        "samples": report,
    }


def communication(
    mesh: Mesh, elements: int, warmup: int, repeats: int, host_size: int | None = None
) -> dict[str, Any]:
    if mesh.world.size < 2 or elements < 1:
        raise ValueError("launch at least two workers with a positive payload")
    group = mesh.world
    x = torch.full((elements,), float(mesh.rank + 1), device=mesh.device)
    host_size = host_size or int(os.getenv("LOCAL_WORLD_SIZE", str(mesh.world.size)))
    local, leaders = mesh.hierarchy(host_size)
    reference = torch.full_like(x, group.size * (group.size + 1) / 2)
    reports = []
    for name, fn in [
        (torch.distributed.get_backend(), lambda: group.all_reduce(x.clone())),
        ("ring", lambda: ring_all_reduce(x, group)),
        ("tree", lambda: tree_all_reduce(x, group)),
        ("hierarchical", lambda: hierarchical_all_reduce(x, local, leaders)),
    ]:
        torch.testing.assert_close(fn(), reference)
        mesh.barrier()
        timing = measure(fn, mesh.device, warmup, repeats)
        local_ms = torch.tensor([timing["median_ms"]], device=mesh.device)
        ms = group.all_reduce(local_ms, torch.distributed.ReduceOp.MAX).item()
        bw = x.numel() * x.element_size() / ms / 1e6
        reports.append(
            {
                "algorithm": name,
                "slowest_rank_median_ms": ms,
                "algorithm_GB_s": bw,
                "all_reduce_bus_GB_s": bw * 2 * (group.size - 1) / group.size,
            }
        )
    return {
        "type": "measured",
        "world_size": group.size,
        "local_size": host_size,
        "bytes": x.numel() * x.element_size(),
        "warmup": warmup,
        "repeats": repeats,
        "samples": reports,
        **provenance(),
        "hardware": hardware(mesh.device).to_dict(),
    }


def precision(cfg: Config, mesh: Mesh, steps: int = 5) -> dict[str, Any]:
    if mesh.world.size != 1 or steps < 1:
        raise ValueError("precision comparison uses one worker and at least one step")
    outputs: list[dict[str, Any]] = []
    reference: Tensor | None = None
    names = ["fp32", "fp16", "bf16"]
    if cfg.train.precision == "fp8":
        from .kernels.fp8 import available

        if not available(mesh.device):
            raise ValueError("FP8 comparison requires NVIDIA SM90 or newer and Triton")
        names.append("fp8")
    for name in names:
        if cfg.train.kernel == "native" and name != "fp32":
            outputs.append({"precision": name, "skipped": "native CUDA kernels require FP32"})
            continue
        if name == "fp16" and mesh.device.type != "cuda":
            outputs.append({"precision": name, "skipped": "requires CUDA"})
            continue
        if (
            name == "bf16"
            and mesh.device.type == "cuda"
            and not torch.cuda.is_bf16_supported(including_emulation=False)
        ):
            outputs.append({"precision": name, "skipped": "native BF16 unavailable"})
            continue
        run_cfg = replace(
            cfg, train=replace(cfg.train, precision=name, steps=max(steps, cfg.train.warmup))
        )
        trainer = Trainer(run_cfg, mesh)
        stream = BatchSource(run_cfg, mesh)
        try:
            metrics = [trainer.step(stream.next()) for _ in range(steps)]
            final = torch.cat(
                [p.detach().flatten().float().cpu() for p in trainer.stages.parameters()]
            )
            if reference is None:
                reference = final
            outputs.append(
                {
                    "precision": name,
                    "losses": [r["loss"] if math.isfinite(r["loss"]) else None for r in metrics],
                    "overflows": trainer.progress.overflows,
                    "peak_allocated": max((r.get("peak_allocated", 0) for r in metrics), default=0)
                    or None,
                    "tokens_per_second": trainer.progress.tokens
                    / sum(r["step_seconds"] for r in metrics),
                    "weight_rmse_vs_fp32": float((final - reference).square().mean().sqrt()),
                }
            )
        finally:
            trainer.close()
            del trainer
    return {
        "type": "measured",
        **provenance(),
        "hardware": hardware(mesh.device).to_dict(),
        "samples": outputs,
    }
