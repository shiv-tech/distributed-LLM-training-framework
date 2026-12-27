"""Warm and check kernel cases, then isolate their forward and backward launches in Nsight."""

from __future__ import annotations

import argparse
import json
from contextlib import nullcontext
from pathlib import Path

LIBRARIES = {"cutlass", "cublaslt"}
BACKENDS = ("torch", "triton", "native", "cublaslt", "cutlass")


def operations(backend: str) -> list[str]:
    from titantrain.kernels.native import SUPPORTED
    from titantrain.kernels.reference import OPS

    if backend in LIBRARIES:
        return ["matmul"]
    if backend not in BACKENDS:
        raise ValueError("unknown operator backend")
    return sorted(SUPPORTED if backend == "native" else OPS)


def execute(backend, name, inputs, options, annotate=False, forward_only=False):
    """Create upstream gradients outside both measured regions."""
    import torch

    from titantrain.kernels.api import run
    from titantrain.kernels.native import library_mm

    def region(phase):
        if annotate:
            return torch.cuda.nvtx.range(f"titantrain/{backend}/{name}/{phase}")
        return nullcontext()

    with region("forward"):
        if backend in LIBRARIES:
            return (library_mm(*inputs, library=backend),)
        y = run(name, *inputs, backend=backend, **options)
    if forward_only:
        return (y,)
    upstream = torch.ones_like(y)
    variables = tuple(x for x in inputs if x.requires_grad)
    with region("backward"):
        grad = torch.autograd.grad(y, variables, upstream)
    return (y.detach(), *grad)


def capture(args):
    import torch

    from titantrain.benchmark import case, tolerances
    from titantrain.provenance import source_digest

    if args.repeats < 1 or len(set(args.backends)) != len(args.backends):
        raise ValueError("choose positive repeats and distinct backends")
    if not torch.cuda.is_available():
        raise RuntimeError("operator profiling needs a CUDA device")
    if args.memory_fraction is not None:
        if not 0 < args.memory_fraction <= 1:
            raise ValueError("memory fraction must be in (0,1]")
        torch.cuda.set_per_process_memory_fraction(args.memory_fraction)
    device = torch.device("cuda", torch.cuda.current_device())
    dtype = torch.float32
    tasks = []
    manifest = {
        "torch": str(torch.__version__),
        "cuda_runtime": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(device),
        "capability": list(torch.cuda.get_device_capability(device)),
        "source_sha256": source_digest(),
        "dtype": "fp32",
        "repeats": args.repeats,
        "rows": args.rows,
        "width": args.width,
        "cases": [],
    }
    if "triton" in args.backends:
        import triton

        manifest["triton"] = triton.__version__

    # Keep the backward launches on the caller's thread for NVTX range attribution.
    with torch.autograd.grad_mode.set_multithreading_enabled(False):
        for backend in args.backends:
            for name in operations(backend):
                inputs, options = case(name, device, dtype, args.rows, args.width)
                backwards = backend not in LIBRARIES
                for x in inputs:
                    if x.is_floating_point():
                        x.requires_grad_(backwards)
                task = (backend, name, inputs, options)
                reference = execute("torch", name, inputs, options, forward_only=not backwards)
                output = execute(*task)
                atol, rtol = tolerances(dtype, name)
                for actual, expected in zip(output, reference, strict=True):
                    torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
                tasks.append(task)
                manifest["cases"].append(
                    {
                        "backend": backend,
                        "operation": name,
                        "shapes": [list(t.shape) for t in inputs],
                        "phases": ["forward", "backward"] if backwards else ["forward"],
                    }
                )
            print(f"Verified {backend} fixtures before profiling", flush=True)
        torch.cuda.synchronize(device)
        with torch.cuda.profiler.profile():
            for _ in range(args.repeats):
                for task in tasks:
                    execute(*task, annotate=True)
            torch.cuda.synchronize(device)
    args.directory.mkdir(parents=True, exist_ok=True)
    (args.directory / "fixtures.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--backends", nargs="+", choices=BACKENDS, default=["triton"])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--rows", type=int, default=37)
    parser.add_argument("--width", type=int, default=58)
    parser.add_argument("--memory-fraction", type=float)
    capture(parser.parse_args())


if __name__ == "__main__":
    main()
