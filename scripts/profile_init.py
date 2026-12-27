"""Compare eager and deferred ZeRO-3 construction in separate Linux CPU processes.

Only one owner's storage is allocated. No communication, training or distributed
speedup is measured. The coordinate selects a local slice of every logical tensor.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

from titantrain.config import PRESETS, Config, ParallelConfig, TrainConfig, preset
from titantrain.provenance import provenance


def sample(cfg: Config, owner: int, method: str) -> dict:
    import resource

    import torch

    from titantrain.initialization import initialize_stages
    from titantrain.optim.shard import ParameterShards
    from titantrain.parallel.comm import Group
    from titantrain.parallel.pipeline import make_stages
    from titantrain.parallel.topology import Mesh

    if not 0 <= owner < cfg.parallel.dp or method not in ("eager", "deferred"):
        raise ValueError("invalid initialization method or owner")
    mesh = Mesh(cfg.parallel, dp=Group(tuple(range(cfg.parallel.dp)), owner))
    before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    start = time.perf_counter()
    if method == "eager":
        modules = make_stages(cfg, mesh)
        executor = ParameterShards(mesh)
        for stage in modules.values():
            executor.attach(stage)
    else:
        modules = initialize_stages(cfg, mesh)
    elapsed = time.perf_counter() - start
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    digest = hashlib.sha256()
    owned = 0
    for name, value in modules.named_parameters():
        owned += value.numel() * value.element_size()
        digest.update(name.encode() + b"\0")
        digest.update(value.detach().contiguous().numpy())
    return {
        "method": method,
        "torch": str(torch.__version__),
        "seconds": elapsed,
        "peak_before_bytes": before,
        "peak_rss_bytes": peak,
        "owned_parameter_bytes": owned,
        "owned_sha256": digest.hexdigest(),
    }


def compare(rows: list[dict]) -> dict:
    if (
        not rows
        or len({(r["owned_sha256"], r["owned_parameter_bytes"], r["torch"]) for r in rows}) != 1
    ):
        raise ValueError("source workers disagree on parameter values, bytes or runtime")
    eager = [r["peak_rss_bytes"] for r in rows if r["method"] == "eager"]
    deferred = [r["peak_rss_bytes"] for r in rows if r["method"] == "deferred"]
    if not eager or len(eager) != len(deferred) or len(rows) != 2 * len(eager):
        raise ValueError("expected paired initialization samples")
    return {
        "eager_median_peak_rss_bytes": statistics.median(eager),
        "deferred_median_peak_rss_bytes": statistics.median(deferred),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=PRESETS, default="10m")
    parser.add_argument("--dp", type=int, default=4)
    parser.add_argument("--owner", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--worker", choices=("eager", "deferred"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if sys.platform != "linux":
        parser.error("Linux is required for the process RSS measurement in KiB")
    if args.repeats < 1 or not 0 <= args.owner < args.dp:
        parser.error("require repeats > 0 and 0 <= owner < dp")
    cfg = Config(
        model=preset(args.preset),
        parallel=ParallelConfig(dp=args.dp, zero=3),
        train=TrainConfig(device="cpu", seed=args.seed),
    )
    if args.worker:
        print(json.dumps(sample(cfg, args.owner, args.worker)))
        return
    rows = []
    for i in range(args.repeats):
        methods = ("eager", "deferred")
        for method in reversed(methods) if i % 2 else methods:
            cmd = [
                sys.executable,
                __file__,
                "--worker",
                method,
                "--preset",
                args.preset,
                "--dp",
                str(args.dp),
                "--owner",
                str(args.owner),
                "--seed",
                str(args.seed),
            ]
            raw = subprocess.check_output(
                cmd, text=True, env={**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
            )
            rows.append(json.loads(raw))
    result = {
        **provenance(),
        "scope": "Measured CPU process memory. One simulated DP coordinate, no collectives.",
        "python": platform.python_version(),
        "platform": sys.platform,
        "machine": platform.machine(),
        "model": args.preset,
        "parameters": cfg.model.parameters(),
        "dp": args.dp,
        "owner": args.owner,
        "seed": args.seed,
        "repeats": args.repeats,
        "samples": rows,
        **compare(rows),
    }
    report = json.dumps(result, indent=2, allow_nan=False)
    if args.out:
        args.out.parent.mkdir(exist_ok=True, parents=True)
        args.out.write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
