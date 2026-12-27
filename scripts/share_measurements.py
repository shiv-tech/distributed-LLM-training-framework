"""Reduce TitanTrain benchmark JSON or trainer JSONL to portable measurement records.

Run locally and inspect the output before sharing. This does not upload anything.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

BENCHMARK = {
    "version",
    "source_sha256",
    "suite",
    "execution",
    "graph_replays",
    "eager_microbatches",
    "workload_sha256",
    "parameters",
    "global_batch",
    "micro_batch",
    "precision",
    "seed",
    "dp",
    "tp",
    "pp",
    "sequence",
    "zero",
    "schedule",
    "warmup_overflows",
    "overflows",
    "valid_tokens",
    "wall_seconds",
    "tokens_per_second",
    "step_tokens_per_second",
    "median_step_ms",
    "p95_step_ms",
    "device",
    "dtype",
    "warmup",
    "repeats",
    "backward",
    "world_size",
    "local_size",
    "bytes",
}
SAMPLE = {
    "step",
    "updates",
    "step_seconds",
    "valid_tokens",
    "loss",
    "operation",
    "backend",
    "execution",
    "max_abs_error",
    "shapes",
    "median_ms",
    "min_ms",
    "p95_ms",
    "algorithm",
    "slowest_rank_median_ms",
    "algorithm_GB_s",
    "all_reduce_bus_GB_s",
    "precision",
    "skipped",
    "losses",
    "overflows",
    "peak_allocated",
    "tokens_per_second",
    "weight_rmse_vs_fp32",
}
STEP = {
    "step",
    "updates",
    "rank",
    "cursor",
    "tokens",
    "lr",
    "loss",
    "validation_loss",
    "perplexity",
    "skipped",
    "loss_scale",
    "grad_norm",
    "grad_buckets",
    "grad_buckets_in_backward",
    "graph_replays",
    "eager_microbatches",
    "valid_tokens",
    "peak_allocated",
    "estimated_peak",
    "memory_error_bytes",
    "memory_error_fraction",
    "payload_bytes",
}


def select(raw: dict[str, Any], allowed: set[str]) -> dict[str, Any]:
    return {k: v for k, v in raw.items() if k in allowed}


def hardware(raw: dict[str, Any]) -> dict[str, Any]:
    result = select(raw, {"system", "python", "torch", "cuda_runtime", "nccl"})
    if raw.get("gpus"):
        result["gpus"] = [select(row, {"name", "capability", "vram"}) for row in raw["gpus"]]
    return result


def summarize(path: Path) -> dict[str, Any]:
    if path.suffix == ".jsonl":
        events: list[dict[str, Any]] = []
        with path.open("rb") as source:
            for line in source:
                try:
                    row = json.loads(line)
                except ValueError:
                    # A worker can exit partway through its last line.
                    continue
                if not isinstance(row, dict) or type(row.get("step")) is not int:
                    continue
                # Replay can invalidate earlier measurements even when the new
                # attempt has a different evaluation interval.
                while events and events[-1]["step"] >= row["step"]:
                    events.pop()
                if row.get("validation_loss") is not None:
                    events.append(select(row, STEP))
        if not events:
            raise ValueError("no validation steps recorded")
        rank = events[0]["rank"]
        env = json.loads((path.parent / f"environment-{rank}.json").read_bytes())
        return {
            "type": "validation",
            **select(env, {"version", "source_sha256"}),
            "hardware": hardware(env["hardware"]),
            "samples": events,
        }
    report = json.loads(path.read_bytes())
    if report.get("type") != "measured" or not report.get("samples"):
        raise ValueError("expected a nonempty measured benchmark report")
    result = {
        "type": "measured",
        **select(report, BENCHMARK),
        "hardware": hardware(report["hardware"]),
        "samples": [select(row, SAMPLE) for row in report["samples"]],
    }
    if report.get("suite") == "training":
        rank_fields = {
            "rank",
            "dp",
            "tp",
            "pp",
            "wall_seconds",
            "input_seconds",
            "payload_bytes",
            "pp_peak_buffers",
            "pp_wait_fraction",
            "pp_stream_wait_fraction",
            "estimated_peak",
            "blas_workspace",
            "peak_allocated",
            "peak_reserved",
            "memory_error_bytes",
            "memory_error_fraction",
        }
        result["ranks"] = [select(row, rank_fields) for row in report["ranks"]]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    if args.source.resolve() == args.destination.resolve():
        raise ValueError("keep the original report intact")
    result = summarize(args.source)
    args.destination.parent.mkdir(parents=True, exist_ok=True)
    args.destination.write_text(
        json.dumps(result, allow_nan=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )


if __name__ == "__main__":
    main()
