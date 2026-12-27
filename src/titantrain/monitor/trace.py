"""Summarize one rank's PyTorch Chrome trace without conflating parallel streams."""

from __future__ import annotations

import gzip
import json
import math
from collections import defaultdict
from collections.abc import Iterable
from contextlib import AbstractContextManager, nullcontext
from contextvars import ContextVar
from pathlib import Path
from typing import Any

recording = ContextVar("titantrain_profiling", default=False)


def region(name: str) -> AbstractContextManager:
    """Enter an annotated region only during an active TitanTrain profiler window."""
    if not recording.get():
        return nullcontext()
    import torch

    return torch.profiler.record_function(f"titantrain.{name}")


Interval = tuple[float, float]
REGIONS = frozenset(
    {"input", "forward", "backward", "synchronize", "optimizer", "validation", "cuda_graph"}
)
GPU = {"kernel": "compute", "gpu_memcpy": "copy", "gpu_memset": "memset"}


def _stats(spans: list[Interval]) -> dict[str, int | float]:
    """Return both total event duration and time with at least one live interval."""
    if not spans:
        return {"events": 0, "sum_us": 0, "active_us": 0, "span_us": 0}
    spans.sort()
    end = spans[0][0]
    active = 0.0
    for a, b in spans:
        active += max(0.0, b - max(a, end))
        end = max(b, end)
    return {
        "events": len(spans),
        "sum_us": math.fsum(b - a for a, b in spans),
        "active_us": active,
        "span_us": end - spans[0][0],
    }


def _number(value: Any) -> float:
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError("expected finite numeric trace timestamps and durations")
    return value


def _interval(event: dict[str, Any]) -> Interval:
    start, duration = _number(event.get("ts")), _number(event.get("dur"))
    if duration < 0 or not math.isfinite(start + duration):
        raise ValueError("invalid event duration")
    return start, start + duration


def _top(groups: dict[str, list[Interval]], limit: int) -> list[dict]:
    rows: list[dict[str, Any]] = [
        {"name": name, "events": len(items), "sum_us": math.fsum(b - a for a, b in items)}
        for name, items in groups.items()
    ]
    return sorted(rows, key=lambda r: (-r["sum_us"], r["name"]))[:limit]


def summarize(events: Iterable[dict[str, Any]], *, top: int = 0) -> dict[str, Any]:
    """Aggregate complete events. Only opt-in top lists carry user-controlled symbol names."""
    if top < 0:
        raise ValueError("top must be nonnegative")
    cpu: list[Interval] = []
    operators: dict[str, list[Interval]] = defaultdict(list)
    regions: dict[str, list[Interval]] = defaultdict(list)
    devices: dict[tuple[int | None, str], dict[str, list[Interval]]] = {}
    kernels: dict[tuple[int | None, str], dict[str, list[Interval]]] = {}
    for event in events:
        if not isinstance(event, dict):
            raise ValueError("expected trace event objects")
        if event.get("ph") != "X":
            continue
        cat = event.get("cat")
        name = str(event.get("name", ""))
        if cat == "cpu_op":
            span = _interval(event)
            cpu.append(span)
            if top:
                operators[name].append(span)
        elif cat == "user_annotation" and name.startswith("titantrain."):
            region = name.removeprefix("titantrain.")
            if region in REGIONS:
                regions[region].append(_interval(event))
        elif isinstance(cat, str) and cat in GPU:
            args = event.get("args", {})
            device = args.get("device") if isinstance(args, dict) else None
            if type(device) is not int or device < 0:
                device = None
            # A missing device number must never merge unrelated Chrome process tracks.
            key = device, str(event.get("pid", "")) if device is None else ""
            if key not in devices:
                devices[key] = defaultdict(list)
                kernels[key] = defaultdict(list)
            kind = GPU[cat]
            if cat == "kernel" and "nccl" in name.lower():
                kind = "nccl"
            span = _interval(event)
            devices[key][kind].append(span)
            if top and cat == "kernel":
                kernels[key][name].append(span)
    if not cpu and not devices:
        raise ValueError("no complete CPU operator or GPU activity events in this trace")

    rows: list[dict[str, Any]] = []
    for key in sorted(devices, key=lambda x: (x[0] is None, x[0], x[1])):
        tracks = devices[key]
        row: dict[str, Any] = {"device": key[0]}
        row["activity"] = _stats([v for series in tracks.values() for v in series])
        for kind in ("compute", "nccl", "copy", "memset"):
            row[kind] = _stats(tracks[kind])
        # Inclusion-exclusion of unions avoids double-counting nested kernels on either side.
        comm = row["nccl"]["active_us"]
        compute = row["compute"]["active_us"]
        joint = _stats(tracks["compute"] + tracks["nccl"])["active_us"]
        overlap = max(0.0, min(comm, compute, comm + compute - joint))
        row["compute_nccl_overlap_us"] = overlap
        row["nccl_overlap_fraction"] = overlap / comm if comm else None
        if top:
            row["top_kernels"] = _top(kernels[key], top)
        rows.append(row)
    result: dict[str, Any] = {
        "type": "profile",
        "cpu_ops": _stats(cpu),
        "regions": {name: _stats(regions[name]) for name in sorted(regions)},
        "devices": rows,
    }
    if top:
        result["top_cpu_ops"] = _top(operators, top)
    return result


def read_trace(path: Path, *, top: int = 0) -> dict[str, Any]:
    with gzip.open(path, "rb") if path.suffix == ".gz" else path.open("rb") as handle:
        document = json.load(handle)
    events = document.get("traceEvents") if isinstance(document, dict) else document
    if not isinstance(events, list):
        raise ValueError("expected a Chrome event array or PyTorch traceEvents document")
    return summarize(events, top=top)
